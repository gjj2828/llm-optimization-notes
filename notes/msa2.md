## 一、为什么 MSA 之后还需要 MSA2？

**MSA2（MiniMax Sparse Attention 2）** 用于 MiniMax-M4，2026 年 12 月发布。读过 [MSA](msa.md) 就知道，稀疏主注意力虽避开大量计算，却留下几个瓶颈：GQA 每组的 Q 头较少，不容易填满 GPU 矩阵 tile；单层仍有多组独立 K/V；索引需要扫完整历史；取到块 ID 之后才开始读历史 KV，存储访问延迟会阻塞计算。

MSA2 的思路不是继续简单减少 Top-K，而是重新设计数据布局、索引器和索引触发的时机，为 [MFlashKV](mflashkv.md) 这样的 SSD 缓存系统创造条件。

![MSA 到 MSA2：主 KV、选择粒度和计算组的改变](../dist/diagrams/msa2-layout.svg)

## 二、Shared-KV MQA：用一个向量兼任 K 和 V

普通 MQA 是所有 query head 共用一对 K/V，但 K 与 V 仍独立。MSA2 更进一步：每层、每个 token 只存一个 256 维向量 $c_j$，分成 64 维旋转部分 $c_j^R$ 和 192 维非旋转部分 $c_j^N$。令 $R_j$ 为 RoPE 旋转：

$$c_j=[c_j^R;c_j^N],\qquad k_j=[R_jc_j^R;c_j^N],\qquad v_j=c_j^N$$

符号 $j$ 表示历史 token 位置，$c_j$ 是共享表示（不是 MLA 的低秩重构向量），$R_j$ 是该位置的 $64\times64$ RoPE 旋转矩阵；上标 $R$ 为 Rotary、$N$ 为 Non-rotary。分号表示向量拼接：

| 对象 | 形状 | 用途 |
|---|---|---|
| $c_j^R,c_j^N$ | $64\times1$、$192\times1$ | 共享缓存的两部分 |
| $k_j$ | $256\times1$ | 和主 Query 做点积 |
| $v_j$ | $192\times1$ | 加权聚合 |
| 每主 Query | $256\times1$ | 每头独立打分 |
| 每头输出 | $192\times1$ | 拼接后交给输出投影 |

若选出 M 个历史位置，单头分数和 softmax 权重均为 $1\times M$，聚合形状为 $(1\times M)(M\times192)=1\times192$。

所有 128 个 query head 共用这组历史 K/V。实际缓存一个向量即可；K 用完整的 256 维，V 不再存另一组 256 维，也不使用旋转部分。输出为每个 head 192 维，再经输出投影。不要将这种层内共享与 CSA2 的层间 KV 共享混为一谈。

为什么扩大头维度？一个向量既要充当检索地址又要携带内容，容量太小会干扰两个角色。论文的消融实验表明，直接在 128 维共享 K/V 有质量损失，扩大到 256 维才恢复。V 不带旋转部分也避免逆向旋转的低精度误差。

### 计算一下主 KV 字节数

| 参数 | MSA（M3） | MSA2（M4） |
| --- | --- | --- |
| 主 Q 头 | 64 | 128 |
| 主 KV 头 | 4 | 1 |
| K 头维度 | 128 | 256 |
| V 头维度 | 128 | 192，与 K 共享 |
| 主 KV 元素/token/layer | 1,024 | 256 |
| FP8 纯 payload | 1,024 B | 256 B |

$$\frac{C_{\mathrm{MSA}}}{C_{\mathrm{MSA2}}}=\frac{4(128+128)}{256}=4$$

例如 68 层、100 万 token 的 MSA2 主 KV FP8 裸数据约 $68\times10^6\times256=17.408$ GB（约 16.21 GiB）。这是单序列完整主 KV 的逻辑存储量，不含索引、scale、对齐、复制及运行缓冲，也不代表 GPU 必须驻留全部。

## 三、Index Branch：多头 Max-Max 与学习式池化

MSA2 使用 16 个索引 Q head 和一个共享 K head，索引维度 128。与 MSA 的不同之处在于所有 128 个主 Q head 共用同一批选中块，为硬件创造较大的数据复用机会，而多头索引仍有机会识别不同类型的信息。

先将每 4 个相邻索引 key 池化成一个 key。设 $a$ 是每层训练得到的探针向量：

$$w_j=\frac{\exp(a\cdot k^I_j/\sqrt{d_I})}{\sum_{t\in\mathcal W_g}\exp(a\cdot k^I_t/\sqrt{d_I})},\qquad \bar k^I_g=\sum_{j\in\mathcal W_g} w_j k^I_j$$

这里 $g$ 是池化窗口编号，$\mathcal W_g$ 是窗口里的 4 个历史位置，$j$ 为其中一个位置，$t$ 是遍历窗口求和的临时变量，$d_I=128$。探针 $a$ 与索引 key 都是 $d_I\times1$，$w_j$ 是标量权重且 4 项和为 1；池化结果仍是 $d_I\times1$。例如二维教学例中 4 个 key 为 [1,0]、[0,1]、[2,1]、[0,2]，若权重是 [0.1,0.2,0.6,0.1]，池化结果为 [1.3,1.0]。探针由训练学得；池化在缓存写入时完成，无需等待未来 query。

注意这是**索引 key 的压缩**，不是主 KV 在序列维度的压缩。相比简单平均，学习式权重能让重要 key 在合并后继续突出。每个历史块有 16 个 token，因此对应 4 个池化索引 key。

对每个块，将所有索引 head 与块内所有窗口的打分取最大值：

$$s_{ib}=\max_h\max_{g\in b}\frac{q^I_{h,i}\cdot\bar k^I_g}{\sqrt{d_I}},\qquad \mathcal I_i=\operatorname{TopK}_b(s_{ib},128)$$

令 $i$ 为当前 query token，$h$ 为索引 Q head，$g$ 为块 b 内某个池化窗口。对完整的 16-token 块，4 个窗口、16 个索引头，原始点积矩阵形状为 $16\times4$，先对窗口取最大，再对头取最大，最终只剩一个标量 $s_{ib}$；$\mathcal I_i$ 是选中的块 ID 集合。未来数据仍需被因果 mask 遮蔽。

例如三个池化窗口的两头分数分别为 (1,4,2) 和 (3,0,5)，则该块分数为 5。排序不需要逐块先计算 softmax。跨头直接比较 logits 并非天然等价于逐头 softmax 后比较概率，因此论文同时约束各索引头分数的归一化尺度，并由训练提供监督。主 attention 本身仍做真正的 softmax。

![索引压缩：16 个历史 token 对应 4 个池化索引 key](../dist/diagrams/msa2-index.svg)

## 四、为什么从 128-token 块改成 16-token 块？

| 配置 | 块大小 B | Top-K 块数 | 核心 token 预算 |
| --- | --- | --- | --- |
| MSA（每组） | 128 | 16 | 2,048 |
| MSA2（所有头共用） | 16 | 128 | 2,048 |

相同的 token 预算，较小块可以更精准地命中散落的历史信息，减少读取无关邻居的机会。但通常小块带来更多索引、调度和不规则读取。MSA2 用更大的 Q/KV 头比和共享 KV 提升矩阵运算与 IO 的比例，使细块具有实际硬件效率。

另一个很巧妙的设计是 16-token 块在 FP8 的主 KV 布局中恰好为：

$$16\times256\times1\,\text{B}=4096\,\text{B}=4\,\text{KiB}$$

于是一个主注意力历史块与一个 SSD 读单元对齐，可以一块一读，特别适合下文的 MFlashKV。量化 scale 等额外元数据需按真实实现处理。

## 五、2-layer lookahead：提前准备真正的 KV 读取集合

传统稀疏 attention 的依赖是当前层输入 → 索引 → KV gather → 主 attention。若历史 KV 在 SSD 中，即使 IO 是异步的，发起时机太晚仍需要等待。

MSA2 修改目标层 $n$ 的索引支路，让它读取第 $n-2$ 层 attention 后、MoE 前的残差 $x'_{n-2}$，但仍使用第 $n$ 层自己的归一化与索引参数：

$$x_n^I=\operatorname{RMSNorm}_n(\operatorname{stopgrad}(x'_{n-2}))$$

这里 $n$ 和 $n-2$ 是层编号，不是 token 位置。$x'_{n-2}$ 是同一个 query token 在前置层 attention 后的残差向量（长度为模型隐藏维度），$x_n^I$ 是目标层索引输入。RMSNorm 按均方根归一化并施加学习到的尺度；stopgrad 前向传递原值，训练时阻断这条索引损失的梯度，不是把输入置零。

索引器早出结果时，GPU 还在计算前面的 MoE 和中间层。这段时间可用于选择和预取。第 $n$ 层主 attention 依旧使用自己的正常 Q 和 KV；前两层因没有足够的前置层，继续使用自己的输入。

![两层提前选择：目标层独立索引与前序计算重叠](../dist/diagrams/msa2-lookahead.svg)

它不是预测某个未来 token，也不是把前一层的 Top-K 直接复用。索引结果是训练时就定义好的实际选择，目标层无需再做一次精确索引去修正猜测。注意：需要训练适配，不能简单将未训练好的模型索引器往前挪两层。

## 六、性能与边界

MSA2 主 attention 固定 token 预算，索引仍要遍历压缩后的历史，因此简化复杂度为：

$$F_{\mathrm{prefill}}\sim O(L^2/C)+O(LkB),\qquad F_{\mathrm{decode}}\sim O(L/C)+O(kB)$$

$L$ 是原始历史长度，$C=4$ 是索引池化比，$B=16$ 是主 KV 块大小，$k=128$ 是选块预算。$F$ 表示配对计算增长阶，不是精确 FLOPs。这里忽略头数变化和实际矩阵维度，不能拿复杂度式直接预测倍数。

- 主 KV 减至 MSA 的 1/4（相同存储精度、主分支）。
- 原论文报告 FP8 sparse-attention kernel 的 TFLOP/s 分别达到 MSA 的 4.48 倍（prefill）和 8.00 倍（decode）；是计算内核的吞吐，不是模型端到端生成速度。
- M4 还使用上下文并行训练系统 MagiSparse 来降低大规模长序列训练的通信成本。它与 MFlashKV 的 decode 存储系统不是一个东西。
- 在 12 月 28 日的 [InferenceX GB300 NVL72 / SGLang 测试](https://inferencex.semianalysis.com/news/2026-12-28-minimax-m4-gb300-official-preview-sglang) 中公布了 M4 机柜级 Agent 编程负载曲线；不能把整柜吞吐或单会话速度理解成一张 GPU 的性能。

## 七、与 CSA2 的异同

两者都试图优化长上下文的 KV 缓存和索引成本，但方向不一样。[CSA2](csa2.md) 对主历史表示做序列压缩，并共享部分跨层 KV、索引乃至 Top-K；MSA2 尽量保留每个原始 token 的主 KV，通过同层 K/V 共享和索引 key 池化压小表示，同时把目标层的选块计算移到前面。

**速记：MSA2 = Shared-KV MQA + 16-token 块 + 4 倍索引池化 + 提前两层的真正 Top-K。** 这些设计可以单独讨论，而将完整历史放到 SSD 则属于配套推理系统 [MFlashKV](mflashkv.md)。

## 八、原始资料

- [MiniMax Sparse Attention 2，2026 年 12 月](https://arxiv.org/abs/2612.07395)，重点看 §2.2、§3.1–3.4、§4。
- [MiniMax-M4 技术报告](https://arxiv.org/abs/2612.11484)。
- [MSA / MSA2 官方内核仓库](https://github.com/MiniMax-AI/MSA)。
- 延伸阅读：[MSA](msa.md)、[MFlashKV](mflashkv.md)、[CSA2](csa2.md)、[GQA](gqa.md)、[MQA](mqa.md)。
