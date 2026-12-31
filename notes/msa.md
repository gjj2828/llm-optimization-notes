## 一、MSA 解决的是什么问题？

**MSA（MiniMax Sparse Attention，MiniMax 稀疏注意力）** 是 MiniMax-M3 使用的基于 GQA 的动态块稀疏注意力，2026 年 6 月发表。此前的 [GQA](gqa.md) 通过多个 query head 共用 KV head 减少缓存，但一个新 token 依旧要计算与全部历史的相关性。MSA 进一步限制主注意力每次读取的历史范围。

打个比方，GQA 像让几个人共用同一本书；MSA 再给每组读者一份目录，让每组只打开自己最需要的几页。它与 [DSA](dsa.md) 的「先检索、再精算」思路相近，但检索粒度和分组方式不同。

![MSA 的 Index Branch 与 Main Branch：GQA 组独立选择历史块](../dist/diagrams/msa-branches.svg)

## 二、轻量索引器如何选块？

设历史长度为 $L$，连续的 $B$ 个 token 组成一个块。主注意力有 $H_q$ 个 query head、$H_{kv}$ 个 KV head，每组有 $G=H_q/H_{kv}$ 个 query head。索引支路为各组产生一个低维 query，共用一个索引 key。第 $r$ 组的 query $i$ 对历史 token $j$ 的相似度为：

这里 $i$ 是当前 token 位置，$j$ 是历史 token 位置，$r$ 是 GQA 组号，上标 $I$ 表示 Index 分支，$d_I$ 是索引头维度。点积双方都是 $d_I$ 维向量。单个 query 的索引 Q 为 $H_{kv}\times d_I$，全部历史索引 K 为 $L\times d_I$（各组共享），与主 Q 的 $H_q\times d_h$ 区别开。

$$u^{(r)}_{ij}=\frac{q^{I,(r)}_i\cdot k^I_j}{\sqrt{d_I}}$$

对每个块，仅取因果可见 token 的最高分；随后选分数最高的 $k$ 个块，并确保当前位置所在块被包含。

$$s^{(r)}_{ib}=\max_{j\in\mathcal B_b,\ j\le i}u^{(r)}_{ij},\qquad \mathcal I^{(r)}_i=\operatorname{TopK}_b(s^{(r)}_{ib},k)$$

其中 $b$ 为块编号（不是块容量 $B$），$\mathcal B_b$ 为块 b 所含的原始位置集合，$s^{(r)}_{ib}$ 是该 query/组对块 b 的标量分数，$\mathcal I_i^{(r)}$ 是选中块编号集合。假设块 b 可见 token 分数为 [0.1,2.7,-1,0.5]，块分数就是 2.7；未来位置不参与最大值，无可见位置的块分数为负无穷。

关键是**各 GQA 组独立选择，而同组 query heads 共享选择结果**。两组可以分别查找代码定义、用户历史偏好等不同信息。这里的 max pooling 是对分数取最大值，不能理解成把整个主 KV 块合并成一个向量。

### 手算一个例子

把历史划成 5 个块，每块 4 个 token。假设组 A 的块分数是 0.6、4.0、0.4、2.1、1.0，组 B 是 3.2、0.5、2.9、0.7、1.0。若预算为 3 块，最后一块为必选 local block，则 A 取块 2、4、5，B 取块 1、3、5。两组都可访问至多 12 个 token，但访问的旧历史不同，当前块仍要遮蔽未来 token。

![相同历史、不同 GQA 组的选块示例](../dist/diagrams/msa-selection.svg)

## 三、主注意力依旧是 softmax

设被选中的可见 token 组成集合 $\mathcal S_i^{(r)}$。对于第 $r$ 组中的任意主 query head $h$，计算：

$$o_i^{(h)}=\sum_{j\in\mathcal S_i^{(r)}}\frac{\exp(q_i^{(h)}\cdot k_j^{(r)}/\sqrt{d_h})}{\sum_{t\in\mathcal S_i^{(r)}}\exp(q_i^{(h)}\cdot k_t^{(r)}/\sqrt{d_h})}v_j^{(r)}$$

公式里 $h$ 是主 Query head 编号（属于第 r 组），$d_h$ 是主注意力每头维度，$q_i^{(h)},k_j^{(r)},v_j^{(r)}$ 都是 $d_h$ 维；$\mathcal S_i^{(r)}$ 由选中块展开成具体 token 编号。分母中的 $t$ 只是遍历集合的临时变量。令集合中有 $M$ 个可见位置，主 Q 为 $1\times d_h$，选中 K/V 为 $M\times d_h$，每头权重是 $1\times M$，输出为 $1\times d_h$。同组不同 Q head 即使读相同 M 个位置，也有各自的 softmax 权重。

索引分数只决定哪些 token 参与，不是用来直接加权 value 的权重。主注意力在选出的集合内精确计算 softmax；相对于全历史 dense attention 整体仍是近似，质量依赖索引器和模型训练。

## 四、为什么选「块」，而不是随意选 token？

论文使用 $B=128,k=16$，因此每组主注意力预算是 2,048 个历史位置。若每次只任意挑散落的 token，GPU 会频繁进行小粒度 gather，读带宽和矩阵乘法单元利用率可能很差。连续块允许规则的数据搬运与 tile 运算。

常规 query-outer 循环从 query 出发寻找 KV；MSA 的 KV-outer kernel 从 KV 块出发，组织需要该块的多个 query，使计算 tile 更饱满。热门块可能造成工作分布不均，因此还需要分块调度和结果合并。索引器的 Top-K 只关心大小次序，指数归一化并不改变单个分数序列的排序，可直接在 logits 上选择。

## 五、计算量与缓存：不要混淆

忽略头数和维度，$L$ 是上下文长度，$kB$ 是每组主注意力预算。

| 路径 | Prefill | Decode 单 query |
| --- | --- | --- |
| Dense GQA 主注意力 | $O(L^2)$ | $O(L)$ |
| MSA 主注意力 | $O(LkB)$ | $O(kB)$ |
| MSA 索引打分 | $O(L^2)$ | $O(L)$ |

在 1,048,576 token 的示例中，单组成熟历史上的主配对从 1,048,576 降到 2,048，理想配对数比为 512；这不是整层或全模型速度比。索引器仍扫描历史，且原始历史 KV 不能随意删除。

按相同元素精度 $p$（字节）估算，M3 的四组主 KV、头维度 128 为：

$$C_{\mathrm{main}}=2\times4\times128\times p=1024p\ \text{bytes/token/layer}$$

因此 MSA 本身主要减少主 attention 的访问量，不直接缩短历史 KV 的存储长度。额外索引缓存也需要容量。若当前 token 未检索到某块，下个 token 仍可能需要它。

## 六、训练和实测如何看？

Top-K 是离散选择，不能单靠最终语言模型损失直接学习索引排序。训练时用主注意力分布指导轻量索引器，例如在选定集合上最小化 $D_{\mathrm{KL}}(P_{\mathrm{main}}\Vert P_{\mathrm{index}})$；索引损失隔离于 backbone，先让索引器适应目标分布，再进行稀疏继续训练，或从头训练稀疏模型。

KL（Kullback-Leibler divergence）衡量两个概率分布的差异：$D_{\mathrm{KL}}(P\Vert R)=\sum_jP_j\log(P_j/R_j)$。教师概率为同组主头的 softmax 概率均值，学生概率为该组索引分数的 softmax（训练用；推理排序无需 softmax）。stop-gradient 只让这项辅助损失更新索引支路，避免主网络为了迎合一个较弱的索引器而改变表示。

原论文报告在 109B 实验模型、百万上下文条件下，attention 理论计算量比 GQA 低约 28.4 倍；H800 上报告 prefill 14.2 倍、decode 7.6 倍 attention 实测加速。不能把这些数字直接套用到任意 API 或不同 GPU。

## 七、与其他注意力机制如何区分？

| 技术 | 主 KV 形式 | 检索范围与粒度 |
| --- | --- | --- |
| GQA | 多组共享独立 K、V | 全历史 |
| DSA | MLA latent | 动态选 token |
| MSA | GQA，独立 K、V | 每组动态选连续历史块 |
| [MSA2](msa2.md) | 单个共享 KV 向量 | 所有主头共用细粒度块，索引可提前两层 |
| [CSA2](csa2.md) | 经过压缩的历史表示 | 压缩后条目、跨层复用 |

**速记：MSA = GQA + 每组独立的轻量块索引 + 块内真实注意力。** 下一代 MSA2 强调进一步压低 KV 的实际字节数以及让索引和存储访问与计算并行。

[BrowSA](browsa.md) 也按 GQA 组选块，但采用输入语义结构与物理 KV 页重排，不需要训练专门的索引器。

## 八、原始资料

- [MiniMax Sparse Attention，2026 年 6 月](https://arxiv.org/abs/2606.13392)，重点看 §3、§4 和 §5。
- [MiniMax-AI/MSA 官方内核](https://github.com/MiniMax-AI/MSA)。
- [MiniMax-M3 模型页面](https://github.com/MiniMax-AI/MiniMax-M3)。
- 延伸阅读：[MSA2](msa2.md)、[MFlashKV](mflashkv.md)、[GQA](gqa.md)、[MQA](mqa.md)。
