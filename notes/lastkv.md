## 一、为什么还要从「层数」压缩 KV Cache？

**LastKV（Last Layer Key-Value Cache is All You Need，末层键值缓存共享）** 是一种修改 Transformer 注意力连接方式的模型架构。研究者于 2026 年 12 月开源语言、视频与 3D 新视角合成模型及推理实现。

先回顾 [MHA](mha.md) 与 [GQA](gqa.md)：每一层的 Query（查询）、Key（键）、Value（值）都来自该层输入的隐藏状态和投影矩阵。即使不同层的 KV 形状完全相同，其数值也不相同。普通自回归 Transformer 生成新 token 时，第 1 层只能读取历史 token 在第 1 层形成的 KV，第 2 层只能读取第 2 层的，依此类推。层数越多，需要保存的历史 KV 越多。

设网络有 $L$ 个全注意力层，已处理 $T$ 个 token，每层有 $H_{KV}$ 个 KV head，每头 K、V 都有 $d_h$ 个元素，每元素 $b$ 字节（例如 BF16（BFloat16）为 2）。忽略 batch、对齐、量化 scale 和临时工作区；一个 KV 条目指同一个 token 在一层中全部 KV heads 的 K 与 V：

$$B_{\mathrm{entry}}=2H_{KV}d_hb$$

$$B_{\mathrm{standard}}=LTB_{\mathrm{entry}}$$

$B_{\mathrm{entry}}$ 是每层每 token 的 KV 字节数，系数 2 表示 K 和 V 各一份；$B_{\mathrm{standard}}$ 是标准模型持久 KV 总字节数。[MLA](mla.md) 主要减少每个条目的维度，LastKV 主要减少需要保存历史的层数。两者优化的轴不同。

## 二、分块究竟是什么意思？

这里的 Chunk（分块）是沿着 token 序列切分连续区间，不是把网络的层拆开，也不是把若干 token 池化成一个 token。以 4 层网络、12 个 token、每块 4 个 token 为例：

- A 块：token 1、2、3、4；
- B 块：token 5、6、7、8；
- C 块：token 9、10、11、12。

计算顺序是先让 A 块通过全部 4 层，再让 B 块通过全部 4 层，最后处理 C 块。训练或预填充（Prefill）时，一块内部的多个 token 仍可并行做标准因果注意力，即每个 token 不能读取自己后面的 token。

![按 token 长度切块：A、B 完整经过所有层后，才成为 C 的历史](../dist/diagrams/lastkv-chunks.svg)

当处理 C 块时，A、B 块已经计算完毕，**它们的第 4 层 K 和 V 都已经存在**。因此可以让 C 的第 1～4 层共同读取 A、B 的第 4 层 KV，而 C 自己仍然在各层计算各自的 KV。这里先忽略上一块的边界混合细节（第四节再解释）。

| 当前 C 块的层 | 普通 Transformer 读取历史 A/B | LastKV 读取历史 A/B | 本块 C |
| --- | --- | --- | --- |
| 第 1 层 | A/B 的第 1 层 KV | A/B 的第 4 层 KV | 第 1 层 KV |
| 第 2 层 | A/B 的第 2 层 KV | A/B 的第 4 层 KV | 第 2 层 KV |
| 第 3 层 | A/B 的第 3 层 KV | A/B 的第 4 层 KV | 第 3 层 KV |
| 第 4 层 | A/B 的第 4 层 KV | A/B 的第 4 层 KV | 第 4 层 KV |

![普通注意力逐层保留历史与末层共享历史的对照（简化版）](../dist/diagrams/lastkv-sharing.svg)

四层读取的是同一份历史 KV，而不是为四层分别复制。历史中的每一个 token 仍可被注意力直接访问。因此这不是历史截断，也不是稀疏选块；Chunk 是处理和共享缓存的边界，不是注意力可见范围的限制。

## 三、Attention 到底怎么计算？（附维度）

采用行向量约定，省略 batch、输出投影和 head 编号；为便于讲解只看一个 Q/K/V head，并假设各层 K/V 头维相同。设：

| 符号 | 含义 / 形状 |
| --- | --- |
| $L$、$C$、$T$ | 层数、每块 token 数、已处理 token 数 |
| $c$、$\ell$ | 当前块编号（从 1 起）、当前层编号（从 1 起） |
| $d_h$ | 每个注意力头的维度 |
| $Q_c^\ell,K_c^\ell,V_c^\ell$ | 当前块第 $\ell$ 层的 Q、K、V，各为 $C\times d_h$ |
| $K_{<c}^L,V_{<c}^L$ | 此前所有完整块的末层 K、V，各为 $(c-1)C\times d_h$ |
| $[X;Y]$ | 把矩阵 $X$、$Y$ 沿 token 行方向拼接；列数相同 |

LastKV 的简化公式如下（暂不考虑紧邻上一块的门控混合）：

$$\widehat K_c^\ell=[K_{<c}^L;K_c^\ell],\qquad
\widehat V_c^\ell=[V_{<c}^L;V_c^\ell]$$

带帽子的 $\widehat K,\widehat V$ 表示这次 attention 实际读取的 K、V，每个都是 $cC\times d_h$，并非新增一份长期缓存。实现可以分别读取共享历史和当前块，不需要每层复制整个拼接结果。

$$S_c^\ell=\frac{Q_c^\ell(\widehat K_c^\ell)^T}{\sqrt{d_h}}+M_c$$

这里 $S_c^\ell$ 是 $C\times cC$ 的分数矩阵；括号后的上标 $T$ 表示矩阵转置（此处不是序列长度）。$M_c$ 是同形状的因果 Mask（掩码）：未来位置填负无穷，其余为 0；此前块都位于当前块之前，因此可见。缩放因子 $\sqrt{d_h}$ 与普通 MHA 相同。

$$A_c^\ell=\operatorname{softmax}_{\mathrm{row}}(S_c^\ell)$$

$$O_c^\ell=A_c^\ell\widehat V_c^\ell$$

$A_c^\ell$ 是每个 query 对所有可见 token 的注意力权重，沿行归一化；$O_c^\ell$ 是本 head 的输出，维度 $C\times d_h$。和标准注意力的最大区别在于历史 K/V 的来源，不是 Softmax 或矩阵乘法本身。

沿用 4 层、4 token/块的例子，令 $d_h=8$。第 3 块的第 1 层中，Q 是 $4\times8$；前两块共享历史 K 是 $8\times8$，与本层当前 K 的 $4\times8$ 拼接得到 $12\times8$。于是 $QK^T$ 为 $4\times12$，再乘 $12\times8$ 的 V，输出 $4\times8$。第 2、3、4 层也用相同来源的历史 KV，但自己的 Q、当前块 KV、注意力权重仍各不相同。

## 四、上一块为什么还需要暂时保留逐层 KV？

直接跨块从本层 KV 切换到末层 KV，可能导致块边界的预测质量突然下降。作者为距离当前块最近的上一块增加了一个可学习的混合门控：

$$\widetilde K_{c-1}^{\ell}=(1-\alpha^\ell)K_{c-1}^{\ell}
+\alpha^\ell K_{c-1}^{L}$$

$$\widetilde V_{c-1}^{\ell}=(1-\alpha^\ell)V_{c-1}^{\ell}
+\alpha^\ell V_{c-1}^{L}$$

$K_{c-1}^{\ell},V_{c-1}^{\ell}$ 是上一块的本层 KV，$K_{c-1}^L,V_{c-1}^L$ 是上一块的末层 KV；每个在单头示例下的形状都是 $C\times d_h$。带波浪号的结果是混合 KV；$\alpha^\ell$ 为 0～1 的可学习 sigmoid 门控（实践中每个 KV head 独立）。这里是逐元素加权和，不是矩阵乘法。

例如某个 Key 的两个元素在浅层是 [2, 4]，末层为 [6, 8]，若门控为 0.25，则混合得到 [3, 5]。这是说明公式的虚构数值，不是训练得到的真实门控。门控只针对紧邻的上一块，更老的块只读末层共享历史。

一块结束时记录末层 KV；当它不再是紧邻上一块时，逐层 KV 不再需要。这样既保留近处本层表示，又让较远的历史共享同一份深层表示。

## 五、KV Cache 到底减少多少？

假设各层的 KV 宽度相同，底层实现真正去重共享缓存，并在刚完成整数个块的边界（$T\ge C$）统计持久缓存。LastKV 保留每个已处理 token 的一份末层 KV，最近完成的一块额外保留其余 $L-1$ 层：

$$N_{\mathrm{LastKV}}=T+(L-1)C$$

其中 $N_{\mathrm{LastKV}}$ 是 KV 条目数，而非 token 数。标准模型为 $N_{\mathrm{standard}}=LT$。因此字节数比例为：

$$\frac{B_{\mathrm{LastKV}}}{B_{\mathrm{standard}}}
=\frac{[T+(L-1)C]B_{\mathrm{entry}}}{LTB_{\mathrm{entry}}}
=\frac{T+(L-1)C}{LT}$$

若一共有 $n$ 个完整块，则 $T=nC$，比例进一步化简：

$$\frac{n+L-1}{Ln}\longrightarrow\frac{1}{L}\quad(n\to\infty)$$

示例：4 层、3 块、每块 4 token，A/B 只保留第 4 层 KV，C 是最新完成块，仍保留各层以便后续混合。缓存从 $4\times12=48$ 个条目减至 $12+3\times4=24$ 个条目，减半。32 层、100 块的长上下文场景，缓存从 3200 份层块减至 131 份，下降约 95.9%。

![长历史只留末层，最近完整块额外保留逐层 KV](../dist/diagrams/lastkv-cache.svg)

再用一个接近实际的假设估算：32 个全注意力层、8 个 KV heads、每头 128 维、BF16，块长 4096 token，处理 131072 token（32 个完整块）。每层每 token 为 4096 字节（4 KiB）。

- 标准缓存：32 × 131072 × 4096 B = 16 GiB。
- LastKV： (131072 + 31 × 4096) × 4096 B = 0.984375 GiB。
- 理想持久 KV 减少约 93.85%，约 16.25 倍压缩。

注意，这只是块边界、含最近块保留的理论逻辑缓存。正在处理的下一块还会生成逐层 KV，需要额外空间；运行时峰值显存、模型权重、激活、临时转换及分片等不包含在此。上下文短或块长接近上下文长度时，节省比例会远小于理想 $1/L$。实际模型可能采用混合线性/全注意力层、不同 KV 格式，需按实际配置计算。

## 六、Prefill 与 Decode 的差别：为什么不能直接给现有模型用？

- **Prefill**：各块依次通过整座网络，当前块内仍有因果 attention 的并行性。但后块的浅层必须等待前块末层 KV 就绪，跨块存在依赖；块太小会降低并行效率。
- **Decode**：生成时仍是逐 token、逐层运行，本层本块的 KV 不断追加；只在整个块完成时把末层写入共享历史，并应用上述近邻混合策略。
- **模型训练**：普通 Transformer 的浅层 Query 原本学习的是匹配本层历史 Key，末层的 Key 表达并不天然兼容。因此必须从头训练或在已有模型权重基础上继续适配，不能在推理时直接丢弃所有浅层历史。
- **计算与带宽**：每层仍对全部可见历史位置计算 attention。长为 $T$ 的序列，标准 dense causal attention 的配对数量与 $T^2$ 同阶，LastKV 不自动把它变为线性。相同共享 KV 仍可能在各层被重复读取，减少驻留容量不等价于同倍减少 FLOPs、访存流量或单用户延迟。

另一项架构上的变化是跨块的深层到浅层反馈。处理后一个块时，浅层可以利用之前块已经经过深层处理的表示，给后续 token 提供新的信息通路。作者消融实验显示该反馈路径对长上下文任务重要，而不是单纯在生成最后目标时把缓存替换成末层。

## 七、实际效果与相关技术

作者发布的 LastKV-Qwen4-Preview 基于 Qwen4-35B-A3B。原模型有 10 个全局注意力缓存层，改造后共享其中最末的全局注意力层（编号 L27，即从 0 开始计数的第 27 层），其他混合结构不能简单套用 40 层全注意力的公式。报告在不足 0.1% 原预训练算力的继续训练下，16 项基准均分 62.0 vs 64.9。

| 指标 | 原模型 | LastKV |
| --- | --- | --- |
| BF16 全局历史 KV/token（不含近块等其他开销） | 20 KiB | 2 KiB |
| 单张 H100 80GB、256K 上下文、FP8，演示并发数 | 6 | 32 |
| 同一演示的稳态总 decode 吞吐 | 740 token/s | 1849 token/s |

这里的并发与吞吐为作者报告的 vLLM V1 实验，独立无前缀复用请求，不能理解成每用户速度加快 2.5 倍。LastKV-H3 视频实现也报告显著降低长历史缓存，但并发容量增长不代表视频生成单路速度同比例提升。

| 相关技术 | 各自优化的轴 |
| --- | --- |
| [GQA](gqa.md)、[MQA](mqa.md) | 同一层内减少独立 KV heads |
| [MLA](mla.md) | 同一层内压缩每个 token 的 KV 表示 |
| [DSA](dsa.md)、[MSA](msa.md) | 每次注意力选择较少历史位置或块 |
| [CSA2](csa2.md) | 历史序列压缩，再跨层共享主 KV/索引，并可复用 Top-K |
| LastKV | 已完成的历史块直接使用指定末层的 KV，保留全历史 token |
| [MFlashKV](mflashkv.md) | 改变 KV 存放位置和读取调度，而非让各层共用同一 KV 值 |

**速记：LastKV 把历史 KV 的「每层一份」改为「多数历史只留末层一份」；当前块仍独立计算、上一块门控混合。它主要省容量，在长上下文、高并发时最有价值。**

## 八、原始资料

- [LastKV 项目页与交互式缓存示意](https://zefancai.com/LastKV.github.io/)。
- [研究者发布博客（中文，2026 年 12 月）](https://zefancai.com/blog/lastkv/)：架构、消融、语言与视频实验。
- [跨块递归与训推一致性技术说明](https://zefancai.com/blog/lastkv-rl/)。
- [LastKV 官方开源仓库](https://github.com/Zefan-Cai/LastKV)。
