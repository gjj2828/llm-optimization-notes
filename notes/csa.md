## 一、DSA 之后还剩什么问题？

DSA 少算很多历史位置，但为了后续 query 可从任意位置选择，仍要保存全部可选的 KV 与索引键。如果百万上下文中每层仍有百万主 KV 条目，即使单条又经过 MLA 或数值量化，缓存也会很大。

CSA（Compressed Sparse Attention）多做一步：**先沿序列维度压缩历史，再在压缩条目中选择相关位置**。HCA（Heavily Compressed Attention）则用更高的压缩率，并对压缩后的历史做密集 attention。

![CSA 与 HCA：压缩相同历史，选择路径不同](../dist/diagrams/csa.svg)

## 二、历史序列压缩具体是什么？

本文的压缩发生在序列轴：若隐状态输入为 $L\times D$、每条压缩主 KV 的表示维度为 $d_{KV}$，则压缩器输出逻辑形状约 $(L/m)\times d_{KV}$。$D$ 为 hidden size，$d_{KV}$ 为压缩条目维度，二者不必相等。压缩器不仅改变 shape，还学习如何从一组相邻位置的隐状态聚合信息。

假设原始可见历史长度 $L$，压缩倍率 $m$，主 KV 条目数近似 $\lfloor L/m\rfloor$（实际边界依压缩器和因果掩码）。每个条目是训练得到的聚合表示，不是 token 文本拼起来，也不是可无损逐字恢复的压缩档案。

V4 的 CSA 压缩器存在重叠：压缩比 $m$ 时，每个主条目由约 $2m$ 个原始位置参与构成，相邻条目重叠部分。位置编码也参与压缩过程。CSA2 简化为非重叠压缩，去除压缩器中的 APE，并由主 KV 投影生成索引 K。

## 三、CSA：压缩之后还要选 Top-K

对当前 query，索引器评估可见压缩位置，再选相关条目：

$$C=\mathrm{Compress}(H),\quad \mathcal S_t=\operatorname{TopK}(\mathrm{Index}(q_t,C))$$

$$O_t=\mathrm{Attention}\left(q_t,[C_{\mathcal S_t};KV_{SWA}]\right)$$

$H$ 表示历史隐状态矩阵，$C$ 为压缩条目矩阵，$t$ 为当前 query 位置，$q_t$ 为主查询（索引查询从该位置另行构造），$\mathcal S_t$ 为选出的压缩条目 ID 集合，$C_{\mathcal S_t}$ 为从 C 中 gather 出的主条目，$KV_{SWA}$ 为局部窗口缓存。分号表示沿历史条目轴拼接，不是把特征维度拼合。若选 k 个全局条目、局部 W 个可见 token，单 head 的主分数形状为 $1\times(k+W)$，对这两种表示组成的历史集合一起归一化。

保留近期原始窗口，可以避免压缩掉近期细节，也可以在压缩块尚未完整时保持局部信息可见。

示例 $L=131072,m=4$；得到约 32,768 主条目，而不是 131,072。假设取 Top-512，主注意力至多读取这 512 个全局条目加窗口 KV；每条可能覆盖多个原始 token 的信息。

## 四、HCA：为什么不再跑 Indexer？

如果压缩比进一步提高，例如 $m=128$，131,072 token 约只剩 1024 个全局条目。直接对压缩后的所有条目 attention 可能比先做复杂检索更合适；仍配合近期 SWA。HCA 的全局部分没有 Top-K 选择，但它绝不是对原始全部 token 做完整注意力。

| 路径 | 131,072 个原始 token | 全局主注意力 |
|---|---:|---:|
| DSA（未压缩） | 131,072 条可选 | Top-K |
| CSA m=4 | 32,768 条可选 | Top-K |
| HCA m=128 | 1,024 条 | 全部压缩条目 |

以上为简化的成熟历史示例。实际 Top-K 与窗口大小、各层配比依 checkpoint。

## 五、复杂度与显存如何区别？

若每条主 KV 字节数为 $v$、有 $N_g$ 个独立产生全局 KV 的层，单序列全局主 KV 近似：

$$M_{global}\approx N_g\frac{L}{m}v$$

$L$ 是原始 token 数，$m$ 是压缩比，$v$ 是每个压缩条目的总字节数（含 K/V 布局，不是单元素字节数），$N_g$ 只统计独立维护全局缓存的层，k 是 Top-K 条目预算，W 是局部窗口 token 上限。例如 $L=1024,m=4,N_g=10,v=256$ B，则全局主缓存约 $10\times256\times256=655360$ B，即 640 KiB。

不含索引键、局部窗口等。CSA 核心 attention 每步至多 $O(k+W)$；全域索引器仍至少扫描 $O(L/m)$ 个条目。HCA 核心 attention 每步约 $O(L/m+W)$；prefill 整段累积成本约 $O(L^2/m+LW)$。这里固定头数和维度，并不等于全模型复杂度。

## 六、与 CSA2 的区别和取舍

CSA/HCA 的共同点是序列压缩，前者用内容相关筛选、后者更强压缩后遍历。CSA2 进一步引入 Full / Reindex / Reuse，让层间共享 cache，减少索引重复和读取，并引入分层候选池。它们都与模型结构和训练耦合，不能假定拿任意权重打开一个配置即可使用。

**记忆点：** DSA 是在原始历史中找，CSA 在压缩历史中找，HCA 在高度压缩历史中全部看，CSA2 还让层之间复用。

## 原始资料

- [DeepSeek-V4.1-Flash 技术报告 §2.3 对 V4 CSA 的回顾](https://arxiv.org/html/2609.19969v1#S2.SS3)
- [NVIDIA TensorRT-LLM Sparse Attention](https://nvidia.github.io/TensorRT-LLM/latest/features/sparse-attention.html)
