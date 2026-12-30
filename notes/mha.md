## 一、为什么需要 Attention？

Transformer 没有 RNN 那样逐步传递的隐状态；它让每个位置根据当前内容，直接从其它位置聚合信息。拿“上海今天下雨，它……”为例，当前 token 可以根据上下文把注意力更多分给“上海”或“下雨”，而不是只读取相邻位置。

对一个长度为 $L$、隐藏维度为 $D$ 的序列，输入矩阵为 $X\in\mathbb R^{L\times D}$。其中 $L$ 是 tokenizer 切分后这一序列的 token 数（不是字数或单词数），$D$ 是每个 token 的隐藏向量维度（hidden size）。例如 100 个 token、hidden size 4096，则 $X$ 的形状为 $100\times4096$。忽略 batch 维度和 bias，通过三个学习到的投影得到 Query、Key、Value：

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V$$

$Q$ 表示当前 token 要找什么；$K$ 表示每个位置可以按什么特征被找到；$V$ 是找到之后真正读取的内容。注意力的核心不是简单相似度，而是相似度经过归一化后作为信息聚合权重。

设有 $H$ 个注意力头，每头 Query/Key 维度为 $d_k$，Value 维度为 $d_v$。常见设置 $d_k=d_v=d$ 且 $Hd=D$。以下采用行向量约定 $Q=XW_Q$；某些框架的线性层权重实际存储为转置形式。

| 符号 | 所有头合并时的形状 | 单个头的形状 |
|---|---|---|
| $X$ | $L\times D$ | 所有头共享输入 $L\times D$ |
| $W_Q,W_K$ | $D\times(Hd_k)$ | $D\times d_k$ |
| $W_V$ | $D\times(Hd_v)$ | $D\times d_v$ |
| $Q,K$ | $L\times(Hd_k)$ | $L\times d_k$ |
| $V$ | $L\times(Hd_v)$ | $L\times d_v$ |

例如 $D=4096,H=32,d_k=d_v=128$，合并后的三个投影矩阵都是 $4096\times4096$，各有 16,777,216 个参数（不计 bias）。每个头对应其中 $4096\times128$ 的一组列；它的输出 128 维由原始全部 4096 维线性组合得到。**常见布局中连续划分的是投影后的 Q/K/V，而不是原始隐藏向量 X。** 实现中通常把投影结果 reshape 为 $L\times H\times d$，再转置以便按 head 执行计算。

![Q/K/V 与注意力数据流](../dist/diagrams/mha.svg)

## 二、计算流程：从分数到聚合

对某一个 head，令头维度为 $d_k$，值维度为 $d_v$：

$$S=\frac{QK^T}{\sqrt{d_k}}+M,\qquad A=\mathrm{softmax}_{row}(S),\qquad O=AV$$

| 单头计算 | 形状 | 含义 |
|---|---|---|
| $Q$ | $L\times d_k$ | 每个 token 的查询 |
| $K^T$ | $d_k\times L$ | Key 的转置 |
| $S=QK^T/\sqrt{d_k}+M$ | $L\times L$ | 每对 query-key 的分数（含掩码） |
| $A=\mathrm{softmax}_{row}(S)$ | $L\times L$ | 每个 query 对可见 token 的归一化权重 |
| $V$ | $L\times d_v$ | 每个 token 的内容向量 |
| $O=AV$ | $L\times d_v$ | 每个 query 得到新的 value 向量 |

矩阵 $S$ 的第 $i$ 行、第 $j$ 列对应 token $i$ 的 Query 与 token $j$ 的 Key；$A$ 的第 $i$ 行是一套对历史 token 的权重，行内归一化后权重之和为 1。$A$ 是随输入动态计算的注意力权重，不是像 $W_Q,W_K,W_V$ 那样的可训练参数。共有 $H$ 张独立的分数矩阵，合计形状 $H\times L\times L$（逻辑形状；融合内核并不一定物化整张矩阵）。

$M$ 是因果掩码：未来位置取负无穷，已可见位置取 0。除以 $\sqrt{d_k}$ 是为了避免维度升高时点积方差变大，使 softmax 过早饱和。

举例：一个 query 对三条历史 key 的缩放分数是 2、1、0，则 softmax 权重约为 0.665、0.245、0.090。输出是三条 value 的加权和，而不是只取最高分的 value。

## 三、为什么要多个 Head？

MHA（Multi-Head Attention）让不同头具有独立的线性投影，可以在不同表示子空间中建立不同的关系。

$$\mathrm{MHA}(X)=\mathrm{Concat}(O_1,\ldots,O_H)W_O$$

将 $H$ 个形状为 $L\times d_v$ 的单头输出沿特征维拼接，得到 $L\times (Hd_v)$；再乘输出投影 $W_O\in\mathbb R^{(Hd_v)\times D}$，恢复为 $L\times D$，便于残差连接。例如 32 头各输出 $L\times128$，拼接后是 $L\times4096$，再乘 $4096\times4096$ 的 $W_O$，最终仍为 $L\times4096$。

**为什么一个 4096 维大头不等于 32 个 128 维小头？** 在 $Hd=D$ 时，两者核心矩阵乘法的 FLOPs 基本相同（每对 query-key，QK 点积约 $2D$ FLOPs，AV 聚合也约 $2D$；多头 softmax 数量更多）。输出形状也相同，但单头只用一套权重聚合全部维度，多头能为每个子空间独立计算权重。

举一个 4 维、两个可见 token 的例子（固定 V，比较拼接前后的聚合结果，不含最终输出投影）：

- 两个 value 分别是 $V_1=[1,2,3,4]$、$V_2=[5,6,7,8]$。
- 单头：权重 $[0.9,0.1]$，四维同时聚合，输出 $[1.4,2.4,3.4,4.4]$。
- 双头：第一头权重 $[0.9,0.1]$，第二头权重 $[0.1,0.9]$，分别聚合两个维度，拼接得到 $[1.4,2.4,6.6,7.6]$。

同样的输出维度，可以表达不同的注意力分布。多个头能分别从不同历史位置读取不同类型的信息。各头不是固定分工的规则模块，而是训练学习的表示。MHA 的 K/V 也按 head 区分，因此必须存储每一组历史 K/V。[MQA](mqa.md) 先让全部 Q heads 共享一组 K/V，[GQA](gqa.md) 再通过分组折中；MLA 则从低秩潜表示角度优化。

## 四、Prefill 与 Decode 到底差在哪？

Prefill 同时处理整段提示。因果注意力最多需要 $L(L+1)/2$ 个 query-key 配对/头。如果矩阵乘法按一次 FMA=2 FLOPs，忽略 softmax、投影等，等维 $d$ 的两次核心乘法约为 $2 H d L(L+1)$ FLOPs。

Decode 每轮产生一个新 token，只需要计算新位置的 Q/K/V。旧 token 的 K/V 来自缓存。设 $L$ 为此时可见的 token 总数（包含当前 token），单头的新 $Q$ 是 $1\times d_k$，完整可见 $K^T$ 是 $d_k\times L$，因此分数和权重只需 $1\times L$；与 $L\times d_v$ 的 $V$ 相乘，得到 $1\times d_v$。所有头拼接并投影后得到 $1\times D$。当 $d_k=d_v=d$ 时，每个新 token 的核心 attention 成本约：

$$F_{decode}\approx4H dL$$

注意：不是重新跑整个历史前缀，但仍要读取长历史缓存。随着上下文增长，解码可能被 KV 读取带宽限制。

## 五、把显存算出来

普通等维 MHA/GQA 的缓存：

$$M_{KV}=2BLNH_{kv}db$$

$B$ 是序列数，$N$ 是层数，$H_{kv}$ 是 KV 头数，$b$ 是字节/元素。

| 例：32 层、32 KV heads、128 维、BF16 | 缓存 |
|---|---:|
| 每 token | 512 KiB |
| 8,192 token | 4 GiB |
| 131,072 token | 64 GiB |

这里只统计单序列完整 KV，未计权重、对齐、计算缓冲区、TP 分片。打开[首页 KV 估算器](../dist/index.html#calculator)可以调整这些参数。

## 六、常见误区与优化入口

- FlashAttention 不改变完整注意力数学定义，它优化分块与 IO，并非把所有头合并。
- GQA/MQA 降低主 KV 头数，但 Q head 数通常不变，配对规模仍随长度增长。
- DSA、SWA 减少实际参与注意力的历史位置；CSA 则减少存下来的全局历史条目数。
- Attention 二次复杂度主要说的是整段 prefill 核心配对；单步 decode 的全注意力配对数量是线性的。

**记忆点：** MHA 的三大成本轴分别是头数/维度、序列长度和层数。后面的技术就是沿这些轴和硬件 IO 做文章。

## 原始资料

- [Attention Is All You Need（2017），§3.2](https://arxiv.org/abs/1706.03762)
- [GQA（2023）](https://arxiv.org/abs/2305.13245)
