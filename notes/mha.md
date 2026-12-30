## 一、为什么需要 Attention？

Transformer 没有 RNN 那样逐步传递的隐状态；它让每个位置根据当前内容，直接从其它位置聚合信息。拿“上海今天下雨，它……”为例，当前 token 可以根据上下文把注意力更多分给“上海”或“下雨”，而不是只读取相邻位置。

对一个长度为 $L$、隐藏维度为 $D$ 的序列，输入矩阵为 $X\in\mathbb R^{L\times D}$。通过三个学习到的投影得到 Query、Key、Value：

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V$$

$Q$ 表示当前 token 要找什么；$K$ 表示每个位置可以按什么特征被找到；$V$ 是找到之后真正读取的内容。注意力的核心不是简单相似度，而是相似度经过归一化后作为信息聚合权重。

![Q/K/V 与注意力数据流](../dist/diagrams/mha.svg)

## 二、计算流程：从分数到聚合

对某一个 head，令头维度为 $d_k$，值维度为 $d_v$：

$$S=\frac{QK^T}{\sqrt{d_k}}+M,\qquad A=\mathrm{softmax}_{row}(S),\qquad O=AV$$

$M$ 是因果掩码：未来位置取负无穷，已可见位置取 0。除以 $\sqrt{d_k}$ 是为了避免维度升高时点积方差变大，使 softmax 过早饱和。

举例：一个 query 对三条历史 key 的缩放分数是 2、1、0，则 softmax 权重约为 0.665、0.245、0.090。输出是三条 value 的加权和，而不是只取最高分的 value。

## 三、为什么要多个 Head？

MHA（Multi-Head Attention）让不同头具有独立的线性投影，可以在不同表示子空间中建立不同的关系。

$$\mathrm{MHA}(X)=\mathrm{Concat}(O_1,\ldots,O_H)W_O$$

通常 $H d$ 与隐藏维度同量级。各头不是固定分工的规则模块，而是训练学习的表示。MHA 的 K/V 也按 head 区分，因此必须存储每一组历史 K/V。GQA、MQA 就是针对这个成本优化；MLA 则从低秩潜表示角度优化。

## 四、Prefill 与 Decode 到底差在哪？

Prefill 同时处理整段提示。因果注意力最多需要 $L(L+1)/2$ 个 query-key 配对/头。如果矩阵乘法按一次 FMA=2 FLOPs，忽略 softmax、投影等，等维 $d$ 的两次核心乘法约为 $2 H d L(L+1)$ FLOPs。

Decode 每轮产生一个新 token，只需要计算新位置的 Q/K/V。旧 token 的 K/V 来自缓存。每个新 token 的核心 attention 成本约：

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
