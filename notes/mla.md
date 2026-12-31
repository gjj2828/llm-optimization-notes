## 一、为什么有了 GQA 还需要 MLA？

解码时历史 K/V 缓存随 token 数线性增长。[MQA](mqa.md) 让所有 Query heads 共享一组显式 K/V，[GQA](gqa.md) 则按组共享。DeepSeek-V2 的 MLA（Multi-Head Latent Attention，多头潜在注意力）采用另一个思路：**先为每个 token 保存一个共享的低维表示，再让不同头通过各自的投影从这个表示中构造 K 和 V。**

MQA 中所有头直接使用相同的 K/V；MLA 中所有头共用 latent，却可以形成各自不同的 K/V。MLA 主要优化每个历史 token 要保存多少数据，而不是减少它能被哪些 query 看到。

![MLA 的潜向量与解耦位置分量](../dist/diagrams/mla.svg)

## 二、低秩联合压缩与重构

### 1. 先把符号说清楚

这里沿用 DeepSeek 论文的**单 token 列向量**写法。前面的 MHA 章节用了整段序列矩阵 $Q=XW_Q$，那是行向量约定；本章用 $q=Wh$，权重矩阵形状因此转置，但计算意义不变。

| 符号 | 含义 |
|---|---|
| $t$ | 当前 query 所在的 token 位置；例如正在处理第 100 个 token |
| $s$ | 被当前 query 读取的历史 token 位置，因果注意力有 $1\le s\le t$ |
| $i$ | 注意力头编号，$1\le i\le H$ |
| $D$ | 隐藏维度（hidden size） |
| $H$ | Query head 数 |
| $d_h$ | 每头的内容 Q/K/V 维度，相当于前文的 head dimension $d$ |
| $d_c$ | KV 压缩维度，其中小写下标 c 表示 compression / compressed，不是 token 位置 |
| $d_R$ | 专门用于 RoPE 的位置分量维度 |
| $d'_c$ | Query 的压缩维度，和 KV 压缩维度不一定相等 |

上标只是用途标签，并不是乘方：

| 上标或变量 | 含义 |
|---|---|
| $c^{KV}$ | 小写 c 是压缩后的 latent vector，即 K 和 V 联合使用的潜向量 |
| $C$ | Content，内容分量，例如 $k^C$；不是压缩维度 $d_c$ |
| $R$ | RoPE，位置分量，例如 $k^R$ |
| $D$ 在 $W^{DKV}$ 中 | Down-projection，下投影；不是 hidden size |
| $U$ 在 $W^{UK},W^{UV}$ 中 | Up-projection，上投影；K、V 分别表示 Key、Value |
| $T$ | 矩阵转置，例如 $(W_i^{UK})^T$ |

以下先忽略 RoPE、bias、归一化和 batch，专注于联合压缩和矩阵吸收。以 DeepSeek-V3 的配置为具体参照：$D=7168,H=128,d_h=128,d_c=512,d_R=64,d'_c=1536$。注意 $Hd_h=16384$，并不要求等于 $D$。

### 2. 下投影：用一个 latent 同时表示 K 和 V

对第 $t$ 个 token，当前层隐藏向量是 $h_t$，维度为 $D\times1$。MLA 先做一层学习得到的线性映射：

$$c_t^{KV}=W^{DKV}h_t$$

维度完全对应：

$$ (d_c\times D)(D\times1)=d_c\times1 $$

例如 V3 将 7168 维隐藏向量通过 $512\times7168$ 的矩阵映射到 512 维的 $c_t^{KV}$。K 和 V 都来自这一份 latent，所以称为**联合压缩**。并非先计算两份完整的 K/V，再把它们打包压缩。

### 3. 上投影：不同头从同一个 latent 获得不同 K/V

对第 $i$ 个 head，内容 key 和 value 的展开公式为：

$$ k_{t,i}^{C}=W_i^{UK}c_t^{KV},\qquad v_{t,i}^{C}=W_i^{UV}c_t^{KV} $$

这里每个 K/V 上投影矩阵都是 $d_h\times d_c$，输出都是 $d_h\times1$。所有 head 共用输入 $c_t^{KV}$，但每个 head 的投影权重不同，K/V 两类投影也不相同。

| 对象（列向量约定） | 一般维度 | V3 示例 |
|---|---|---|
| $h_t$ | $D\times1$ | $7168\times1$ |
| $W^{DKV}$ | $d_c\times D$ | $512\times7168$ |
| $c_t^{KV}$ | $d_c\times1$ | $512\times1$ |
| $W_i^{UK},W_i^{UV}$ | $d_h\times d_c$ | $128\times512$ |
| $k_{t,i}^C,v_{t,i}^C$ | $d_h\times1$ | $128\times1$ |
| $W^{UK},W^{UV}$（全部头纵向拼接） | $(Hd_h)\times d_c$ | $16384\times512$ |
| 完整 $k_t^C,v_t^C$ | $(Hd_h)\times1$ | $16384\times1$ |

![联合低秩压缩：一个 latent 经不同上投影产生逐头 K 和 V](../dist/diagrams/mla-compression.svg)

512 维 latent 可以上投影为每类 16384 维的内容表示。若显式保存全部 K/V，每层每 token 要保存 32768 个元素；只保存 latent 时为 512 个元素（暂不含 RoPE）。从线性代数看，把两类投影合起来，相当于用两个较小矩阵分解一个大矩阵：

$$
\begin{bmatrix}k_t^C\\v_t^C\end{bmatrix}
=
\begin{bmatrix}W^{UK}\\W^{UV}\end{bmatrix}W^{DKV}h_t
$$

两个矩阵的乘积的秩至多为 $d_c$，这就是“低秩”的含义。完整输出虽然维度高，但独立的输入信息通过了一个 $d_c$ 维瓶颈。模型在训练期间学习如何使用这个低维表示，不是将任意已有 MHA 权重无损压缩。实际 V2/V3 还对 latent 做 RMSNorm 等操作，这里省略它们；后续吸收是在归一化之后使用的 latent 上推导，不需要把非线性操作移过矩阵。

## 三、矩阵吸收为何可以更快？

到这里已经能理解为什么只缓存 latent。但一个新问题是：每次 Decode，若为了计算注意力而把整个历史的 latent 重新扩展成所有头的 K/V，不就又需要大量计算和临时显存了吗？

答案是把运算顺序改一改。下面从 MHA 已经熟悉的 Score、Softmax、Output 三步开始，推导结果保持不变的两种变换。

### 1. Key 侧：把历史 Key 的上投影移到当前 Query 上

先看当前第 $t$ 个 token 的第 $i$ 个头，内容 query 是 $q_{t,i}^C$（$d_h\times1$）。对于任意历史位置 $s$，普通显式重构需要：

$$ k_{s,i}^C=W_i^{UK}c_s^{KV} $$

再计算该 query 与这个 key 的未缩放点积（暂不计 RoPE）：

$$ p_{t,i,s}=(q_{t,i}^{C})^T k_{s,i}^C $$

$p_{t,i,s}$ 是一个标量分数。代入重构公式：

$$ p_{t,i,s}=(q_{t,i}^{C})^T(W_i^{UK}c_s^{KV}) $$

矩阵乘法满足**结合律**：$A(BC)=(AB)C$。这里只是改变括号位置，没有改变三个因子的先后顺序：

$$ p_{t,i,s}=\big((q_{t,i}^{C})^T W_i^{UK}\big)c_s^{KV} $$

为了将括号里的结果写成列向量，利用转置性质 $(AB)^T=B^TA^T$，定义“吸收后”的 query：

$$ \widetilde q_{t,i}=(W_i^{UK})^T q_{t,i}^C $$

于是：

$$ \boxed{p_{t,i,s}=(\widetilde q_{t,i})^T c_s^{KV}} $$

| 计算路径 | 第一步 | 第二步 |
|---|---|---|
| 原始：先展开历史 K | $(d_h\times d_c)(d_c\times1)=d_h\times1$ | $(1\times d_h)(d_h\times1)=1\times1$ |
| 吸收：先变换当前 Q | $(d_c\times d_h)(d_h\times1)=d_c\times1$ | $(1\times d_c)(d_c\times1)=1\times1$ |

关键在于，固定当前 token $t$ 和 head $i$ 时，$\widetilde q_{t,i}$ 与历史位置 $s$ 无关。我们只需算一次，然后和所有历史 latent 做点积。例如历史有十万个 token，就不必为这个 head 分别展开十万个 key。

![Key 侧吸收：改变乘法结合顺序，把反复展开历史 Key 改为一次变换当前 Q](../dist/diagrams/mla-key-absorb.svg)

**手算一个小例子。** 为了方便验证，取 $d_c=2,d_h=3$，忽略缩放和 RoPE：

$$ W_i^{UK}=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\quad q_{t,i}^C=\begin{bmatrix}1\\2\\3\end{bmatrix},\quad c_s^{KV}=\begin{bmatrix}4\\5\end{bmatrix} $$

先展开 K：$k_{s,i}^C=[4,5,9]^T$，点积为 $1\times4+2\times5+3\times9=41$。

先变换 Q：$\widetilde q_{t,i}=[4,5]^T$，与 latent 点积为 $4\times4+5\times5=41$。

两种方式得到完全相同的未缩放分数。按原公式的分母缩放，再做 softmax，所得注意力权重也相同。

### 2. 注意力权重到底是什么？

在原来的 [MHA](mha.md) 章节中，$A=\mathrm{softmax}(S)$ 是注意力权重矩阵。这里为了明确三个下标，用 $a_{t,i,s}$ 表示：

$$
a_{t,i,s}=
\frac{\exp(p_{t,i,s}/\sqrt{d_h})}
{\sum_{r=1}^{t}\exp(p_{t,i,r}/\sqrt{d_h})}
$$

其中 $r$ 只是分母对所有可见位置求和时使用的临时索引。该式暂不含 RoPE，实际 MLA 使用下一节的完整分数和缩放因子。

$a_{t,i,s}$ 是一个标量，意思是“第 $t$ 个 query 的第 $i$ 个头，对第 $s$ 个 token 的注意力权重”。固定 $t,i$，全部 $s$ 的权重加起来等于 1；它们相当于该 head 的 A 矩阵第 $t$ 行。单步 Decode 时通常可简写成 $a_{i,s}$，省略固定的 $t$；不同 head 仍有不同权重。它不是可训练的投影矩阵。

### 3. Value 侧：先加权聚合 latent，再做一次上投影

普通 attention 根据权重对展开后的 value 加权求和：

$$ o_{t,i}=\sum_{s=1}^{t}a_{t,i,s}v_{s,i}^C $$

代入 $v_{s,i}^C=W_i^{UV}c_s^{KV}$：

$$ o_{t,i}=\sum_{s=1}^{t}a_{t,i,s}W_i^{UV}c_s^{KV} $$

因为所有历史位置使用的是同一个 $W_i^{UV}$，且权重 $a_{t,i,s}$ 是标量，根据矩阵乘法对加法的分配律、线性映射的齐次性，可以把这个矩阵提到求和符号外：

$$
o_{t,i}=W_i^{UV}\left(\sum_{s=1}^{t}a_{t,i,s}c_s^{KV}\right)
$$

定义聚合后的 latent：

$$ z_{t,i}=\sum_{s=1}^{t}a_{t,i,s}c_s^{KV}\in\mathbb R^{d_c} $$

于是单头输出变为：

$$ \boxed{o_{t,i}=W_i^{UV}z_{t,i}} $$

| 计算路径 | 先计算什么 | 再计算什么 |
|---|---|---|
| 原始 | 每个历史 latent 展开成 $d_h$ 维 V | 在 $d_h$ 维上加权求和 |
| 吸收 | 在 $d_c$ 维潜空间加权求和，得到 $z_{t,i}$ | 用 $d_h\times d_c$ 的上投影得到 $d_h$ 维输出 |

![Value 侧吸收：先用原权重聚合历史 latent，再一次性上投影](../dist/diagrams/mla-value-absorb.svg)

**再手算一个小例子。** 假设两个历史 latent 为 $c_1=[1,2]^T$、$c_2=[3,4]^T$（为简洁省略 KV 上标），注意力权重分别为 0.75、0.25，且：

$$ W_i^{UV}=\begin{bmatrix}1&0\\0&1\\2&1\end{bmatrix} $$

先展开 V：$v_1=[1,2,4]^T$，$v_2=[3,4,10]^T$，加权和：

$$ o=0.75v_1+0.25v_2=[1.5,2.5,5.5]^T $$

先聚合 latent：$z=0.75c_1+0.25c_2=[1.5,2.5]^T$，然后乘 $W_i^{UV}$，同样得到 $[1.5,2.5,5.5]^T$。

### 4. 为什么叫矩阵“吸收”？

上面只是把两个上投影从历史 token 一侧移到了当前 query 或输出一侧。进一步，前后的线性投影可以从代数上合并。

例如论文中的内容 query 由 Q 的压缩表示 $c_t^Q\in\mathbb R^{d'_c}$ 经 $W_i^{UQ}\in\mathbb R^{d_h\times d'_c}$ 得到。代入 Key 侧的吸收式：

$$ \widetilde q_{t,i}=\big((W_i^{UK})^TW_i^{UQ}\big)c_t^Q $$

括号内是与 token 无关的权重乘积，形状为 $d_c\times d'_c$，相当于把 Key 上投影合入内容 Query 的上投影。

同样，最终输出投影 $W^O\in\mathbb R^{D\times(Hd_h)}$ 可以沿列拆成每头一个 $W_i^O\in\mathbb R^{D\times d_h}$，拼接后乘矩阵等价于分头乘再相加：

$$
u_t=\sum_{i=1}^{H}W_i^Oo_{t,i}
=\sum_{i=1}^{H}(W_i^OW_i^{UV})z_{t,i}
$$

合并后的每头权重形状为 $D\times d_c$，最终 $u_t$ 仍为 $D\times1$。Value 上投影就这样可以合入输出投影。工程实现不一定实际存储这些更大的合并权重，可以采用融合或分解运算；重要的是不必逐个历史 token 重构 K/V。

### 5. 为什么实际推理可能更快，而不是单纯更少 FLOPs？

吸收后的内容点积和 value 聚合在 $d_c$ 维进行；V3 的 $d_c=512$，比原本的单头维度 $d_h=128$ 还大。即便忽略 RoPE，单个 Query head 对一个历史 token 的点积内积也需要更多元素，因此不能简单认为计算量按缓存压缩比降低。

真正的收益是避免每轮解码重新构造全部历史的高维 K/V，减少主缓存容量与重复的访存。多个 head 可以共用载入的同一份 latent；良好的融合 kernel 可充分利用这一点。尤其 Decode 通常对 HBM 带宽敏感，所以即使部分主计算增加，整体仍可能更快。Prefill 具有更大的并行矩阵计算规模，一些实现会选择显式展开 K/V 再调用高效 attention kernel。

**矩阵吸收不是数学上的近似**（忽略浮点舍入差异）；低秩结构本身是训练所得的表示能力约束。两者是不同的概念。

## 四、RoPE 为什么要解耦？

普通 RoPE（Rotary Position Embedding，旋转位置编码）按 token 位置旋转 Q/K。用 $R_s$ 表示历史位置 $s$ 对应的旋转矩阵。如果直接对 KV 展开后的整个内容 Key 做旋转，点积会变成：

$$ (q_{t,i}^C)^T R_t^T R_s W_i^{UK}c_s^{KV} $$

这里夹在 Q 和 $W_i^{UK}$ 之间的 $R_s$ 随历史位置 $s$ 变化。矩阵乘法虽满足结合律，却一般不满足交换律，不能随意将 $R_s$ 与 $W_i^{UK}$ 对调；于是无法一次性把 $W_i^{UK}$ 吸收到一个与 $s$ 无关的 query。

MLA 的办法是只给单独的位置分量应用 RoPE。内容分量维度为 $d_h$，位置分量维度为 $d_R$：

$$ k_{s,i}=[k_{s,i}^C;k_s^R],\qquad q_{t,i}=[q_{t,i}^C;q_{t,i}^R] $$

其中 $[x;y]$ 表示向量沿维度拼接；每头完整 Q/K 都是 $(d_h+d_R)\times1$。$q_{t,i}^R$ 是每头独立的位置 Query，$k_s^R$ 是所有头共享的 $d_R$ 维位置 Key（已经做过 RoPE）。注意 V 不需要拼接位置分量。

将完整的点积拆成两部分，实际 MLA 的 scaled score（基础缩放）为：

$$
S_{t,i,s}
=\frac{(q_{t,i}^{C})^T k_{s,i}^{C}+(q_{t,i}^{R})^T k_s^R}{\sqrt{d_h+d_R}}
=\frac{(\widetilde q_{t,i})^T c_s^{KV}+(q_{t,i}^{R})^T k_s^R}{\sqrt{d_h+d_R}}
$$

然后仍对历史位置 $s$ 做 softmax，得到完整权重 $a_{t,i,s}$，再用第三节的 Value 吸收计算输出。注意即使吸收后内容 query 变为 $d_c$ 维，缩放仍按原完整 Q/K 维度 $d_h+d_R$，才能保持等价（部分实际长上下文配置另有 YaRN 缩放）。

| 每个历史 token、每层需缓存 | 形状 | V3 示例 |
|---|---|---|
| $c_s^{KV}$ | $d_c\times1$ | 512 个元素 |
| $k_s^R$ | $d_R\times1$ | 64 个元素 |
| 合计 | $d_c+d_R$ | 576 个元素 |

历史 Query 不需要持久保存；Q 的低秩压缩主要降低训练激活内存，并不直接减少 KV Cache。至此，MLA 就兼顾了可吸收的内容投影与保留位置编码的共享 Key。

## 五、数量级示例

DeepSeek-V3 的标准配置 $d_c=512$、$d_R=64$，保存 BF16 时，每 token 每层理想 payload：

$$(512+64)\times 2=1152\ \mathrm{bytes}$$

对一个假想 60 层模型、131,072 token：

| 假设 | 每层每 token | 60 层总量 |
|---|---:|---:|
| GQA 8 KV heads × 128 维 × 双 K/V × BF16 | 4096 B | 30 GiB |
| MLA 512 latent + 64 RoPE × BF16 | 1152 B | 8.4375 GiB |

这是按指定假设比较的数学示例，而不是两个实际 checkpoint 性能评测。实际标准 V3 有 61 层，若这 61 层均使用此布局、单序列且不计额外开销，131,072 token 的 BF16 主缓存约为 8.578 GiB；还需计入量化元信息、TP、对齐和运行时缓存。

## 六、MLA 与 DSA、CSA2 的关系

- MLA：每个 KV 条目存得更小，依然可以做全历史 attention。
- [DSA](dsa.md)：在 MLA 之上增加轻量 indexer，只精算 Top-K 的历史位置；缓存还需保留全部可选 latent。
- [CSA](csa.md)：压缩的是历史 token 数量；与向量维度压缩属于不同轴。
- [CSA2](csa2.md)：额外跨层共享全局主 KV 和索引；其具体单 KV 表示并不等同于原始 MLA 的低秩重构。

**记忆点：** 联合压缩决定“存什么”，矩阵吸收决定“怎么不展开就能算”，解耦 RoPE 决定“怎么同时保留位置编码和吸收能力”。


[LastKV](lastkv.md) 从另一条轴压缩历史缓存：跨层共享末层 KV，而不是压低每层每 token 的维度。

## 原始资料

- [DeepSeek-V2，§2.1.2–2.1.3 及附录 C：联合压缩与完整 MLA 公式](https://arxiv.org/html/2405.04434v5)
- [DeepSeek-V3 技术报告，§2.1.1 与 §4.2：MLA 与模型维度](https://arxiv.org/html/2412.19437v2)
- [DeepSeek-V3.2 技术报告](https://arxiv.org/abs/2512.02556)
