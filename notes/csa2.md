CSA2 全称是 **Compressed Sparse Attention 2（第二代压缩稀疏注意力）**，是 DeepSeek-V4.1-Flash 使用的一种注意力机制。

它的核心目标是解决 Transformer 在超长上下文场景下的两个问题：

1. **KV Cache 太大**：上下文越长，需要存储的历史 Key、Value 越多，GPU HBM 容量很容易成为瓶颈。
2. **Attention 计算量太大**：生成每个新 Token 时，传统 Attention 都需要读取大量历史 KV，导致显存带宽消耗巨大。

CSA2 的思路不是简单地丢弃历史 Token，而是结合三种优化：

- **序列维度压缩**：把多个历史 Token 合并成一个 KV 条目。
- **层间 KV 共享**：多个 Transformer 层共享同一份压缩 KV Cache。
- **层间索引复用**：多个层复用其他层计算出的 Top-K 索引，减少重复索引计算。

此外，它还引入了分层稀疏索引器，进一步降低超长上下文下的索引开销。

下面从原理、计算流程、层间共享、复杂度和实际部署几个方面展开。


---


## 一、先理解 CSA2 要解决什么问题



### 1. 传统 Attention 的问题

标准 Transformer 的 Self-Attention 可以表示为：

$$
Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

这里先沿用 MHA 的行向量约定，$Q,K,V$ 分别为查询、键、值。对于单个 head，L 个 query/token 的 Q 和 K 为 $L\times d$，V 为 $L\times d_v$；$d$ 是 Q/K 的每头维度，$d_v$ 是 V 维度。$QK^T$ 形状为 $L\times L$，softmax 沿每行的可见位置进行，输出形状为 $L\times d_v$。详细推导可参见 [MHA](mha.md)。

假设上下文长度为 $N$。

对于一个新生成的 Token，它需要与之前的所有 Token 进行 Attention：

$$
O_t=Attention(Q_t,K_{1:t},V_{1:t})
$$

$t$ 是当前 Query 的 token 位置，$K_{1:t},V_{1:t}$ 表示位置 1 到 t 的历史 K/V（包含当前已输入 token），$Q_t$ 为当前查询，$O_t$ 为当前位置的注意力输出。Decode 每个 head 的 Query 形状为 $1\times d$、历史 K 为 $t\times d$，所以分数矩阵是 $1\times t$，不是 $t\times t$。

也就是说，每生成一个 Token，都需要读取整个历史 KV Cache。

例如：

| 上下文长度 | 每个新 Token 需要访问的历史 KV |
|---|---:|
| 8K | 8K |
| 32K | 32K |
| 128K | 128K |
| 512K | 512K |
| 1M | 1M |

这会产生两个直接问题：

**计算量随上下文长度增长。**

每生成一个 Token，Attention 计算量大致与 $N$ 成正比。

**KV Cache 占用也随上下文长度增长。**

传统 MHA/GQA 架构中，KV Cache 通常需要为每层保存历史 K、V。

即使采用 MLA 等技术压缩每个 Token 的 KV 表示，只要仍然保存每个 Token 的 KV，缓存总量依然与上下文长度成正比。

CSA2 就是针对这些问题设计的。

### 2. CSA2 的基本思路

CSA2 将历史 KV 分成两部分：

- 最近的一小段历史：保留原始 KV，使用滑动窗口注意力（SWA）。
- 更早的历史：压缩成较少的 KV 条目，然后通过索引器选择其中最重要的一部分。

可以用下面的结构理解：

![CSA2 全局与局部注意力的双路径](../dist/diagrams/csa2-flow.svg)

因此，一个 CSA2 层并不是只关注最近的 Token，也不是直接对所有历史 Token 做完整 Attention。

它同时使用：

1. 最近的局部信息。
2. 从整个历史中选出的重要信息。

这也是 CSA2 能够在显著缩小 KV Cache 的同时保留长距离信息的关键。

DeepSeek 技术报告明确描述了这一设计：每个 Query 都会结合选出的主 KV 条目和当前层的 SWA KV 计算 Attention。


---


## 二、CSA2 的核心工作流程

可以把 CSA2 分成三个主要环节。

### 1. 历史 KV 压缩

首先，需要把原始历史 Token 对应的 KV 压缩。

假设原始序列是：

原始序列为 T1、T2、…、T8。

假设压缩比例为 2，那么可以理解为每两个 Token 合并成一个 KV 条目：

![每两条历史 KV 压缩成一个主 KV](../dist/diagrams/compress2.svg)

原来 8 个 Token 对应 8 份 KV，现在只需要 4 个压缩条目。

如果原始上下文长度为 $N$，压缩比例为 $m$，那么压缩后大约有：

$$
N_{compressed}=\frac{N}{m}
$$

例如：

| 原始上下文 | 压缩比例 | 压缩后条目数 |
|---|---:|---:|
| 128K | 2 | 64K |
| 128K | 4 | 32K |
| 128K | 8 | 16K |

注意，这里说的是 KV 条目的数量，不代表一个压缩条目可以无损地还原成原来的多个 Token。

它是通过模型学习得到的一种信息压缩表示。CSA2 实现可以使用可学习的 gate 聚合投影值，图中以相邻位置分组作直观示意。

另外，CSA2 的压缩比例并不一定是 2。DeepSeek-V4.1 的实际架构中同时存在压缩和不压缩的配置。

### 2. Indexer：选择重要的历史 KV

压缩之后，还有一个问题：

即使把 1M Token 压缩成 500K 个 KV 条目，数量仍然非常庞大。

显然，也不能每次 Attention 都读取全部 500K 条目。

因此 CSA2 引入了一个轻量级索引器（Indexer）。

它的作用是：

**根据当前 Query，从历史压缩 KV 中找出最值得关注的 Top-K 条目。**

其基本过程可以抽象为：

首先产生索引器的 Query $Q_{idx}$（idx 是 index 的缩写）：由当前 token 的隐状态投影得到。它和主 Attention 的 Query 使用不同的投影。

再由压缩后的主 KV 投影得到索引器的 Key $K_{idx}$。假设当前有 M 个可见主条目，每个索引 Key 为 $d_I$ 维，则索引 Key 矩阵形状为 $M\times d_I$；若有 $H_I$ 个索引 Query heads，则当前索引 Q 为 $H_I\times d_I$。这里的符号为便于推导的通用写法，不是具体模型参数。

然后计算相关性分数：

$$
S_j=Score(Q_{idx},K_{idx,j})
$$

最后选出分数最高的 K 个条目：

$$
I=TopK(S,K)
$$

$j$ 是压缩条目编号，$K_{idx,j}$ 是其索引 key，$S_j$ 为该条目的标量相关性分数（内部可组合多个索引头结果）。$S$ 是全体分数构成的长度 M 的向量；$I$ 为所选条目编号集合；这里的 $K$ 是 Top-K 预算，并非 Key 矩阵。举例，索引分数 [0.1,3.2,0.7,2.4]，Top-2 返回位置 {2,4}，而不是返回数值 {3.2,2.4}。主 Attention 将读取这两个主条目的真实表示并重新计算自己的 softmax。

例如，假设：

- 原始上下文：1M Token
- 压缩比例：2
- 压缩后：500K 个 KV 条目
- Top-K：512

那么，每个 Query 就只选择 512 个重要的历史 KV 条目。

需要注意：这里的 Top-K 是从压缩 KV 条目中选择，而不是直接从原始 Token 中选择。

如果每个压缩条目代表两个原始 Token，那么 512 个压缩条目对应的原始信息覆盖量最多约为 1024 个 Token。

不过，这并不意味着它们一定是连续的 1024 个 Token。

它们可以分布在整个历史上下文的不同位置。

### 3. Sparse Attention：执行稀疏注意力

得到 Top-K 之后，就可以真正执行 Attention 了。

CSA2 不会只使用被选出的历史 KV，还会保留最近的滑动窗口 KV。

假设：

- Top-K = 512
- SWA Window = 128

那么当前 Query 最终需要关注：

![Top-K 历史与近期 SWA 一起参与主注意力](../dist/diagrams/csa2-flow.svg)

可以抽象表示为：

$$
O_t=Attention(
Q_t,
[KV_{TopK};KV_{SWA}]
)
$$

这里的分号表示沿历史条目轴拼接：挑选的全局压缩条目与本层局部原始 KV 都作为注意力候选。若当前有 k 个选中全局条目、w 个局部条目，每头的点积得分与注意力权重均为 $1\times(k+w)$，在相应可见范围内归一化。两类条目即使覆盖相同原始 token 也可能是不同表示，不能把这个拼接理解为对原始 token ID 做去重集合并集。

这里有两个重要特点：

**第一，远距离信息通过压缩 KV 和 Top-K 获得。**

不必读取全部历史 KV。

**第二，最近的信息仍然保留未做序列压缩的局部 KV（数值精度可仍为 FP8）。**

避免因序列维度压缩而丢失近期信息细节。

这就是 CSA2 的基本计算机制。


---


## 三、CSA2 相比 CSA，究竟改进了什么？

这是理解 CSA2 最重要的部分。

CSA2 不是简单地把 CSA 的压缩比例调整一下，而是对压缩器、索引器和跨层缓存管理都做了改进。

主要有四个方面。

### 1. 改进 KV 压缩方式

先看第一代 CSA。

CSA 的压缩比例为 $m$ 时，会使用 $2m$ 个原始 KV 条目产生一个主 KV 条目。

但相邻压缩条目的输入存在重叠。

例如，假设 $m=2$，可以抽象成：

![CSA 相邻压缩条目输入重叠](../dist/diagrams/overlap.svg)

可以看到，C1 和 C2 都使用了 T3、T4。

这种设计有助于保留局部信息，但也带来了额外的计算与实现复杂度。

CSA 还使用绝对位置嵌入（APE），编码参与压缩的原始 KV 条目在压缩过程中的位置。

CSA2 对此进行了简化：

- 去掉相邻压缩条目之间的输入重叠。
- 去掉压缩时使用的绝对位置嵌入。

这样，压缩过程更加简单，也有利于训练与推理实现。

### 2. Indexer K 不再单独压缩

这是另一个重要变化。

在 CSA 中，主 KV 和索引器 K 存在相对独立的生成路径。

CSA2 改成：

**直接通过主 KV 投影得到索引器 K。**

可以理解为：

![主 KV 投影出索引器 K](../dist/diagrams/csa2-projection.svg)

这样不需要再为索引器 K 设计一条独立的压缩路径。

它的直接收益是：

- 减少额外的压缩计算。
- 简化 KV 缓存结构。
- 方便不同层共享主 KV 和索引器 K。

以上两项改进均来自 DeepSeek-V4.1 技术报告的 CSA2 章节。


---


## 四、最重要的改进：跨层 KV Cache 共享

我认为这是 CSA2 最值得关注的设计。

传统 Transformer 中，各层通常需要维护自己的 KV Cache。

例如，一个 40 层模型：

![独立全局 KV 与跨层共享示意](../dist/diagrams/csa2-sharing.svg)

即使各层 KV 的结构相似，它们也不能直接当成同一份数据使用。

CSA2 则重新设计了缓存的管理方式。

它允许多个层共享同一份主 KV Cache。

而且，除了共享 KV，还可以共享索引器 K 和 Top-K 索引。

为此，CSA2 将每一层划分成三种模式。

### 1. Full 模式

Full 是完整计算模式。

当前层需要：

1. 自己生成主 KV。
2. 从主 KV 投影得到索引器 K。
3. 生成自己的索引器 Q。
4. 运行 Indexer。
5. 产生新的 Top-K 索引。
6. 执行 Attention。

可以理解为：

![Full 模式完整计算路径](../dist/diagrams/csa2-full.svg)

它负责建立一份新的共享 KV Cache，同时产生一份新的稀疏选择结果。

### 2. Reindex 模式

Reindex 是重新索引模式。

当前层不再生成新的全局主 KV，而是：

- 复用前面 Full 层的主 KV。
- 复用对应的 Indexer K。
- 使用自己计算的 Indexer Q。
- 重新运行 Indexer。
- 产生自己的 Top-K。

结构如下：

![Reindex 模式共享 KV 和重新索引](../dist/diagrams/csa2-reindex.svg)

这里有一个非常重要的设计思想：

**共享 KV，不代表必须共享 Top-K。**

不同 Transformer 层可能需要关注不同的历史信息。

如果所有层都强制使用同一组 Top-K，就可能影响模型的表达能力。

Reindex 允许当前层使用共享的 KV，但重新选择自己需要的历史条目。

### 3. Reuse 模式

Reuse 是直接复用模式。

它比 Reindex 更进一步。

当前层直接复用：

- 最近 Full 层提供的主 KV。
- 最近 Full 或 Reindex 层产生的 Top-K。

它不再执行 Indexer，也不需要重新计算索引器 Q。

结构：

![Reuse 模式直接复用历史选择](../dist/diagrams/csa2-reuse.svg)

不过注意：

Reuse 层仍然需要计算自己的主 Query 和 SWA KV。

它只是跳过了主 KV 生成和索引选择相关的工作，并不是整个 Attention 都不计算。

### 4. 三种模式对比

![Full / Reindex / Reuse 关系图](../dist/diagrams/csa2-modes.svg)

| 特征 | Full | Reindex | Reuse |
|---|---|---|---|
| 生成主 KV | 是 | 否 | 否 |
| 生成 Indexer K | 是 | 否 | 否 |
| 生成 Indexer Q | 是 | 是 | 否 |
| 执行 Indexer | 是 | 是 | 否 |
| 产生新的 Top-K | 是 | 是 | 否 |
| 使用自己的主 Query | 是 | 是 | 是 |
| 计算自己的 SWA KV | 是 | 是 | 是 |
| 执行 Attention | 是 | 是 | 是 |

以一个简化的 4 层示例（Full → Reindex → Reuse → Full）理解：第 1 层写入主 KV A 和索引 Key A，并从中选出集合 S1；第 2 层仍读 KV A，但用自己的索引 Query 选出 S2；第 3 层直接读 KV A 和 S2；第 4 层写入新的主 KV B 和索引 Key B。这里 A/B 是不同缓存的名字，S1/S2 是对应同一当前 token 的两次选择。所有层自己的主 Q 和局部 KV 都照常生成，所以跨层复用不会让它们的输出相同。

三种模式的主要区别，就是如何获取主 KV、Indexer K 和 Top-K。

通过这种设计，CSA2 将三个维度的成本分别进行了优化：

- Full / Reindex / Reuse 决定 KV Cache 的共享方式。
- Reindex / Reuse 决定索引计算的共享方式。
- 序列压缩决定每个 KV Cache 需要保存多少条目。

这三种机制又可以相互组合，而不是必须绑定在一起。


---


## 五、分层稀疏索引器（Hierarchical Sparse Indexer）

前面的跨层索引复用已经减少了很多 Indexer 计算。

但还存在一个问题：

即使只在少数 Full 和 Reindex 层计算索引，Indexer 仍然需要对大量历史 KV 条目进行打分。

对于 百万 token 上下文，这仍然可能非常昂贵。

因此 CSA2 进一步提出了分层稀疏索引器。原报告具体限定：仅用于 CED decoder 的 decode 路径，首个 Full 层仍执行全域索引。

### 1. 核心思想

在 CED 的 decoder 解码阶段，第一个 Full 层负责扫描全部可见的历史主 KV，并建立候选池。后续的层使用该候选池；这并非整个 prefill 的全局通用优化。

后续 Reindex 层不再搜索全部历史，而是只在这个候选池中进行搜索。

![分层索引与共享候选池](../dist/diagrams/csa2-hier.svg)

这样，后续索引器就不需要每次都搜索整个上下文。

### 2. 候选池是怎么生成的？

DeepSeek 技术报告提供了一个具体例子。

假设：

- 每个块包含 8 个 KV 条目。
- 每个块的得分取其中所有条目的最大得分。
- 选择得分最高的 2048 个块。

那么候选池大小就是：

$$
2048\times8=16384
$$

也就是说：

第一个 Full 层扫描完整可见历史，选择最多 16,384 个候选 KV 位置；历史较短时实际候选会更少。

后续 Reindex 层只需要在这 16384 个位置中重新计算得分。

最终，每层仍然可以根据自己的 Query 选择 Top-512。

这里需要注意：

**候选池不是最终的 Top-K。**

它只是一个中间筛选结果。

候选池有 16384 个位置，而最终 Attention 只使用其中 512 个。

这非常重要，因为如果直接将第一个 Full 层产生的 Top-512 强制共享给所有后续层，就可能损失不同层独立选择历史信息的能力。

CSA2 使用较大的候选池保留了这种灵活性。

### 3. 为什么它能降低计算复杂度？

为避免前文 N 表示原始长度、这里又表示压缩后长度的混淆，本节令 $M$ 为可见全局压缩 KV 条目数（例如原始长度 N、压缩率 m 时 M 约为 N/m）。

普通 Indexer：

$$
O(M)
$$

每个 Query 都需要扫描整个历史。

采用分层索引后：

第一个 Full 层仍然需要：

$$
O(M)
$$

但是后续 Reindex 层只需要：

$$
O(C)
$$

其中 $C$ 是候选池大小。

例如：

$$
C=16384
$$

例如全局压缩条目为 500,000 个，首次 Full 扫描全部，构造 16,384 条候选池。后续一个 Reindex 的评分位置数约降至 $16384/500000=3.28\%$；它依然要从候选池中找出自己的 Top-512，而不是直接复用第一个 Full 的 512 个选择。Reuse 则不再评分。该比例只衡量一个后续索引层，不是全模型加速比。

只要候选池大小固定，后续 Reindex 层的索引计算量就不再随着上下文长度持续增长。

需要注意，第一个 Full 层仍然需要扫描全部历史，并没有消除所有与上下文长度相关的索引开销。

此外，DeepSeek 还在后训练阶段引入了与推理一致的候选池限制，使模型能够适应这种分层索引方式。


---


## 六、CSA2 在 DeepSeek-V4.1-Flash 中的具体配置

上面介绍的是 CSA2 的通用设计。

再来看实际模型中的一些参数。

根据 NVIDIA TensorRT-LLM 的 CSA2 实现文档以及 DeepSeek 技术报告，可以整理出以下信息：

| 参数 | DeepSeek-V4.1-Flash 配置 |
|---|---|
| 局部注意力 | SWA |
| SWA Window | 128 Token |
| Attention Top-K | 512 |
| 压缩比例 | 0、1、2 |
| 主 KV | 4-bit 存储 |
| SWA KV | FP8 |
| Query 维度 | 512 |
| Value 维度 | 512 |
| 非 RoPE 维度 | 448 |
| RoPE 维度 | 64 |
| KV 表示 | 单 KV Head 的共享表示 |

其中，压缩比例有三个值得注意的取值：

| 压缩比例 | 含义 |
|---|---|
| 0 | 只有 SWA，不维护全局主 KV |
| 1 | 不压缩，直接保存全局 KV |
| 2 | 每两个原始 Token 压缩成一个主 KV 条目 |

这些配置是具体模型的配置，不意味着所有采用 CSA2 的模型都必须使用相同参数。

### 1. 实际模型中的跨层共享程度

根据华盛顿大学 ServingStudio 对 DeepSeek-V4.1-Flash 的架构拆解：

发布配置中只有少数层负责写入压缩 KV Cache，其他层读取最近的 KV Cache 生产层的数据。

其中：

- 只有 4 个层负责写入压缩 KV Cache。
- 共有 8 个层运行 Indexer。
- 其他层复用最近的 KV 来源和索引结果。
- 后半部分的 Reindex 层可以重新选择历史信息。

这说明 CSA2 并不是简单地让每一层都拥有一个独立的 KV Cache，而是将 KV Cache 的生产和消费分开。

当然，上述数字属于特定模型配置，并不是 CSA2 算法固定要求。

### 2. 为什么还要使用 FP4？

CSA2 已经通过压缩和跨层共享减少了 KV Cache 数量。

DeepSeek-V4.1-Flash 又进一步采用 4-bit KV Cache。

也就是：

原本一个 KV 数值可能占用：

- FP16：2 Bytes
- FP8：1 Byte
- FP4：约 0.5 Byte

FP4 相对于 FP8，可以进一步减少约一半的数据存储量。

不过，FP4 并不是 CSA2 本身的必要条件，而是 DeepSeek-V4.1-Flash 在 CSA2 基础上的另一项优化。

具体实现中：

- 主 KV 使用 FP4 格式（实际存储还包括 scale 等信息）。
- SWA KV 使用 FP8。
- 主 KV 在执行 Attention 前会进行反量化。

DeepSeek 技术报告还介绍了其量化感知训练（QAT）方法，用于降低 FP4 KV Cache 带来的精度损失。


---


## 七、CSA2 到底能够节省多少显存和计算？

这是最值得关注的实际效果。

### 1. KV Cache 显存

假设传统架构需要为 40 个层分别维护完整的历史 KV。

那么缓存规模大致是：

$$
Memory_{traditional}\propto40N
$$

现在假设 CSA2 只有 4 个层真正写入全局 KV Cache，其余层复用。

在假设每层缓存条目和精度一样、只看等大小的全局缓存时，存储规模就从：

$$
40N
$$

变成接近：

$$
4N
$$

仅从共享角度来看，理论上可以减少大量重复缓存。

当然，实际显存还需要考虑压缩比例、数据精度、Indexer Cache、SWA Cache 和其他运行时状态。

因此，这个例子只是帮助理解跨层共享的收益，不能直接当作实际显存缩小比例。

### 2. Attention 计算量

传统 Attention：

每个新 Token 需要读取全部 $N$ 个历史 KV。

CSA2：

每个新 Token 的主 Attention 只需要读取：

$$
K+W
$$

其中：

- $K$：Top-K 数量。
- $W$：SWA 窗口大小。

对于 DeepSeek-V4.1-Flash：

$$
K=512,\quad W=128
$$

因此：

$$
512+128=640
$$

也就是说，在历史足够长且所在层启用全局稀疏注意力时，主 Attention 最多约 640 个条目（512 个压缩历史条目 + 128 个窗口条目）。窗口与压缩历史覆盖可能重叠，不能把条目数直接等同于原始 token 数。

对比：

| 上下文长度 | 传统 Attention | CSA2 主 Attention |
|---|---:|---:|
| 8K | 8192 | 640 |
| 32K | 32768 | 640 |
| 128K | 131072 | 640 |
| 512K | 524288 | 640 |
| 1M | 1048576 | 640 |

这里需要特别强调：

**640 只是最终主 Attention 读取的 KV 条目数，不包含 Indexer 的搜索计算。**

尤其在 Prefill 阶段，Indexer 仍然需要为大量 Query 进行历史相关性评分。分层稀疏索引器降低了后续索引层的开销，但第一个 Full 层仍需要全范围搜索。

所以不能简单地认为 CSA2 在 Prefill 阶段的全部计算量都是常数。

对于 Decode，情况则更加有利：

主 Attention 每生成一个 Token，读取的 KV 数量基本不再随历史上下文长度增长。

但索引阶段仍可能存在与上下文长度相关的工作。

### 3. DeepSeek-V4.1-Flash 的实际 KV Cache 数据

DeepSeek 官方技术报告给出了一个非常重要的数据：

**DeepSeek-V4.1-Flash 的全局 KV Cache 占用为每个原始 Token 890 Bytes。**

这是结合以下技术实现的：

- CSA2 压缩。
- 跨层 KV Cache 共享。
- Indexer K 的跨层共享。
- FP4 主 KV 数值存储。

Top-K 复用主要减少索引计算；不要把其直接等同于持久缓存的压缩比。

相比 DeepSeek-V4-Flash，全局 KV Cache 占用降低到了约 1/4。

此外，通过 SWA Bounded Replay，持久化 KV Cache 占用进一步降低到了 DeepSeek-V4-Flash 的约 1/8。

注意，这里的 890 Bytes 是整个模型架构和缓存精度优化共同带来的结果，而不是 CSA2 单独贡献的结果。


---


## 八、CSA2 与其他注意力机制的区别

为了更好地理解 CSA2，可以把它和几种常见机制进行比较。

| 注意力机制 | 历史 KV 压缩 | 稀疏选择 | 跨层 KV 共享 | 跨层索引复用 |
|---|---|---|---|---|
| Full Attention | 否 | 否 | 通常否 | 否 |
| SWA | 否 | 只保留局部窗口 | 通常否 | 不需要 |
| DSA | 否 | 是 | 非 CSA2 式共享 | 可有其他优化 |
| CSA | 是 | 是 | 非 CSA2 式共享 | 非 CSA2 式复用 |
| HCA | 是，大幅压缩 | 否，读取全部压缩条目 | 依具体架构 | 不需要索引器 |
| CSA2 | 是 | 是 | 是 | 是 |

这里尤其值得区分 DSA、CSA、HCA 和 CSA2。

### 1. DSA

DeepSeek Sparse Attention。

它通过 Indexer 选择重要历史 Token，减少 Attention 计算量。

但是，它并没有像 CSA2 一样对历史 KV 进行序列维度压缩。

因此，DSA 的稀疏计算不等于同等程度的 KV Cache 存储压缩。

### 2. CSA

Compressed Sparse Attention。

它结合：

- KV 压缩。
- Indexer。
- Top-K 稀疏选择。
- SWA。

但是没有 CSA2 这种完整的跨层 KV、索引器 K 和 Top-K 共享机制。

### 3. HCA

Heavily Compressed Attention。

它采用非常高的压缩比例。

例如 DeepSeek-V4 Pro 使用 128 倍压缩。

由于压缩后的条目数量已经比较少，因此可以直接对全部压缩条目执行 Attention，不需要额外的 Indexer 和 Top-K 选择。

### 4. CSA2

可以理解为：

**在 CSA 的基础上，进一步优化 KV 压缩方式，并通过跨层共享大幅减少缓存和索引开销。**

DeepSeek-V4.1-Flash 使用 CSA2，而 DeepSeek-V4 Pro 则采用 CSA 和 HCA 混合架构。


---


## 九、CSA2 有什么局限性？

CSA2 虽然可以大幅降低长上下文的资源消耗，但并不是没有代价。

### 1. KV 压缩会损失部分信息

多个 Token 被压缩成一个 KV 条目后，不可能保证原始信息完整保留。

因此需要模型通过训练学习如何保留重要信息。

### 2. Top-K 可能遗漏重要历史

Indexer 只是预测哪些历史条目值得关注。

如果某些实际上很重要的 KV 没有被选中，那么当前层就无法直接通过主 Attention 读取它们。

### 3. 层间复用可能影响不同层的独立选择

不同层的注意力需求可能不同。

如果过多使用 Reuse，可能限制不同层对历史信息的差异化选择。

CSA2 通过 Reindex 模式缓解了这一问题。

### 4. 不是可以直接套用到任意模型的优化开关

这是实际部署时非常重要的一点。

CSA2 需要模型在训练阶段就采用相应的压缩器、索引器和跨层共享设计。

它不是给任意一个 GQA、MLA 模型增加：

```yaml
attention: csa2
```

就能自动获得同样的效果。

NVIDIA 的 TensorRT-LLM 文档也明确指出，CSA2 是 DeepSeek-V4.1 的模型原生注意力架构，而不是面向任意 MLA 模型的通用开关。


---


## 十、总结：CSA2 最核心的创新是什么？

我认为可以从三个层次理解 CSA2。

**第一层：压缩历史 KV。**

不再为每个历史 Token 保存完整的独立 KV 条目，而是通过压缩器降低全局 KV 数量。

**第二层：跨层共享缓存和索引。**

不再让每个 Transformer 层重复生成全局 KV。

通过 Full、Reindex、Reuse 三种模式，让不同层共享主 KV、Indexer K 和 Top-K 结果。

**第三层：分层稀疏索引。**

不再让每个需要重新索引的层都搜索整个历史上下文。

第一个 Full 层建立候选池，后续 Reindex 层只在候选池内搜索。

可以将 CSA2 的整体设计归纳为：

| 优化维度 | 解决的问题 | 主要方法 |
|---|---|---|
| 序列维度 | KV 条目太多 | KV 压缩 |
| 层维度 | 多层重复存储 KV | 跨层 KV 共享 |
| 索引维度 | 多层重复计算 Top-K | Reindex / Reuse |
| 搜索维度 | 超长历史搜索开销大 | 分层稀疏索引器 |
| 存储精度 | 单条 KV 占用太大 | FP4 KV Cache |

**最关键的一点：CSA2 并不只是 Sparse Attention，而是把 KV 压缩、跨层缓存共享和稀疏索引复用结合起来的一套完整架构。**

这也是为什么 DeepSeek-V4.1-Flash 能够在支持百万 token 上下文的同时，将全局 KV Cache 压缩到每 token 890 Bytes。若按 1,000,000 token 计算，约为 0.89 GB / 0.829 GiB（全模型全局 KV，不代表整台 GPU 的总显存）。


---



[LastKV](lastkv.md) 则在较早的完整块上仅保留末层 KV，使用全历史注意力而非 CSA2 的压缩稀疏 Top-K。

## 参考资料

- [DeepSeek-V4.1-Flash 官方报告，第 2.3 节](https://arxiv.org/html/2609.19969v1#S2.SS3)
- [TensorRT-LLM：CSA2 sparse attention 实现](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/attention/backends/sparse/csa2/README.md)
- [TensorRT-LLM 官方 sparse attention 文档](https://nvidia.github.io/TensorRT-LLM/latest/features/sparse-attention.html)
- [ServingStudio：现代注意力变体的系统分析](https://servingstudio.cs.washington.edu/blog/attention-variants/)

