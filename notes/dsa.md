## 一、问题：MLA 省缓存，但全注意力仍然很贵

MLA 将每个 token 的 KV 压小，然而在 128K 或百万级上下文里，单个 query 仍可能需要访问全部历史。许多远处 token 对当前生成其实不重要。DSA（DeepSeek Sparse Attention）是 DeepSeek-V3.2 引入的内容相关稀疏注意力：先用一个轻量模型估计重要位置，再运行真正的 MLA attention。

![DSA：轻量索引器先选历史，主注意力再精算](../dist/diagrams/dsa.svg)

## 二、Lightning Indexer 怎样筛选历史？

先区分两条分支：索引器有独立的轻量投影，只负责选位置；主注意力仍用 [MLA](mla.md) 的 Q 与 KV。设索引头数为 $H_I$、索引头维度为 $d_I$：

| 符号 | 含义与维度 |
|---|---|
| $t,s$ | 当前 Query 位置、被考察的历史位置，$1\le s\le t$ |
| $j$ | 索引头编号，$1\le j\le H_I$ |
| $q^I_{t,j}$ | 第 t 个 token 的第 j 个索引 Query，$d_I\times1$ |
| $k_s^I$ | 第 s 个历史 token 的共享索引 Key，$d_I\times1$ |
| $w_{t,j}$ | 当前 token 为第 j 个索引头产生的标量权重 |
| $I_{t,s}$ | 两个位置之间的标量索引分数 |
| 上标 $I$ | Index（索引分支），不是乘方 |

索引 Q、K 和头权重均由对应位置的隐藏状态投影得到。单个 query 的全部索引 Q 逻辑形状是 $H_I\times d_I$，完整历史索引 K 是 $L\times d_I$。

给当前位置 $t$ 与历史位置 $s\le t$ 计算索引分数：

$$I_{t,s}=\sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)$$

$q^I$ 是轻量多头索引查询，$k^I$ 是共享索引 key，$w$ 是当前 query 对各索引头的权重。索引器用低维表示和较少头数，工程中可低精度执行。注意这并不是主注意力的精确 softmax 权重，只是训练得到的选择依据。

计算时先为每个索引头做点积，ReLU 将负值截为 0，再乘该头权重，最后对头求和。比如两个索引头对同一个历史 token 的点积为 $3,-2$，头权重为 $0.5,2$，索引分数就是 $0.5\times3+2\times0=1.5$。对一个 query，索引器形成 $H_I\times t$ 个头级分数，再汇总成长度 t 的分数向量。TopK 返回最多 k 个位置编号，不是分数。

$$\mathcal S_t=\operatorname{TopK}_{s\le t}(I_{t,s})$$

例如历史位置 1–8 索引分数为 0.2、2.1、0.3、4.0、0.9、3.5、0.1、1.5，若 K=3，选择位置 4、6、2。它们并不连续，并且不同 query 可选择不同位置。

## 三、主 Attention 后续做什么？

selected 是历史位置的索引，不是 embedding 本身。读取对应的 MLA latent 和位置分量，对这组历史做真正的 attention：

$$o_t=\mathrm{Attention}(q_t,\{KV_s:s\in\mathcal S_t\})$$

上式的 $q_t$ 是主 Query（不是 $q^I$），$KV_s$ 是位置 s 的主缓存；$o_t$ 是主输出。若选中 $m_t=\min(k,t)$ 个位置，按 MLA 吸收计算，一个主 head 的内容 Query 为 $1\times d_c$，选中的 latent 为 $m_t\times d_c$。内容分数形状是 $1\times m_t$，再加独立 RoPE 点积，对这 $m_t$ 个位置做 softmax。若主分数为 [2,1,0]，主权重约 [0.665,0.245,0.090]。这三项由主 Query 与主 KV 重算，并不是索引器的 4.0、3.5、2.1。

训练和推理都要遵守因果约束。V3.2 在适合稀疏 kernel 的 MLA MQA 表示下，让一次 KV 读取可服务多个主 query heads。

### 为什么不直接删除没选中的 KV？

因为当前 query 没选某个位置，并不代表下一个 query 不会需要它：例如用户问“昨天讨论的数字是多少”。因此全局历史 latent 和 index key 通常仍要保留。DSA 的主要收益是**每次主注意力少读、少算，而非永久将缓存缩到 K 个 token**。

## 四、复杂度到底降了多少？

使用 $L$ 表示序列长度、$k$ 表示选取位置数。忽略固定的头数、维度、归一化成本：

| 路径 | Prefill 配对 | Decode 每步 |
|---|---|---|
| Dense 核心注意力 | $O(L^2)$ | $O(L)$ |
| DSA 核心注意力 | $O(Lk)$ | $O(k)$ |
| 朴素全域 indexer 打分 | $O(L^2)$ | $O(L)$ |

当 $L=131072,k=2048$，成熟历史上的单 query 核心访问数减少约 64 倍。但 indexer 仍需要扫描历史，另有 Top-K、gather 与内存布局开销，不等于端到端快 64 倍。实现中切块、低精度 indexer 与稀疏内核性能非常重要。

## 五、如何训练 Indexer？

V3.2 技术报告描述了先在 dense attention 下训练轻量 indexer，使它学习主 attention 的分布；然后使用稀疏选择继续训练模型。可将这理解为先学会“快速找重点”，再让主网络适应从筛选后的信息提取答案。训练时，主注意力各头的概率沿头维求和再归一化得到教师分布 $P(s)$，索引分数在可见位置做 softmax 得到学生分布 $R(s)$，通过 KL 散度 $\sum_s P(s)\log(P(s)/R(s))$ 衡量两者差异，越接近越小。热身时主网络保持 dense 并冻结非索引器参数，稀疏阶段在选中范围内对齐并继续训练。具体损失见原报告 §2.1。

## 六、DSA 和 SWA / CSA / CSA2 有何区别？

SWA 只看固定的最近窗口，不需要模型预测位置；DSA 可从整段历史选信息，因此具有非局部能力。CSA 先减少历史条目数量再稀疏选择，相比 DSA 同时节约持久缓存。CSA2 进一步共享跨层 KV 与 Top-K，还可对后续索引层限制候选池。

**记忆点：** DSA 是“两阶段检索 + 精确主注意力”，在模型内部学习选择，最容易混淆的是主注意力复杂度与索引器复杂度。

[BrowSA](browsa.md) 则针对网页 Agent 使用已有 Key 与语义边界筛选不等长块、重排物理页，不需要新增训练；保留原 KV。

## 原始资料

- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models，§2.1](https://arxiv.org/abs/2512.02556)
- [NVIDIA TensorRT-LLM Sparse Attention](https://nvidia.github.io/TensorRT-LLM/latest/features/sparse-attention.html)
