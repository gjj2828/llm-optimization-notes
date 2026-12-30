## 一、问题：MLA 省缓存，但全注意力仍然很贵

MLA 将每个 token 的 KV 压小，然而在 128K 或百万级上下文里，单个 query 仍可能需要访问全部历史。许多远处 token 对当前生成其实不重要。DSA（DeepSeek Sparse Attention）是 DeepSeek-V3.2 引入的内容相关稀疏注意力：先用一个轻量模型估计重要位置，再运行真正的 MLA attention。

![DSA：轻量索引器先选历史，主注意力再精算](../dist/diagrams/dsa.svg)

## 二、Lightning Indexer 怎样筛选历史？

给当前位置 $t$ 与历史位置 $s\le t$ 计算索引分数：

$$I_{t,s}=\sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)$$

$q^I$ 是轻量多头索引查询，$k^I$ 是共享索引 key，$w$ 是当前 query 对各索引头的权重。索引器用低维表示和较少头数，工程中可低精度执行。注意这并不是主注意力的精确 softmax 权重，只是训练得到的选择依据。

$$\mathcal S_t=\operatorname{TopK}_{s\le t}(I_{t,s})$$

例如历史位置 1–8 索引分数为 0.2、2.1、0.3、4.0、0.9、3.5、0.1、1.5，若 K=3，选择位置 4、6、2。它们并不连续，并且不同 query 可选择不同位置。

## 三、主 Attention 后续做什么？

selected 是历史位置的索引，不是 embedding 本身。读取对应的 MLA latent 和位置分量，对这组历史做真正的 attention：

$$o_t=\mathrm{Attention}(q_t,\{KV_s:s\in\mathcal S_t\})$$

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

V3.2 技术报告描述了先在 dense attention 下训练轻量 indexer，使它学习主 attention 的分布；然后使用稀疏选择继续训练模型。可将这理解为先学会“快速找重点”，再让主网络适应从筛选后的信息提取答案。具体损失与实现见原报告 §2.1。

## 六、DSA 和 SWA / CSA / CSA2 有何区别？

SWA 只看固定的最近窗口，不需要模型预测位置；DSA 可从整段历史选信息，因此具有非局部能力。CSA 先减少历史条目数量再稀疏选择，相比 DSA 同时节约持久缓存。CSA2 进一步共享跨层 KV 与 Top-K，还可对后续索引层限制候选池。

**记忆点：** DSA 是“两阶段检索 + 精确主注意力”，在模型内部学习选择，最容易混淆的是主注意力复杂度与索引器复杂度。

## 原始资料

- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models，§2.1](https://arxiv.org/abs/2512.02556)
- [NVIDIA TensorRT-LLM Sparse Attention](https://nvidia.github.io/TensorRT-LLM/latest/features/sparse-attention.html)
