## 一、Agent Workload 的输入瓶颈

传统 decoder-only LLM 在 prefill 时对全部 prompt token 进行所有层的 attention 和 FFN。Agent 经常携带大量历史、工具返回和代码仓库上下文，输出可能只有一小段，所以重复预填充非常昂贵。前缀缓存命中可以跳过已有部分，但首次计算或未命中新后缀仍要付出成本。

CED（Causal Encoder–Decoder）是 DeepSeek-V4.1-Flash 为这种场景采用的架构。目标不是简单减少层数，而是在保证因果生成的前提下，改变 prompt 建立 decoder cache 的方式。

![CED 的 prefill 与 decode 路径](../dist/diagrams/ced.svg)

## 二、架构为什么可以减少 prefill 工作？

以该报告的 40 层为例，前 20 层 causal encoder，后 20 层 decoder。encoder 使用因果注意力，以适用于逐 token 推理。decoder 的 Full 模式全局主 KV 可以由 encoder 的输出计算，后续层复用同一份全局 KV，而非依赖已经完整走过 decoder 前面每层的历史隐状态。

具体区分三种表示：每个 prompt token 首先产生 encoder 的最后隐藏向量（设维度 D），全局缓存生产层再把这些向量投影/压缩成其需要的主 KV；普通 decoder 后续使用这些预先建立的全局缓存，与自己的当前 Query 做注意力。这里的 encoder 输出不是词向量，也不是把原文本直接交给 decoder。对于不需要建立局部 SWA 状态的大多数历史位置，不必逐层生成完整 decoder 隐状态。

因此对大部分 prompt token，不必执行所有 decoder 层的完整 attention/FFN，只需把 encoder 层的表示提供给 decoder 全局 KV 构建过程。最后附近的 token 仍须执行相应 decoder 路径以构造其局部 SWA KV。

## 三、Prefill 和 Decode 分别怎么走？

**Prefill：**

1. 输入提示通过 causal encoder。
2. 利用 encoder 表示构建 decoder 的共享全局 KV（Full、Reindex、Reuse 配合使用）。
3. 为 decoder 的局部窗口执行必要的近期计算，准备生成首个输出。

**Decode：** 每个新 token 依次经过 encoder 和 decoder，更新必要的 KV，计算 logits，采样并重复。历史 prompt 的全局缓存仍是可读的。

这与普通 encoder-decoder（如翻译模型把输入双向编码、decoder 做 cross-attention）不同，CED 中 encoder 仍因果、输出继续自回归。

## 四、用数字估算收益

报告中 V4.1-Flash 约 552B backbone 总参数，prefill 激活约 8B，decode 激活约 16B。示意假设输入 100,000 token、输出 1,000 token，忽略局部 decoder replay、输出 head 和 attention 差异，按每 token 激活参数量近似线性估算 FFN/线性层算量：

| 方案 | 以 B 参数·token 衡量的示意成本 |
|---|---:|
| prefill/decode 都激活 16B | 1,616,000 |
| CED prefill 8B、decode 16B | 816,000 |

表中 B 是 billion（十亿参数），不是 batch size。具体计算：普通路径为 $(100000+1000)\times16=1616000$；CED 为 $100000\times8+1000\times16=816000$，即剩余约 50.5% 的示意线性层算量。这个例子说明输入占比为什么重要：假如输入和输出各 1000 token，相同比较会变为 32000 对 24000，只剩 75%。

实际端到端比例不应直接取 2 倍，因为 attention、索引、通信、窗口 replay、MoE 路由和批次形状都有影响。

## 五、CED 与 CSA2、Prefix Cache、P/D 分离

- CSA2 改变全局 KV 的生成与共享、历史条目数和索引成本，使 CED decoder 的共享 KV 设计成为可能。
- Prefix Cache 是服务端复用已经算过的 token 前缀，不改变模型架构。CED 优化的是仍需要计算的 prompt。
- P/D Disaggregation 是把硬件资源分给两个阶段。CED 是模型结构上的优化，可以与服务级 P/D 分离组合。

## 六、SWA Bounded Replay 为什么重要？

该模型的局部窗口会限制依赖范围。推理系统可保存全局持久 KV 等必要状态，在恢复时按有界窗口重新计算局部状态，避免在 SSD/host 内存保存全部逐层局部 KV。报告给出的约 1/8 持久缓存相对 V4-Flash 收益是该架构与部署优化组合，不能视作任意 SWA 模型的通用结论。

**一句话：** 长 prompt 不必每个 token 都经过所有 decoder 层，尤其适合输入远长于输出的 Agent workload。

## 原始资料

- [DeepSeek-V4.1-Flash 官方报告 §2.2 Causal Encoder-Decoder](https://arxiv.org/html/2609.19969v1#S2.SS2)
- [同报告 §3.2 推理系统](https://arxiv.org/abs/2609.19969)
