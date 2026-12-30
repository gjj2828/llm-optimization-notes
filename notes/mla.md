## 一、为什么有了 GQA 还需要 MLA？

解码时历史 K/V 缓存随 token 数线性增长。GQA 按组共享显式 K/V head，MQA 甚至只有一组。DeepSeek-V2 的 MLA（Multi-Head Latent Attention，多头潜在注意力）采用另一个思路：把多头 K/V 投影共同压缩成低维向量，再通过学习得到的映射支持不同头的表示。

它主要解决的是 **每个历史 token 保存多少数据**，不直接限制 query 能看到多少历史位置。

![MLA 的潜向量与解耦位置分量](../dist/diagrams/mla.svg)

## 二、低秩联合压缩与重构

令当前层 token 隐状态为 $h_t\in\mathbb R^D$，用下投影得到潜向量：

$$c_t^{KV}=W^{DKV}h_t,\qquad c_t^{KV}\in\mathbb R^{d_c}$$

对第 $i$ 个 attention head，通过低秩上投影得到内容 key 和 value：

$$k_{t,i}^C=W_i^{UK}c_t^{KV},\qquad v_{t,i}^C=W_i^{UV}c_t^{KV}$$

缓存里不用存已经展开的每个 $k_i$、$v_i$，只存 $c^{KV}$。这些上投影不是传统压缩算法的解压器，它们是端到端学习到的低秩表示。因此不是对任意已有 K/V 做无损压缩。

## 三、矩阵吸收为何可以更快？

如果每步解码先把历史所有 latent 展开成完整的逐头 K/V，会重新带来昂贵的计算和访存。关键是利用线性代数结合律：

$$q_i^T k_{s,i}^C=q_i^TW_i^{UK}c_s^{KV}=(W_i^{UKT}q_i)^T c_s^{KV}$$

先将查询投影到潜空间，再直接与历史 latent 点积。对 value 也可以把上投影移到聚合之后：

$$\sum_s a_{i,s} W_i^{UV}c_s^{KV}=W_i^{UV}\left(\sum_s a_{i,s}c_s^{KV}\right)$$

这样主 attention 可以直接读压缩缓存。工程上不同 prefill/decode kernel 可能采用展开或吸收模式：较小可缓存向量不代表所有路径一定有更少 FLOPs。

## 四、RoPE 为什么要解耦？

普通 RoPE（Rotary Position Embedding，旋转位置编码）按 token 的位置旋转 Q/K。如果对每个 head 的完整 key 使用位置相关旋转，矩阵吸收不再能简单把位置相关变换移出历史 token 的计算。

MLA 将 key 拆成内容分量与专门的位置分量：

$$k_{t,i}=[k_{t,i}^C;k_t^R],\qquad q_{t,i}=[q_{t,i}^C;q_{t,i}^R]$$

$k_t^R$ 是所有头共享的独立位置 key，缓存 $c_t^{KV}$ 和 $k_t^R$。打分包含内容点积和位置点积。这样既保留 RoPE 的相对位置信息，又允许内容部分矩阵吸收。V2 也使用 Q 的低秩压缩来降低训练激活开销；Q 不需为历史 token 持久保存在 KV cache 中。

## 五、数量级示例

DeepSeek-V3 的常见配置 $d_c=512$、$d_R=64$，保存 BF16 时，每 token 每层理想 payload：

$$(512+64)\times 2=1152\ \mathrm{bytes}$$

对一个假想 60 层模型、131,072 token：

| 假设 | 每层每 token | 60 层总量 |
|---|---:|---:|
| GQA 8 KV heads × 128 维 × 双 K/V × BF16 | 4096 B | 30 GiB |
| MLA 512 latent + 64 RoPE × BF16 | 1152 B | 8.4375 GiB |

这是按指定假设比较的数学示例，而不是两个实际 checkpoint 性能评测。还需计入量化元信息、TP、对齐和运行时缓存。

## 六、MLA 与 DSA、CSA2 的关系

- MLA：每个 KV 条目存得更小，依然可以做全历史 attention。
- [DSA](dsa.md)：在 MLA 之上增加轻量 indexer，只精算 Top-K 的历史位置；缓存还需保留全部可选 latent。
- [CSA](csa.md)：压缩的是历史 token 数量；与向量维度压缩属于不同轴。
- [CSA2](csa2.md)：额外跨层共享全局主 KV 和索引；其具体单 KV 表示并不等同于原始 MLA 的低秩重构。

**记忆点：** MLA 的核心组合是低秩联合 KV + 矩阵吸收 + 解耦 RoPE。

## 原始资料

- [DeepSeek-V2，§2.1.1 Multi-Head Latent Attention](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V3.2 技术报告](https://arxiv.org/abs/2512.02556)
