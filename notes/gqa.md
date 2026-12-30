## 一、为什么 MHA 会浪费 KV Cache？

标准 MHA 的每个 Q head 拥有自己的 K、V head。假设 Q heads=32，每层每个 token 存储 32 组 K/V，因此长上下文的缓存很大。研究者发现，不必让每个 Q head 都拥有独立 K/V，也能保持较好的建模能力。

GQA（Grouped-Query Attention，分组查询注意力）在 MHA 与 MQA（Multi-Query Attention，多查询注意力）之间做折中。

![MHA、GQA、MQA 的头共享对比](../dist/diagrams/gqa.svg)

## 二、三种 Attention 如何映射头？

| 架构（32 Q heads 示例） | Q heads | KV heads | 每 KV head 服务 |
|---|---:|---:|---:|
| MHA | 32 | 32 | 1 个 Q head |
| GQA | 32 | 8 | 4 个 Q head |
| MQA | 32 | 1 | 32 个 Q head |

对 GQA，若 $H_q$ 能被 $H_{kv}$ 整除，分组大小 $g=H_q/H_{kv}$。Q head $i$ 使用 KV head $\lfloor i/g\rfloor$（从 0 开始）。

$$O_i=\mathrm{softmax}\left(\frac{Q_iK_{\lfloor i/g\rfloor}^T}{\sqrt d}\right)V_{\lfloor i/g\rfloor}$$

同一组的多个 Q head **仍有各自的 Q 和注意力权重**。即使 key 相同，不同 Q 产生的分数与输出可以不同。

## 三、缓存节省如何计算？

对于固定层数、token 数、头维度和数值精度：

$$\frac{M_{GQA}}{M_{MHA}}=\frac{H_{kv}}{H_q}$$

设 32 层、131,072 token、每头 128 维、BF16，单序列：

| KV heads | 每 token 所有层 | 总缓存 |
|---:|---:|---:|
| 32 | 512 KiB | 64 GiB |
| 8 | 128 KiB | 16 GiB |
| 1 | 16 KiB | 2 GiB |

实际注意力内核如能将加载的同一份 KV 在多个 Q heads 间共享，还能降低 HBM 读取量。但这并不意味着算力也直接按 32/8 缩小：每个 Q head 仍做自己的 dot product。

## 四、它改变哪些权重、张量及运算？

投影后的 Q shape 为 $[B,L,H_q,d]$；K 和 V shape 为 $[B,L,H_{kv},d]$。生产级实现应让 kernel 直接处理不同 Q/KV 头数，不要为了方便把 KV cache 永久扩展为相同头数，否则会失去缓存优势。

Q/O 投影基本保持原来的宽度，K/V 投影权重和结果张量缩小。完整 attention 的 Q-K 配对仍有 $H_q L^2$ 的量级。优化收益主要来自缓存、读取以及更小的 K/V 投影与相关开销。

## 五、为什么不只用 MQA？

单 KV head 能最强地压缩普通 KV，但约束也最大，有可能造成模型质量损失。GQA 的组数是质量与推理成效之间的设计点。论文还讨论把已有多头 checkpoint 的 K/V head 聚合，再进行少量继续训练；不能只在推理配置上把独立头合并，期待无损正常运行。

部署时需要留意 TP：若 KV heads 比 TP rank 数还少，部分实现会复制 KV 头；此时实际每卡缓存并非简单除以 TP。检查 kernel、分片策略和显存实测。

## 六、与 MLA 的区别

GQA 保留若干组显式 K/V 向量；MLA 保存共享的低秩潜向量，通过学习得到的上投影恢复各头功能。两者都缓解 KV cache，但不是同一种约束。GQA/MQA 也可以组合稀疏位置选择、KV 量化和 FlashAttention。

**一句话：** 不减少 Q head 数、不减少历史长度，减少的是每个 token 要存几组 K/V。

## 原始资料

- [Multi-Query Attention（2019）](https://arxiv.org/abs/1911.02150)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（2023）](https://arxiv.org/abs/2305.13245)
