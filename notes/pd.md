## 一、为什么单个 GPU 同时跑两个阶段会互相干扰？

Prefill 是处理输入 prompt 并构建 KV 缓存，通常有大量 query token 并行，较容易形成大矩阵乘法。Decode 则每个序列每步生成一个 token，尤其小 batch 时容易受权重和 KV 的 HBM 搬运限制。

两者需要不同计算形状、batch 和时延目标。混在同一个 GPU 上，一次大 prefill 可能阻塞正在流式生成的 decode，使用户看到输出突然暂停。

![Prefill 池传输 KV 给 Decode 池](../dist/diagrams/pd.svg)

## 二、两个服务池具体如何工作？

P/D Disaggregation（Prefill–Decode Disaggregation）把 prefill 与 decode 调度到不同 worker/group：

1. Router 根据 prompt 长度、负载与 cache 位置选择 prefill worker。
2. Prefill 完成 prompt 部分的 KV；将足以恢复 generation 的状态传给 decode worker。
3. Decode worker 将多个活跃序列组成持续 batch，不断产生输出。结束后回收 KV。
4. 系统根据两侧负载、显存、目标时延与网络重新调度。

这不会改变模型 attention 或 FFN 的数学，只改变在哪些硬件上执行。

## 三、什么是 TTFT、TPOT、Goodput？

这些指标衡量不同的阶段，且不应只比较平均值。一些服务以首个非空文本 token 为首 token，另一些以产生第一个输出事件为准，需统一测量口径。

TTFT：从请求到第一个 token 的耗时，包括排队、prefill、可能的传输和首 token 相关处理。TPOT（Time Per Output Token）：稳态输出 token 间隔的度量，实际测量口径通常要看服务定义。

TTFT（Time to First Token）衡量首次响应，TPOT 衡量后续输出。比如收到请求 450ms 后输出第一个 token，后面 9 个 token 共耗时 180ms，则 TTFT=450ms，后续平均 TPOT=20ms，对应约 50 token/s。不应把这两段合并称为稳态 Decode TPS。

SLO（Service Level Objective）是服务目标，例如要求 TTFT≤1s 且 TPOT≤50ms。若 100 个请求每秒完成，却只有 70 个同时符合两个目标，则满足目标的 goodput 为 70 requests/s（此为示例口径，不同论文还可能按 GPU 资源归一化）。

Goodput 关注在目标 TTFT、TPOT SLO 均符合时能完成多少请求，而不是简单 raw tokens/s。分离可以提高满足时延目标的吞吐，因为两侧能独立优化。

## 四、KV Transfer 的代价如何算？

以普通 GQA 为例，单序列 32 层、8 KV heads、128d、BF16，每 token 为 128 KiB。若 prompt 131,072 token，未压缩全 KV 是 16 GiB。假设有效传输带宽 50 GB/s，仅大致数据搬运下界：

$$\frac{16\times2^{30}}{50\times10^9}\approx0.344\ \mathrm{s}$$

这个式子的分子是数据体积（16 GiB 转为字节），分母是有效带宽（50 十进制 GB/s）。若网络标称 400 Gb/s，除以 8 仅得到理论 50 GB/s，真实有效吞吐可能因协议和网络利用率低于该值。单个请求若只传输未命中前缀部分或可复用已有远端 KV，其实际 payload 还会不同。

还没计序列化、设备同步、网络竞争或重分片成本。并行分片可让多条链路同时工作，但远端多次搬运、TP 配置不一致、拥塞会增加延迟。MLA、FP8/FP4 cache、分层传输有利于降低 payload。

## 五、怎样配置两边 GPU？

Prefill 关心输入吞吐与 TTFT，高算力、大 token batch 和合理 TP/CP 有用；Decode 关心每 token 延迟与并发，显存容量、带宽、权重布局、KV 压缩和动态 batch 更关键。不同网络和任务下瓶颈会变化，Decode 不是永远 memory-bound。

当平均输出很长时，decode 池可能需要更多卡；大量输入、极短输出时，prefill 可能是主要压力。P/D 池若一侧饱和另一侧空闲，整体成本会变高。

## 六、与 Chunked Prefill 的关系

Chunked Prefill 将长 prompt 分成较小块与 decode 迭代交错调度，可在同一 GPU 减少大 prefill 的阻塞；P/D 分离则借助不同 GPU 隔离两个阶段。前者不需要跨池 KV 传输，后者独立资源和并行方案更灵活。两者也可互结合。

**记忆点：** Prefill 和 Decode 是服务调度维度的分离，不是 CED 那种模型架构分离。

## 原始资料

- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://arxiv.org/abs/2401.09670)
- [Splitwise](https://arxiv.org/abs/2311.18677)
