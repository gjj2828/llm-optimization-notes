## 一、五种并行到底切分了什么？

多张 GPU 不是简单地同时执行一个模型。每一种并行方式切分的轴不同：模型权重的维度、网络层、不同序列、数据或专家。推理时需要同时考虑权重部署、KV 分布、计算形状和互联网络。

![DP、TP、PP、EP、CP 的设备分工示意](../dist/diagrams/parallel.svg)

| 名称 | 切分/复制的主要对象 | 典型通信 |
|---|---|---|
| DP（Data Parallelism） | 多个请求 / batch；模型复制 | 训练梯度归约，推理通常各副本相对独立 |
| TP（Tensor Parallelism） | 单层权重矩阵 / heads | All-reduce、All-gather |
| PP（Pipeline Parallelism） | Transformer 层的阶段 | 相邻阶段传 activations |
| EP（Expert Parallelism） | MoE 专家权重 | Token dispatch/combine，常用 All-to-All |
| CP（Context Parallelism） | 长序列的 token 轴 | 交换 K/V 或归约 attention 结果 |

## 二、TP：同一个请求怎样在多卡算一个线性层？

设 $Y=XW$、$W\in\mathbb R^{D\times M}$。列分片：$W=[W_0,W_1]$，则 $Y=[XW_0,XW_1]$。两卡各算一部分输出。另一种行分片：$X=[X_0,X_1]$，$W=[W_0;W_1]$：

$$Y=X_0W_0+X_1W_1$$

各卡算部分结果后求和。配套 TP 可减少每卡权重，且同一个请求使用多个 rank，但层间频繁通信。Q heads、KV heads 的分片/复制策略受架构和 head 数制约。

## 三、DP：一份请求不一定被 8 张卡共同处理

假设 8 张卡、DP8、每个副本能独立容纳所需 attention 权重。请求 R0 分给 GPU0，R1 分给 GPU1 …… 每卡可以同时负责多个请求，Attention DP 一般按请求/批量分配 attention，**不是把单个序列的注意力自动切成八份**。如果该模型 attention 部分同时使用 TP 或 CP，单请求也可能跨卡，须看并行组定义。

训练时 DP 还需跨副本归约梯度；推理时独立副本主要提高吞吐，不一定减少一个请求的延迟。

## 四、EP：为什么 Attention DP8 可以配 EP8？

MoE 的 attention 和专家 FFN 是不同计算阶段。每张卡可执行其本地请求的 attention，再把 token activation 按专家路由发送给 peer GPU，专家计算完成后汇回。

例：8 张卡上的单实例里若 Attention DP8、EP8，8 个 attention 工作组可以各处理请求，MoE 阶段共享分布在 8 卡的专家。另一方案是 4 个独立 2 卡实例、每实例 DP2/EP2，则专家组仅跨各自两张卡、通常需要在四个实例中复制专家权重集合，跨实例不直接路由。假如框架的 EP、DP 含义或分组不一样，必须依据实际配置验证。

并不是“DP8 × EP8 = 64 卡”，这里两个逻辑组复用 8 张物理设备。在其它模型/框架中某些并行维度确实相乘，不能一概而论。

## 五、PP 和 CP 怎样降低单卡压力？

PP 将层分给不同阶段，比如 40 层按 10 层划为 4 个 GPU stage。一个请求必须顺序经过阶段，会产生 pipeline bubbles，微批间流水并行提高利用率。权重不需要每层都做 TP collective，但激活仍跨 stage 传。

CP 把一个长序列切给多个 rank。全注意力时每个 rank 的 Q 仍需考虑其它 rank 持有的可见 K/V，可以 all-gather 或 ring 分块交换并用在线 softmax 归约，避免每卡持有完整历史（具体实现不同）。它针对超长序列，不等同于 DP 那样多请求独立处理。

## 六、如何选择？

- 单模型装不进一张卡：TP/PP 或模型量化，MoE 可考虑 EP。
- 模型能装入一张卡且希望多用户吞吐：DP/更多 replica。
- 一个请求非常长：CP / 长上下文优化，注意 cache 布局。
- MoE 总权重大且专家计算分散：EP，并考虑高速互连和通信重叠。
- TTFT/TPOT 目标不同：P/D 分离下可为各阶段选不同并行方式。

参数名不是充分信息。需要看实际 rank group、每个请求所在 rank、KV cache 是否分片/复制、专家分布、all-to-all 路径、GPU 拓扑和 workload。

**记忆点：** DP 分请求、TP 分矩阵、PP 分层、EP 分专家、CP 分长序列；同一组卡可能在不同计算阶段承担不同并行角色。

## 原始资料

- [Megatron-LM（Tensor Parallelism）](https://arxiv.org/abs/1909.08053)
- [DeepSeek-V3（MoE 与高效并行推理）](https://arxiv.org/abs/2412.19437)
- [Ring Attention（长序列分块交换）](https://arxiv.org/abs/2310.01889)
