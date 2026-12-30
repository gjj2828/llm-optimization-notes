## 一、为何把模型做成专家而不是单个大 FFN？

Transformer 的 FFN 通常占据大量参数和算力。如果把 FFN 的隐藏层继续加大，所有 token 都会调用其全部权重。MoE（Mixture of Experts）将其拆成多个专家，每个 token 根据内容只调用部分专家，以总参数容量和每 token 计算量解耦。

![Token 路由到少量专家再汇合](../dist/diagrams/moe.svg)

## 二、Router 如何选择专家？

令 token 隐状态为 $x$，路由器产生专家分数 $r=W_rx$。经过 softmax 或 sigmoid 等实现定义的评分，再按 Top-K 选专家并组合结果：

$$y=\sum_{i\in\operatorname{TopK}(r)} g_i(x)E_i(x)$$

$E_i$ 通常是 FFN；$g_i$ 为路由权重。部分架构还额外设置所有 token 都经过的共享专家。专家不是独立完整聊天模型，而是同一网络层中的可学习计算模块；也不保证专家对应人类定义的学科。

## 三、总参数与激活参数

设某层有 64 个等大路由专家、每个 10M 参数，另有共享专家 10M，Top-2：

| 参数 | 数量 |
|---|---:|
| 路由专家总权重 | 640M |
| 加共享专家的总权重 | 650M |
| 每 token 激活专家权重 | 30M |

这只计算该层专家部分。实际模型还包含 attention、embedding、router 等公共参数。

如果权重是 BF16，650M 裸权重约 1.3 GB；单 token 计算仅调用少量专家，但同一批次中不同 token 可能覆盖很多专家，权重仍需驻留或从别处调入。不能用“激活 30M”等价计算总显存。

## 四、Expert Parallelism 的数据流

当专家分布在多张 GPU 上时，路由器得到目的专家，每个 rank 把对应 token hidden state 派发到存放目标专家的设备，通常是 all-to-all 通信。专家完成 FFN 后将输出交换回原 rank，按权重合并。Attention DP 和 EP 可共同让每张卡负责不同请求的 attention、共享全局专家组。

路由不平衡会导致某些 GPU 比其它 GPU 忙；少量 token 进入每个专家时 GEMM 尺寸小，核利用率可能低。通信、同步、buffer 与专家权重加载都应计入真实性能。

## 五、路由训练与负载均衡

质量目标会使部分专家更受欢迎，训练系统必须在专家专门化与资源平衡之间折中。可采用辅助负载均衡损失、动态 bias、容量限制/溢出处理等策略。DeepSeekMoE 使用更细粒度专家及共享专家设计；V3 报告还讨论无辅助损失的负载均衡方案。不同模型使用不同 routing 规则，不能把任一机制视为 MoE 标准。

## 六、MoE 推理如何优化？

关注总权重大小、激活参数、batch 内实际触及专家数、EP通信成本、量化、Grouped GEMM 以及设备拓扑。小 batch decode 和长 prompt prefill 的专家计算形状会不同；低激活参数不保证更高单用户 TPS，而合适的硬件集群能提高总体吞吐。

**记忆点：** MoE 是参数维度的稀疏激活。DSA 是历史位置的稀疏 attention，两者可以同时存在。

## 原始资料

- [DeepSeekMoE](https://arxiv.org/abs/2401.06066)
- [DeepSeek-V2（MLA + DeepSeekMoE）](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
