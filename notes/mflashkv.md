## 一、为什么稀疏注意力还会把显存吃满？

**MFlashKV** 是 MiniMax 2026 年 12 月公开的高性能稀疏注意力推理存储系统。它和 [MSA2](msa2.md) 一起设计，让完整历史 KV 可保存在 NVMe SSD 上，而 GPU HBM 只保存实际需要的工作集和索引。这不是另一种 softmax 数学公式，也不是权重量化格式。

Agent 的上下文常常很长：它思考、调用工具、追加输出，重复几十轮。即便每步 attention 只选择 2,048 个历史 token，哪些 token 被选中仍会随层和生成步骤改变，因此不能丢掉其余历史。若每个并发会话都保留完整 KV，GPU HBM 很快用完，主机 DRAM 也可能成为昂贵的容量瓶颈。

![完整历史留在 SSD，索引与热门块驻留 HBM](../dist/diagrams/mflashkv-tier.svg)

## 二、为什么 SSD 不能简单代替 HBM？

HBM 在 GPU 包装内，适合计算所需的高带宽低延迟访问；NVMe SSD 容量更大、成本低，却有远高于内存的随机读延迟。若注意力在每层临时决定要读哪里，再同步读 SSD，所有读盘时间都会进入 decode 关键路径。

MFlashKV 论文的测试环境中，单个 4 KiB 远端 RoCEv2 读中位数约 65.6 微秒；串行完成 16 个块约 802.1 微秒。批处理 64 块只约 137 微秒，这说明并发队列和提前发起 I/O 至关重要。这是特定硬件测试，不是所有 SSD 的时延。

要实现高效 offload，至少需要三个条件：

- 早一点知道要读哪些块；
- 少一点真正的缺失块，并把块大小与 SSD 页对齐；
- GPU 在读盘期间不用一直等 CPU 或轮询，可以继续计算。

## 三、模型侧：两层 lookahead 加 4 KiB 页

[MSA2](msa2.md) 的目标层实际索引读取前面两层的隐藏状态，索引 key 每 4 个池化为 1 个。索引可常驻 HBM，历史主 KV 中一个 16-token 块正好对应一个 4 KiB 的 FP8 payload。在公开设计中，FP4 索引每个压缩 key 72 B（含 scale），池化后约为 18 B/token/layer。

相比之下，M4 单个主 KV token 纯 payload 256 B/layer。若 1,000,000 token、68 层，索引约 1.224 GB，主历史约 17.408 GB；这只是逻辑数据估算，真正驻留容量依分片、量化、固定缓存区和请求数变化。

注意 GB 表示十进制 $10^9$ 字节，GiB 表示 $2^{30}$ 字节。池化索引中每 4 token 共用一个 72 B key（因此每 token 18 B），主 KV 每 token 256 B，16 token 合为一个 4096 B 页。4 KiB 是一次对齐读的载荷，不代表 SSD 只用这一点物理空间，也不包括读写元数据。

目标层 $\ell$ 的索引从第 $\ell-2$ 层 attention 后触发。一个充分的调度条件为：

$$T_{\mathrm{sel}}\le T_{\mathrm{MoE,\ell-2}},\qquad T_{\mathrm{fetch}}\le T_{\mathrm{layer,\ell-1}}$$

符号中 $\ell$ 是当前目标层编号，$T_{\mathrm{sel}}$ 是计算索引并选块的时长，$T_{\mathrm{fetch}}$ 是取得缺失块的时长；$T_{\mathrm{MoE,\ell-2}}$ 是前两层位置的 MoE 计算时间，$T_{\mathrm{layer,\ell-1}}$ 是前一层的计算窗口。两个不等式分别要求“选块”和“取块”赶在它们对应的计算阶段结束之前完成。它是足够条件，不是强制每次准确等于窗口；若某次取块晚了 30 微秒，主注意力仍要等数据就绪。

例如前段 MoE 可提供 100 微秒、下一层可提供 180 微秒的示例窗口，若选择用 80 微秒、预取用 150 微秒，两者都有余量；若预取超过可用时间，仍必须等待。延迟的优化不是遗漏数据，而是减少实际等待。

![两层提前选块，为选择和 SSD 预取分别创造计算重叠窗口](../dist/diagrams/mflashkv-timeline.svg)

## 四、HBM 里应该留哪些块？

MFlashKV 不是每个 session、每层都单独切固定缓存配额，而是在每张 decode GPU 上建立一个全局共享的 **exact LRU** 热缓存池（Least Recently Used，最近最少使用）。剩余历史保存于 SSD，索引和必要的固定块保留在 HBM。没有 lookahead 的前两层也需特殊处理，论文实现让它们的 KV 驻留 HBM。

每次选择集合后：

1. 合并当前一批请求、投机 query 和共享前缀的重复块。
2. 查找 HBM 命中；命中直接读取并更新最近使用状态。
3. 未命中为其分配或淘汰冷槽位，并生成一批 SSD 读请求。
4. 把历史块装入保留槽后，让主注意力按 block table 读取。

![同一 GPU 的多层多请求共用热缓存池，不是跨层共用同一个 KV 值](../dist/diagrams/mflashkv-pool.svg)

批量访问特别关注**最差层**而非仅平均命中率：若某一层突然出现大量 cache miss，即使其他层几乎全命中，它也会拉慢整次 decode。全局池能把空间从冷层、短请求转给热点层和长请求。

若每次读取 $U$ 个去重后的历史块、命中率 $h$，理想情况下：

$$N_{\mathrm{read}}=U(1-h),\qquad D_{\mathrm{read}}=4096U(1-h)\ \text{bytes}$$

$N_{\mathrm{read}}$ 是需真正发出的缺失块读次数（简化不考虑请求合并等低层细节），$D_{\mathrm{read}}$ 是总数据量；$h$ 用 0 到 1 的小数表示命中率，不能直接代入 90。IOPS（Input/Output Operations Per Second，每秒 I/O 次数）决定小块访问在高并发下是否及时，顺序读带宽高并不保证随机读延迟低。

假设 1,000 个待访问块、90% 命中，则只需读 100 个 4 KiB 块，即 400 KiB；如果命中率掉到 50%，将变成 2,000 KiB。该算例说明缓存策略和 I/O 带宽约束的关系，不是实测。

## 五、Prefill 如何给 decode 预热？

刚开始 decode 时，缓存空着会有冷启动读风暴。常见做法是把最后一段连续历史搬到 GPU，但真正重要的内容也许在远处。MFlashKV 从 prefill 尾部 query 已经选择过的块中挑选热点，提前通过 RDMA 装入 decode 缓存，并受容量上限约束。相比仅保留最近一段 token，它直接利用模型已形成的访问模式。

这也说明 MFlashKV 和 [Prefix Cache](prefix.md) 互补：前缀缓存负责不重复生成历史 KV；MFlashKV 负责历史 KV 所在的存储层、动态恢复和活跃使用方式；[PagedAttention](paged.md) 则提供逻辑块与物理块的映射思路。

## 六、GPU 发起 I/O：如何避免 CPU 中转？

NVMe 控制器以 submission queue / completion queue 管理请求。MFlashKV 让加速器把已知缺失块地址组成 I/O batch，自行发起，省去 CPU 为每个小块调度和转发；远端路径使用 RDMA（例如 RoCEv2）。

提交与完成被拆开：submit 阶段提交 I/O 后返回，设备开始读盘；GPU 执行其他计算；finish 阶段处理完成事件，将结果放入目标 HBM slot；只有 KV 还没就绪时才阻塞消费它的注意力内核。这里的 CPU-free 指数据路径不需要每次 I/O 由 CPU 经手，控制面初始化与 NVMe 管理仍可能依赖 CPU。

需要特别注意：公开仓库提供低层 I/O 工具和缓存部件，而不是一个能自动替换任意模型注意力的通用服务。实际运行需要模型、runtime、专用驱动、存储布局与安全隔离配合；官方也提示实验应使用专用、可丢弃的 SSD，不要拿重要数据盘直接做低层控制器实验。

## 七、实际收益与适用条件

论文在 MiniMax-M4、多节点 decode、32 块低延迟 NVMe 组成的实验池上，使用编程 Agent 工作负载。其作者报告：

| 指标 | 结果 |
| --- | --- |
| 768 会话，历史尚能放入 HBM | SSD 方案达到全 HBM 吞吐的 99.3% |
| 中位 TPOT 不高于 25 ms 的最高实测输出吞吐 | SSD 53.8K token/s；全 HBM 38.8K token/s |
| 与 Janus 投机预取比较 | 约 1.5–1.8 倍输出吞吐，TPOT 降低约 48–52% |

TPOT（Time Per Output Token）是生成每个 token 的时间。这些是多请求总吞吐，并不是单用户能得到的生成速度。更多请求的历史无需被丢弃或重算，解释了为何 SSD 系统在 HBM 容量受限的场景可以超过全 HBM 基线；并不意味着 SSD 本身比 HBM 快。

可能不适合的场景包括：上下文短、并发少，KV 本来就完全放在 HBM；dense attention 每层仍要访问全部历史；不具备可提前计算的稀疏索引；SSD IOPS、尾延迟、网络带宽或写入寿命不足。对其他模型可复用底层 I/O 思路，但无法直接继承 M4 的选块时机和性能数字。

## 八、三者串起来记

| 技术 | 优化层级 | 一句话 |
| --- | --- | --- |
| [MSA](msa.md) | 模型注意力 | 每个 GQA 组选少量块再精算 |
| [MSA2](msa2.md) | 模型与硬件协同 | 压小单 token 的 KV，提前产生真正的选块集合 |
| MFlashKV | 推理存储 | 把冷历史放 SSD，用 HBM 热缓存与预取重叠保持速度 |

**速记：MFlashKV = 稀疏注意力真正的提前选块 + 4 KiB 页 + HBM 全局热缓存 + GPU 驱动异步 SSD I/O。**


[LastKV](lastkv.md) 同样面向长上下文，但它改变的是模型历史 KV 的层间共享，而非把不同层的原始 KV 放在更便宜的存储上。

## 九、原始资料

- [MFlashKV 论文，2026 年 12 月](https://arxiv.org/abs/2612.09588)，§4–§8 讲述流程、调度窗口、缓存与实测。
- [MiniMax-AI/MFlashKV 官方仓库](https://github.com/MiniMax-AI/MFlashKV)。
- [MSA2 论文](https://arxiv.org/abs/2612.07395)。
- 延伸阅读：[MSA](msa.md)、[MSA2](msa2.md)、[Prefix Cache](prefix.md)、[PagedAttention](paged.md)。
