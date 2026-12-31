## 一、KV Cache 为什么难管理？

LLM 服务端不知道每个请求最终会生成多少 token。若为每个请求预分配最大上下文的连续 KV，短请求浪费大量显存；如果按需扩张连续区域，又可能遇到外部碎片、复制或重新分配的问题。并发越大，长度差异越大，浪费越显著。

PagedAttention 来自 vLLM 的服务系统设计，类比操作系统虚拟内存：逻辑序列连续，但存储在显存中的物理 block 可以不连续。

![逻辑 KV block 到物理显存 block 的映射](../dist/diagrams/paged.svg)

## 二、Block Table 怎么工作？

设 block size=16 token，请求 A 已有 40 token：

- 逻辑块 A0/A1/A2 覆盖 0–15、16–31、32–47（最后只使用前 8 个位置）。
- 分配任意空闲物理块，例如 P7/P2/P12。
- A 的 block table 记 [7,2,12]。

读取第 $t$ 个 token 的 KV 时：

$$\text{logical block}=\lfloor t/b\rfloor,\quad\text{offset}=t\bmod b$$

这里 $t$ 为序列中的 token 下标（从 0 开始），$b=16$ 为每个块容纳的 token 数，floor 表示向下取整，mod 表示整除后的余数。例如 t=35：逻辑块号为 2，块内偏移为 3；查询该请求的 block table 第 2 项，得到 P12，再读取 P12 内第 3 个位置。逻辑块的编号不等于物理显存地址。

其中 $b$ 是块的 token 容量。内核通过 block table 找到物理地址，再按 offset 读取该层的 KV。

## 三、怎样减少浪费？

如果请求最大允许 4,096 token，却只用了 40 token，以 16 token 块为例，只占 48 token 的 cache 容量，而不是 4,096。最后一块未使用位置为 8。一个长度 $L$ 的请求分配量约为：

$$L_{allocated}=b\lceil L/b\rceil$$

ceil 表示向上取整，$L_{allocated}$ 是已分配 token 槽位总数（不是显存字节数）。如果每 token 在本设备占用的 KV 为 C 字节，则理想分配量约为 $L_{allocated}C$；例如每 token 128 KiB，48 个槽位是 6 MiB，而预留 4096 个槽位是 512 MiB。

单请求因尾块对齐浪费不足一个 block（如果还有额外预留和状态，要另计）。这避免按最大长度占用全部内存，支持在服务中动态加入、完成请求以及回收 block。

## 四、前缀共享与 Copy-on-Write

若两个请求共享同一个 token 前缀，且模型配置一致，就可共享已计算的物理块。假设共用前 32 token（两个块），A 与 B 要生成不同 token，只需为后续位置分配自己的块。若最后一个正在追加的块被两个请求共享，必须先复制这一块，而不是写入共同区域，否则两个序列会互相污染。

引用计数管理共享 block 的生命周期；没有引用时回收或按策略留作 Prefix Cache。

## 五、它不是缓存压缩

PagedAttention 不改变 KV 元素数、head 数、精度，也不减少模型 attention 所需的 token，避免将分页和 MLA 混淆。它降低的是内存管理浪费和重复存储，让相同 GPU 能容纳更多并发，吞吐因而提升。落到实际 kernel，要处理地址翻译、非连续布局、数据对齐、分块与稀疏 gather。

## 六、和 Continuous Batching 的关系

Continuous Batching 允许每个 decode iteration 重新组合未完成请求与新请求，而不等待整批结束。分页 KV 是实现动态调度的重要基础。

块大小太大时尾块浪费增加；太小时 block table 和访问开销增加。选择需要看实际序列长度、并发策略、硬件和实现限制。观察 GPU KV block 使用率、抢占/换出频率、prefix hit rate、延迟分位数，而不是只比较理论容量。

**记忆点：** PagedAttention 解决“KV 该放在哪、如何共享和回收”，不是“KV 本身存多小”。

[BrowSA](browsa.md) 在分页布局上进一步根据语义块相似性排列 KV，让逻辑上一起选中的块尽量共享物理页。

## 原始资料

- [Efficient Memory Management for Large Language Model Serving with PagedAttention（2023）](https://arxiv.org/abs/2309.06180)
- [vLLM 项目](https://github.com/vllm-project/vllm)
