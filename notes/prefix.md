## 一、为什么聊天和 Agent 特别适合 Prefix Cache？

多轮对话、工具调用、重复系统提示中，相邻请求通常有很长的完全相同前缀。每次重新计算一遍历史不但浪费算力，还增加 TTFT（Time to First Token，首 token 延迟）。

自回归 Transformer 使用因果 attention，所以只要模型配置相同、前缀 token 完全相同，前缀位置的 KV 就不依赖后面追加的内容，可以直接复用。

![共享前缀、后缀分支与缓存命中](../dist/diagrams/prefix.svg)

## 二、命中规则不是文本看上去相同

典型引擎按 token 序列、模型权重/适配器、位置或其它影响 KV 的配置确定可复用前缀。不同服务的缓存 key、租户隔离和最短前缀门槛可能不一样。Provider 的 Prompt Cache 是服务层功能，不意味着任何同文本的 API 请求都必定命中。

举例：

```text
A: [system][history][tool result X][question A]
B: [system][history][tool result X][question B]
C: [system][history changed][tool result X][question C]
```

B 可复用 A 的共同前缀；C 如果中间 token 发生改变，之后虽然文字相同，也不再是同一个因果前缀。参数如采样温度一般不改变给定 token 输入的 K/V，但框架如何建立 cache key、推理配置是否改变内部前缀，应以对应服务为准。

## 三、RadixAttention 如何管理？

SGLang 的 RadixAttention 用压缩前缀树组织 token 序列与对应 cache 块。一条共享路径代表多个请求共同的前缀，分叉点之后保有独立后缀。它和 PagedAttention 类似，可以利用非连续存储和细粒度回收，重点是缓存复用的索引结构与调度。

当内存不足，未被活跃请求引用的缓存可按策略淘汰；短期复用率高的前缀应优先保留。跨 worker 复用则可能需要同步/传输或更高级的路由。

## 四、缓存命中到底省了多少？

设完整提示长度 $L$，命中前缀 $P$，新后缀 $S=L-P$。需要只对 $S$ 个新 query 建立 KV，但每个新 query 仍要关注其之前可见的前缀。对于 dense attention，忽略头维度等，剩余配对数：

$$P S+\frac{S(S+1)}2$$

而完整 prefill 约为 $L(L+1)/2$。

为什么不是只算 $S(S+1)/2$？对于后缀的第 1 个 query，需要读取 P 个历史前缀位置加自己；第 2 个需要 P+2 个，依次到第 S 个需要 P+S 个。把它们相加：

$$\sum_{j=1}^{S}(P+j)=PS+\frac{S(S+1)}{2}$$

因此命中前缀消除了它自己那部分 query 的计算，却没有消除后续 query 对前缀 Key/Value 的依赖。例如 P=3、S=2，原来需 15 次单头配对，命中后只需 4+5=9 次。

如果 L=100,000、P=90,000、S=10,000，核心配对约 0.95 billion vs 5 billion，约剩 19%；线性投影/FFN 的 token 计算则约剩 10%。这是示意，不等于 TTFT 或实际计费必然降低同样比例。

## 五、用户侧如何提高命中？

- 把长期不变的系统说明、工具 schema、文档放前面，易变任务内容放后面。
- 稳定工具顺序和序列化方式，避免每轮改变前面时间戳或动态设置。
- 不要假设切换模型可复用同一缓存；不同模型一般不兼容。具体 API 中可支持在历史末尾追加配置更新，但这是产品特定机制。

缓存可能过期、被逐出或落到其他 worker，因此必须读实际响应的 cached token 或引擎命中率，而不是只按文本推测。缓存中的安全隔离尤其重要。

## 六、缓存并不等于免费或无运算

命中节约 prefill 计算，不影响后续 decode 每步读取/关注历史的必要性。外部存储中的 KV 如果要传回 GPU，仍有带宽、时延开销。服务端会在 HBM、host memory、SSD 间权衡保存成本与计算成本。

**记忆点：** Prefix Cache 是“同一份前缀不再计算两次”，不是“后缀不再需要前缀”。

[BrowSA](browsa.md) 对 KV 物理重排提出按完整 prompt 段独立聚类，避免后缀改变时打乱可复用前缀的页布局；论文实测关闭前缀缓存。

## 原始资料

- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- [OpenAI API Prompt Caching（服务特定行为）](https://developers.openai.com/api/docs/guides/prompt-caching)
