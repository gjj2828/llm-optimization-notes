## 一、从 MHA 到 MQA：为什么只保留一组 K/V？

2017 年的 [MHA（多头注意力）](mha.md) 为每个 Query head 都学习独立的 K 和 V 投影。长上下文解码时，每生成一个 token，都需要访问已经缓存的历史 K/V。

2019 年，Noam Shazeer 提出 MQA（Multi-Query Attention，多查询注意力）：保留多个 Query head，但让它们共同读取**唯一一组 Key 和 Value head**。这并不是把整个注意力变成单头，也不是把历史 token 压缩成一个 token。

![MQA：多个查询头共享一组历史 K/V，每头单独计算注意力](../dist/diagrams/mqa.svg)

## 二、矩阵维度：到底缩小了什么？

沿用 MHA 的符号：$L$ 是 token 数，$D$ 是 hidden size，$H_q$ 是 Query head 数，$d$ 是每个 Q/K/V head 的维度（为便于比较，假设三者等维）。忽略 batch 和 bias，MQA 令 $H_{kv}=1$。

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V$$

| 张量或权重 | MHA | MQA |
|---|---|---|
| $X$ | $L\times D$ | $L\times D$ |
| $W_Q$ | $D\times(H_qd)$ | $D\times(H_qd)$ |
| $W_K,W_V$ | $D\times(H_qd)$ | $D\times d$ |
| $Q$ | $L\times H_q\times d$ | $L\times H_q\times d$ |
| $K,V$ | $L\times H_q\times d$ | $L\times 1\times d$ |
| $W_O$ | $(H_qd)\times D$ | $(H_qd)\times D$ |

例如 $D=4096,H_q=32,d=128$：$W_Q$ 仍为 $4096\times4096$，而 $W_K$ 和 $W_V$ 各自从 $4096\times4096$ 缩为 $4096\times128$。每个 K/V 投影的参数量变为原来的 1/32。原始隐藏向量仍完整参与所有投影。

## 三、共享 K/V，为什么仍然有多个注意力头？

对第 $i$ 个 Query head，单头查询 $Q_i$ 的形状为 $L\times d$，共享的 $K,V$ 也是 $L\times d$。每个头都用自己的 Q 计算：

$$S_i=\frac{Q_iK^T}{\sqrt d}+M,\qquad A_i=\mathrm{softmax}_{row}(S_i),\qquad O_i=A_iV$$

| 单头中间结果 | 形状 |
|---|---|
| $Q_iK^T$ | $L\times L$ |
| $A_i$ | $L\times L$ |
| $O_i=A_iV$ | $L\times d$ |
| 拼接所有 $O_i$ | $L\times(H_qd)$ |
| 乘 $W_O$ 后 | $L\times D$ |

共享 K 并不意味着 $A_i$ 相同，因为每个 Query head 的 $Q_i$ 不同。例如两条可见历史 token 的共享 V 分别为 $[1,2]$ 和 $[5,6]$，一个头的权重为 $[0.9,0.1]$，得到 $[1.4,2.4]$；另一个头权重为 $[0.1,0.9]$，得到 $[4.6,5.6]$。两个头读取的是同一组数据，却可以关注不同位置。

**因此，MQA 减少的是 K/V head 数量，不减少 Q head 数量、不合并注意力权重矩阵，也没有改变最终输出维度。**

## 四、KV Cache 能省多少？

每个 token 每层只需保存一条 d 维 Key 和一条 d 维 Value。设 $B$ 是序列数，$N$ 是层数，$b$ 是每元素字节数：

$$M_{MQA}=2BLNdb,\qquad \frac{M_{MQA}}{M_{MHA}}=\frac1{H_q}$$

固定 32 层、32 个 Q heads、每头 128 维、BF16（2 字节）、单序列：

| 结构 | 每 token 所有层 | 8,192 token | 131,072 token |
|---|---:|---:|---:|
| MHA（32 KV heads） | 512 KiB | 4 GiB | 64 GiB |
| MQA（1 KV head） | 16 KiB | 128 MiB | 2 GiB |

这只是主 KV Cache 的理想容量，不包括权重、对齐、其他运行时缓冲区或跨 GPU 复制。

## 五、为什么主要改善 Decode？

Prefill 阶段，每个 Q head 仍需要计算全部可见历史位置（因果掩码下每头约 $L(L+1)/2$ 个配对）。共享 K/V 不会让 Q-K 配对数减少 32 倍。

Decode 阶段只有一个新 token 的查询。单个 $Q_i$ 为 $1\times d$，历史 $K^T$ 为 $d\times L$，所以每头分数仍为 $1\times L$，输出为 $1\times d$。

$$F_{\mathrm{decode}}\approx4H_qLd$$

这里忽略投影、softmax 等开销，FMA 按 2 FLOPs 计。主注意力算量与同 Q heads、同头维度的 MHA 相当；但只需要一份历史 K/V。理想的融合 kernel 可以一次加载共享数据，再供多个 Query head 使用，减少 GPU HBM 读取。实际速度还受算力、batch、访存布局、kernel 与并行方式影响，不能把 32 倍缓存缩减直接当成 32 倍速度提升。

## 六、为什么后来又出现 GQA？

MQA 让所有 Query heads 都依赖同一组 K/V，相比 MHA，模型对 Key 和 Value 的独立表示自由度更小。论文实验发现，在一些任务上这点约束可以接受，但并不能保证所有模型无损。尤其需要注意：不能把训练好的 MHA 任意挑一组 K/V 投影或简单改配置就当成标准 MQA，通常需要对应训练或继续训练。

2023 年的 [GQA（分组查询注意力）](gqa.md) 提供了中间方案：保留多个 KV heads，每组 Query heads 共享一组 K/V。比如 32 个 Q heads、8 个 KV heads，每组 4 个 Q heads；既能减少缓存，又比 MQA 保留更多表示自由度。

**记忆点：** MHA 每个 Q head 自带 K/V；MQA 所有 Q heads 共用一组 K/V；GQA 把 Q heads 分组共享 K/V。三者都可以保留全历史注意力。

## 原始资料

- [Fast Transformer Decoding: One Write-Head is All You Need（2019）](https://arxiv.org/abs/1911.02150)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（2023）](https://arxiv.org/abs/2305.13245)
