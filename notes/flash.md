## 一、核心问题不是 FLOPs，而是数据搬运

传统 attention 的直观实现先计算 $S=QK^T/\sqrt d$，在显存中保存 $L\times L$ 分数矩阵，再计算 softmax，写出概率矩阵，最后用它乘 V。即使计算单元足够快，也会发生大量 HBM（High Bandwidth Memory，高带宽显存）读写。片上 SRAM 更快，但容量很有限。

FlashAttention 是 IO-aware 的精确 attention 算法：尽量在片上完成分块的矩阵乘法、softmax 与加权累积，不需要把完整 Attention 矩阵写入 HBM。

![普通 Attention 与 FlashAttention IO 数据流](../dist/diagrams/flash.svg)

## 二、为什么普通分块看起来做不到？

矩阵乘法本身可以分块，但 softmax 需要所有 key 的最大值和分母。如果分块单独 softmax 再拼起来，就是错误结果。比如两块分数分别为 [2,1] 和 [10,0]，第一块内部最大是 2，第二块是 10；整体权重必须主要落在 10。

关键是在线 softmax。对当前 query，维护已处理部分的最大值 $m$、归一化分母 $\ell$、加权 value 累积 $z$。新块分数为 $s_j$：

$$m'=\max(m,\max_j s_j)$$
$$\ell'=e^{m-m'}\ell+\sum_j e^{s_j-m'}$$
$$z'=e^{m-m'}z+\sum_j e^{s_j-m'}v_j$$

处理所有块后 $o=z/\ell$。旧结果会按新的最大值缩放，因此虽分块求值，数学上仍得到整体 softmax。浮点运算顺序可能略有区别。

## 三、GPU 实现的关键

取若干 Q 行和 K/V 行为 tile，载入片上存储，利用 Tensor Core 做点积；在片上对 score tile 执行 softmax 更新与 AV 乘法。最后把结果写回。因果 Attention 可以跳过完全位于未来的 tile。

- 分块使数据复用率提高。
- Fused kernel 减少中间张量与 kernel launch。
- 训练反向可重算局部 score 而非保存完整 attention matrix，以少量计算换内存。
- FlashAttention-2/3 等进一步调整并行分工、异步流水与特定 GPU 特性。

## 四、数量级示例

假设单个 head，L=16,384，BF16 分数，每个完整 $L^2$ 矩阵的 payload：

$$16384^2\times 2=536870912\ \mathrm{bytes}=512\ \mathrm{MiB}$$

若需同时存 score 和 probability，且不计算额外张量，就是约 1 GiB/head 的简化情形。高效普通实现也可能利用 mask/融合；这只是展示 materialize 全矩阵的代价，不是所有 baseline 的实际显存。

FlashAttention 避免显式持久写出该矩阵，但不是 O(L) FLOPs：对于 dense 完整 attention，理论核心配对仍 $O(L^2)$。

## 五、为什么 Decode 要用不同 kernel？

Prefill 有很多 query，可以在 tile 内复用 K/V；decode 通常只有很少 query，主要瓶颈可能是读取历史 KV/权重，尤其低 batch。专门的 decode kernel（例如 split-K 类分割再归约）会更关注带宽、并行度和工作量平衡。

FlashAttention 不等于 FlashDecoding 的所有实现，也不是随便把 kernel 名称改掉就加速。注意头数、GQA/MLA 缓存布局、硬件、dropout/casual mask 等支持。

## 六、能跟什么技术叠加？

GQA/MQA、MLA 更改 K/V 布局，DSA/SWA 改变参加 attention 的位置，KV quantization 更改数据格式，FlashAttention 更改运算调度。它们在概念上可叠加，但需要支持这些形状和选择逻辑的 kernel。判断优化应该看显存峰值、HBM bytes、Tensor Core 利用率、TTFT/TPOT，而不是只看算法名。

**记忆点：** FlashAttention 的主要贡献是 IO 复杂度和内存管理，而非近似化 attention 的数学定义。

## 原始资料

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [FlashAttention-3](https://arxiv.org/abs/2407.08608)
