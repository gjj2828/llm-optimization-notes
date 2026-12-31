## 一、量化优化的是哪个维度？

模型在 GPU 上的成本包括权重、激活、KV Cache、通信与临时工作区。量化让一部分数值使用更低的位宽，降低容量和读取流量；硬件原生低精度计算还可能提升吞吐。

三种常见对象：W（Weights，权重），A（Activations，激活）和 KV Cache。W4A16 表示 4bit 权重、16bit 激活，不代表 KV 也变成 4bit。W8A8、FP8、NVFP4 和 MXFP4 的硬件与尺度布局不同。

![实数映射到低精度编码、scale 与计算路径](../dist/diagrams/quant.svg)

## 二、整数均匀量化最直观的公式

以每组对称 INT4（演示范围 -7 到 7）为例。令一组有 N 个原始浮点值 $x=(x_1,\ldots,x_N)$，最大绝对值 $a=\max_j|x_j|$，量化尺度（scale）$s=a/7$（若整组为 0 则使用非零的约定尺度并编码为 0）。每个 $x_j$ 除以 s 并取整得到整数编码 $q_j$，clip 将超范围值截断；反量化后的近似值记为 $\hat x_j$。同组共享一个 s：

$$q=\mathrm{clip}(\mathrm{round}(x/s),-7,7),\quad \hat x=sq$$

如一组数值 [-1.4,-0.5,0.3,1.8]，取 $s=1.8/7\approx0.2571$，量化结果约为 [-5,-2,1,7]，重构约 [-1.286,-0.514,0.257,1.8]。不同范围、zero point、四舍五入规则会改变误差。

更具体看 $x=-1.4$：除以 s 得约 -5.44，四舍五入到 -5，重构 $-5s\approx-1.286$，误差约 +0.114。只有恰好落在量化网格上的数据才能精确还原。在没有截断且采用最近舍入时，最大绝对舍入误差不超过 $s/2$；数值范围或 scale 太大时，小值更容易被舍入成 0。采用更小 group size 可使用更贴合局部数据的尺度，但 scale 信息占用更多。

这里的 scale 是额外信息。FP8/FP4 使用浮点码表及不同指数/尾数，对小值与大值的表达不均匀，也常结合块级 scale，不是简单的整数均匀格点。

## 三、权重大小如何算？

$$M_{weight,raw}=P\frac{bit}{8}$$

$P$ 是参数个数（例如 70B 指 $70\times10^9$ 个），bit 为一个参数的存储位数，除以 8 将 bit 转成 byte；$M_{\mathrm{weight,raw}}$ 是裸权重字节数。GB 按 $10^9$ B，GiB 按 $2^{30}$ B。

| 70B 参数（70×10⁹） | 理论裸权重 | GiB |
|---|---:|---:|
| BF16 / FP16 | 140 GB | 130.4 |
| 8bit | 70 GB | 65.2 |
| 4bit | 35 GB | 32.6 |

如果每 128 个权重存一个 FP16 scale（仅举例），额外成本 $2/128=0.015625$ bytes/weight，70B 约 1.094 GB。实际文件还可包含 zero point、特殊格式、未量化层和 metadata。

权重量化不代表 FP16 KV 或 activations 也缩小，需分项算总显存。

## 四、为什么有不同量化算法？

- **PTQ（Post-Training Quantization）**：训练后将权重量化，通过校准数据寻找合适尺度/裁剪；部署门槛较低。AWQ 利用 activation 统计保护重要权重通道；GPTQ 利用二阶信息近似做逐层误差补偿。
- **QAT（Quantization-Aware Training）**：训练时模拟或适配量化误差，让权重/表示适应目标精度。
- **动态激活量化**：在推理中根据 activations 计算 scale；代价是运行时量化与数据流开销。
- **KV Cache 量化**：保存或传输低精度 KV，attention 时可能按需反量化。对超长上下文非常有效，但要关注不同层和分布的精度。

## 五、精度越低是否越快？

对一层线性映射 $Y=XW$，若 X 形状 $L\times D$、W 形状 $D\times M$，W4A16 将 W 存成 INT4/FP4 等低位编码，但 X 仍是 16 位。计算时可先在 kernel 内将一组权重按 scale 解码后做 16 位乘加，结果 Y 形状仍为 $L\times M$。W8A8/FP8 则可能让激活也进入硬件低精度矩阵乘法单元。

不是。W4A16 可能只降低权重读取量，GEMM 仍在 BF16 执行，需要反量化；GPU 原生支持的低精度计算可提升理论 TOPS，但 packing、scale、对齐、内核支持和矩阵形状决定实际收益。大 batch 的吞吐提升和小 batch 的 decode 延迟提升可能完全不同。

用 task accuracy、困惑度、显存峰值、prefill TPS、decode TPS、延迟分位数一起评估。模型文件的 GGUF Q4_K_M 与某厂 FP4 accelerator kernel 不应只凭“4bit”判断完全等价。

## 六、与其它 KV 优化如何叠加？

对于 GQA/MLA，结构先决定每条 KV 元素数量；CSA/CSA2 再减少历史条目或跨层重复；FP4 KV 进一步减少每元素平均字节。计算文档给出的 bytes/token 应把所有适用维度一起考虑。

**记忆点：** 先问量化的是 W、A 还是 KV，再问码本、分组尺度、kernel 和硬件是否匹配。

[GGUFlash](gguflash.md) 展示了 GGUF 量化模型如何结合 INT8 Tensor Core 权重重排与推测解码。

## 原始资料

- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [GPTQ](https://arxiv.org/abs/2210.17323)
- [DeepSeek-V4.1-Flash §2.4.4 FP4 Main KV Cache](https://arxiv.org/abs/2609.19969)
