## 一、为什么一个 token 一个 token 地生成很慢？

自回归生成需要先获得当前位置 token，才能计算下一个位置。标准 decode 连续生成 5 个 token 通常要对大模型进行 5 次串行迭代。每一次都有读取权重、KV、kernel launch 等成本，而小 batch 时 GPU 计算单元可能利用率不高。

Speculative Decoding（投机解码）让一个较便宜的 draft 模型或预测头先产生候选，再用 target 大模型并行验证多个候选位置。

![草稿 propose、目标模型验证、接受或回退](../dist/diagrams/spec.svg)

## 二、以 Greedy 解码为例

假设当前上下文要求下一个词序列为“今天 天气 很 好”，draft 先提议 4 个 token：

```text
draft:     今天  天气  真  好
target:    今天  天气  很  ...
```

目标模型可以在一次 causal forward 中检查这些候选的下一 token 分布。如果前两个匹配、第三个不匹配，则接受前两个，并在第三个位置采用目标输出“很”；之后以 draft 错误历史为条件的候选不能直接使用，丢弃再开始下一轮。

最终 greedy 路径与目标模型原本逐步执行一致（忽略浮点/实现差异）。

## 三、随机采样时怎么保证目标分布？

不能简单地“两个模型采样的 token 一样就接受”，否则分布可能改变。标准 speculative sampling 通过概率校正处理。设建议 token 为 $x$，draft 概率 $q(x)$，target 概率 $p(x)$：

$$a(x)=\min(1,p(x)/q(x))$$

$x$ 是 draft 实际提议的 token，不能将 p/q 理解成两个模型的整体准确率；$p(x),q(x)$ 是它们在同一个已接受前缀条件下，对此 token 的下一 token 概率（包括相同采样约束所形成的分布）。若 q(x)=0，draft 本来就不会提议 x，因此该比值不需要计算。$a(x)$ 是接受概率，$\min(1,\cdot)$ 把接受率限定在 [0,1]。实际可采样一个均匀随机数 u，若 $u\le a(x)$ 就接受。

按 $a(x)$ 的概率接受候选；如果拒绝，从校正后的剩余分布采样：

$$p_{res}(x)\propto\max(0,p(x)-q(x))$$

拒绝后的残余分布 $p_{res}$ 需要除以所有 token 的 $\max(0,p-q)$ 之和才能成为概率。其中 $\propto$ 表示成比例，而不是已经归一化。假设词表只有 A/B/C，draft 概率 q=[0.6,0.3,0.1]，target 概率 p=[0.3,0.4,0.3]。三个 token 接受率分别为 [0.5,1,1]，无条件接受概率为 [0.3,0.3,0.1]，合计 0.7。有 0.3 的概率拒绝，残余 [0,0.1,0.2] 归一化为 [0,1/3,2/3]。因此拒绝后追加概率 [0,0.1,0.2]；接受概率与校正概率之和恰好是目标 p。

一般地，draft 提议并被接受的无条件概率为 $q(x)\min(1,p(x)/q(x))=\min(p(x),q(x))$；拒绝的总概率等于剩余概率质量 $\sum_x\max(0,p(x)-q(x))$。所以每个 token 最终概率为 $\min(p(x),q(x))+\max(0,p(x)-q(x))=p(x)$。这才是严格投机采样不改变目标分布的原因。

完整算法对 accepted prefix 逐位置处理。如果所有草稿 token 接受，可以额外从目标模型预测分布取一个 token。正确的校正机制可保持目标采样分布，并非所有近似多 token 解码方案都做严格校正。

## 四、速度提升如何计算？

设每轮平均提交 $a$ 个真实输出 token（包括校正或额外 token），草稿和验证总耗时 $T_{draft}+T_{verify}+T_{misc}$：

$$\mathrm{TPS}\approx\frac{a}{T_{draft}+T_{verify}+T_{misc}}$$

TPS 是 Tokens Per Second，单位 token/s，分母用秒。$T_{\mathrm{draft}}$ 是生成草稿的耗时，$T_{\mathrm{verify}}$ 是目标模型并行验证耗时，$T_{\mathrm{misc}}$ 是其它调度、采样及状态处理耗时。这里的 a 是本轮平均真正提交的 token 数，区别于上一节的 $a(x)$ 接受概率。若平均实际提交 a 个 token，则平均 TPOT 约为总耗时/a。

假设普通解码每 token 20ms。如果一轮草稿 5ms、验证 25ms、其它 2ms，平均提交 3 个 token，则平均约 10.7ms/token，对应约 1.875×；如果只平均提交 1 token，则 32ms，反而更慢。这是说明性例子，不是一个实际模型的基准。

## 五、Draft 与 MTP、EAGLE 的区别

- 独立小模型：可用于现成大模型，无须修改目标权重，但要额外加载和执行 draft，tokenizer 和生成接口需兼容。
- MTP（Multi-Token Prediction）：训练阶段预测未来多个位置，可以用额外预测模块生成草稿。DeepSeek-V3 给出一个 MTP 架构，主模型仍可标准解码。
- EAGLE 等：用目标模型特征预测后续表示/草稿，目标模型进行验证，具体候选树和校正方式因实现而异。

这些方法都试图减少大模型串行步骤，但不是同义词。

- [DFlash / DFlash 2](dflash.md)：将草稿生成本身改为块并行预测，目标模型验证规则不变。
- [GGUFlash](gguflash.md)：面向 GGUF 的执行引擎，优化多候选验证和循环状态回滚。

## 六、什么时候收益有限？

接受率取决于模型、语言、任务、采样策略，难预测的输出会降低收益。目标验证 batch 可能与其它请求争用算力，高并发时 baseline 已高效，投机不一定提升系统总吞吐。还要处理 accepted token 的 KV commit 与 rejected token 回滚。

**记忆点：** 小成本预测 + 大模型验证；不要把 draft 的候选直接当作目标模型最终输出。

## 原始资料

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [DeepSeek-V3 技术报告（MTP）](https://arxiv.org/abs/2412.19437)
- [EAGLE](https://arxiv.org/abs/2401.15077)
