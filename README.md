# 大模型优化技术速查 · LLM Optimization Notes

中文大模型优化技术知识库，围绕模型架构、注意力机制、推理系统、数值精度和分布式并行整理原理、公式、算例和图示，便于快速回顾与深入学习。

**代码：MIT · 原创内容：CC BY 4.0**

**在线阅读：** [图文速查手册](https://gjj2828.github.io/llm-optimization-notes/)（GitHub Pages）

## 技术目录

| 分类 | 图文讲解 |
| --- | --- |
| 注意力基础 | [MHA](notes/mha.md) 多头注意力 · [MQA](notes/mqa.md) 多查询注意力 · [GQA](notes/gqa.md) 分组查询注意力 |
| KV Cache 与稀疏注意力 | [MLA](notes/mla.md) · [DSA](notes/dsa.md) · [MSA](notes/msa.md) · [MSA2](notes/msa2.md) · [BrowSA](notes/browsa.md) · [SWA](notes/swa.md) · [CSA / HCA](notes/csa.md) · [CSA2](notes/csa2.md) · [LastKV](notes/lastkv.md) |
| 模型架构 | [CED](notes/ced.md) 因果编码器-解码器 · [MoE](notes/moe.md) 混合专家 |
| 推理系统 | [FlashAttention](notes/flash.md) · [PagedAttention](notes/paged.md) · [Prefix Cache](notes/prefix.md) · [MFlashKV](notes/mflashkv.md) · [投机解码](notes/spec.md) · [DFlash / DFlash 2](notes/dflash.md) · [GGUFlash](notes/gguflash.md) · [P/D 分离](notes/pd.md) |
| 数值精度 | [量化（Quantization）](notes/quant.md) |
| 分布式 | [DP / TP / PP / EP / CP](notes/parallel.md) |

每篇文章带原始论文链接、技术图示、复杂度分析和适用边界。网站首页另有关键词搜索、分类筛选、速记模式及普通 MHA/GQA 的 KV Cache 显存估算器。

## 目录结构

- `dist/`：可独立部署的完整静态站点。
- `notes/`：Markdown 源稿，也可直接在 GitHub 阅读。
- `index.src.html`：速查首页源模板。
- `build_diagrams.py`：生成 SVG 示意图。
- `build_notes.py`：使用 Pandoc 生成 HTML、CSS 和原生 MathML 公式。
- `validate_site.py`：检查页面、图示、公式和内部链接。

## 本地预览

```sh
python3 -m http.server 8000 --directory dist
```

访问 [http://localhost:8000/](http://localhost:8000/)。网站没有服务端代码、数据库或第三方运行时依赖。

## 重新构建与检查

需要 Python 3 和 Pandoc（当前版本使用 Pandoc 3.1.11.1 生成）。

```sh
python3 build_diagrams.py
python3 build_notes.py
python3 validate_site.py
```

生成产物仍在 `dist/`。不需要 npm 依赖。

## 部署

- **GitHub Pages**：`gh-pages` 分支根目录存放 `dist/` 的静态产物；`main` 保留完整源码。
- **Cloudflare Pages**：关联 `main`，构建命令留空，输出目录 `dist`（也可直接上传该目录）。
- 任意静态 Web 服务器都可托管 `dist/`，所有站内路径均为相对路径。

## 内容编写规范

- 首次使用的缩写、变量、上下标均需定义；同一篇内保持符号含义一致。
- 注意力和矩阵相关公式先说明行/列向量约定，给出各输入、参数、中间结果及输出的形状，再解释运算。
- 复杂变换应逐步推导，并配一个可手算的例子；说明与真实模型配置的区别。
- 缓存、计算量、带宽及实际吞吐分开讨论，性能数字标明来源、适用条件和单位。
- SVG 图中文本采用字形兼容的符号（避免特殊上下标、组合字符），与正文公式一致。

## 许可与说明

站点代码和构建脚本采用 [MIT License](LICENSE)；原创技术讲解及图示采用 [CC BY 4.0](LICENSE-CONTENT.md)。

技术图示及算例用于解释概念，不是实测性能基准。具体模型和框架配置以各篇原始资料为准。
