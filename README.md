# 大模型优化技术速查

一个中文大模型优化技术知识库：涵盖 MHA、GQA/MQA、MLA、DSA、CSA/HCA、CSA2、CED、MoE、FlashAttention、PagedAttention、Prefix Cache、量化、投机解码、P/D 分离和分布式并行。

- 首页速查、分类筛选、关键词搜索和普通 MHA/GQA 的 KV Cache 估算器。
- 16 个图文详情页；各自有原理、公式、示例、权衡和原始资料。
- 25 张 SVG 图示；数学公式使用原生 MathML。
- 无服务端代码、数据库或第三方运行时依赖。

## 目录

- `dist/`：完整静态站点，可直接部署。
- `notes/`：Markdown 讲解稿。
- `index.src.html`：速查首页源模板。
- `build_diagrams.py`：生成 SVG 示意图。
- `build_notes.py`：使用 Pandoc 生成 HTML 及 CSS。

## 本地预览

```sh
python3 -m http.server 8000 --directory dist
```

打开 http://localhost:8000/。

## 重新构建

需要 Python 3 和 Pandoc。修改相应 Markdown 或图示脚本后，在仓库根目录执行：

```sh
python3 build_diagrams.py
python3 build_notes.py
```

生成产物仍在 `dist/`。当前版本不需要安装 npm 依赖。

## 部署（尚未启用）

- Cloudflare Pages：关联仓库，构建命令留空，输出目录 `dist`（或者直接上传该目录）。
- GitHub Pages：可使用 GitHub Actions 将已生成的 `dist/` 发布为静态站点，或将其内容放入配置的发布目录。
- 任意静态 Web 服务器都可托管 `dist/`。路径均为相对路径。

技术图示及算例用于解释概念，不是性能基准。模型及框架实际配置以各页原始资料为准。
