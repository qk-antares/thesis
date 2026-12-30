# Thesis LLM Wiki Schema

本文档定义 `wiki/` 知识库的页面类型、命名约定、Frontmatter 规范、交叉链接规则以及 `index.md` / `log.md` 的维护契约。Agent 在执行 `wiki-ingest`、`wiki-query`（回写）或 `wiki-lint` 时必须严格遵守。

---

## 1. 页面分类与目录映射

| 目录 | 页面类型 (`type`) | 定位与职责 |
| :--- | :--- | :--- |
| `wiki/sources/` | `source` | 单篇外部文献、开题文档、格式规范的忠实编译卡片（重在“原文说了什么”）。 |
| `wiki/methods/` | `method` | 算法/模型机制与代码仓库深度剖析（架构、关键公式、伪代码/代码路径、超参、局限性）。 |
| `wiki/concepts/` | `concept` | 核心概念、问题形式化定义、评估指标与全局中英文术语/符号约定表。 |
| `wiki/own-work/` | `own-work` | 作者本人的研究点、创新设计、实验设置、数据集、主实验与消融证据账本。 |
| `wiki/syntheses/` | `synthesis` | 跨文献对比矩阵、研究现状分类树、技术演进脉络、以及 `wiki-query` 沉淀的高价值分析页。 |
| `wiki/style-guides/` | `style-guide` | 从学院规范与优秀范文中提炼的章节结构模板、写作套路、图表规范与排版要求。 |

> **设计原则**：将“单篇文献事实 (`sources/`)”、“方法与代码实现 (`methods/`)”与“个人研究证据 (`own-work/`)”解耦，避免撰写论文时把他人方法、代码细节与个人贡献混为一谈。

---

## 2. 文件命名规范

- 统一使用小写 `kebab-case.md`（英文/拼音短横线分隔，不使用空格或特殊字符）。
- 文献源页按[七个章节前缀类目](../raw/README.md#文献分类导航)存入 `wiki/sources/<类目>/`，与原文的 `raw/literature/pdfs/<类目>/` 及 `raw/literature/notes/<类目>/` 严格一一对应。
- 文献源页建议：`<first-author>-<year>-<short-keyword>.md`（如 `rossi-2020-tgn.md`）。
- 方法与代码剖析建议：`<method-or-repo-slug>.md`（如 `tgn-temporal-graph-network.md`）。
- 概念与符号页建议：`<concept-slug>.md`（如 `notation-conventions.md`、`temporal-link-prediction.md`）。
- 个人研究页建议：`rp<N>-<slug>.md` 或 `exp-<slug>.md`（如 `rp1-dynamic-citation-model.md`）。
- 综合综述页建议：`survey-<topic-slug>.md` 或 `cmp-<topic-slug>.md`（如 `survey-citation-recommendation.md`）。

---

## 3. YAML Frontmatter 标准

所有内容页顶部必须包含 YAML Frontmatter：

```yaml
---
title: 页面中文或双语标题
type: source | method | concept | own-work | synthesis | style-guide
status: draft | verified | needs-review | superseded
created: YYYY-MM-DD
updated: YYYY-MM-DD
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_arXiv_TGN.pdf
citekey: Author2024Keyword   # 仅 source/method 适用；无则省略
tags:
  - tag-one
  - tag-two
---
```

字段说明：
- `source`：必须精确指向 `raw/` 下的原始文件路径（或由多个 `wiki/` 页面综合而来时列出关键原始/内部来源）。
- `citekey`：与 `thesis/references.bib` 中的 BibTeX Key 保持严格一致。
- `status`：
  - `verified`：已核对原文/代码/实验日志；
  - `draft`：初步整理，尚需补充细节；
  - `needs-review`：发现与新材料存在冲突或指标口径待确认；
  - `superseded`：已被作者更新的研究设计或更正版取代（需在正文注明替代去向）。

---

## 4. 交叉链接规范

- 优先使用**标准相对 Markdown 链接**：`[TGN 方法剖析](methods/tgn-framework.md)`。
- 每篇 `sources/` 页面至少应链接到它涉及的 `methods/` 或 `concepts/`，以及相关的 `syntheses/`（如有）。
- 每篇 `own-work/` 页面必须反向链接到它所改进或对比的基线 `methods/` 与 `sources/`，形成“问题 → 现有工作缺陷 → 本文改进 → 实验验证”的闭环。

---

## 5. `wiki/index.md` 维护契约

- `wiki/index.md` 是整个知识库的内容导航索引，按上述 6 个目录分组。
- 每条索引占一行，格式：
  `- [页面标题](相对路径.md) — 一句话核心内容摘要（15~40字，含关键实体/年份/结论）`
- 每次新增、删除、重命名或实质性更新页面内容，必须同步维护 `wiki/index.md`。

---

## 6. `wiki/log.md` 追加契约

- `wiki/log.md` 是**只追加（Append-only）**的编年审计日志，禁止修改或删除已有记录。
- 每条记录必须以标准二级标题开头，便于 `grep` 与 `tail` 检索：

```markdown
## [YYYY-MM-DD] <ingest | query | lint | write | init> | <简短操作标题>
- **Inputs**: 涉及的 raw/ 文件或用户问题
- **Pages**: 新建或更新的 wiki/ 页面列表
- **Notes**: 核心结论、发现的冲突、待办或后续建议
```
