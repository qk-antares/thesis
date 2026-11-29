---
name: thesis-write
description: >-
  Draft sections and chapters of the CS master's thesis (such as introduction, related
  work, methodology, experiments, and conclusion) strictly grounded in wiki/ and
  thesis/profile.md. Use this skill when the user asks to write, outline, or draft any
  part of the thesis.
---

# Thesis Write Workflow

采用 **档案对齐 → 证据映射 → 大纲确认 → 忠实起草 → 引用核验** 的五步流程，确保每一段正文都锚定在已核验的 `wiki/` 证据之上。

## 第一步：加载上下文与样式约束

1. 阅读 `thesis/profile.md`（掌握论文题目、研究主线、核心研究点与章节定位）。
2. 阅读 `wiki/index.md`，定位相关页面：
   - 写**引言 / 研究现状**：重点阅读 `wiki/syntheses/` 与相关 `wiki/sources/`。
   - 写**相关技术 / 方法章节**：重点阅读 `wiki/methods/`、`wiki/concepts/notation-conventions.md` 与 `wiki/own-work/`。
   - 写**实验设计与分析**：重点阅读 `wiki/own-work/` 中的实验账本与基线 `wiki/methods/`。
3. 检查 `wiki/style-guides/`（若有学院规范或范文结构提炼，严格遵循其章法、字数与表达习惯）。
4. 按需参考 [references/chapter-blueprints.md](references/chapter-blueprints.md) 获取各章节论证结构蓝图。

## 第二步：输出大纲与证据映射（写前对齐）

在起草长篇章节（如完整引言、国内外研究现状或核心方法章）前，先向用户给出简明**段落大纲 + 证据映射表**（除非用户明确要求直接出稿）：
- 列出每一小节的核心论点、逻辑递进关系；
- 标明每个论点引用的 `wiki/` 页面与 `citekey`，以及需要用到的 `wiki/own-work/` 实验结论；
- 提前暴露证据缺口（如某篇关键基线未摄入、某组消融数据缺失），让用户决定先补材料还是保留占位。

## 第三步：忠实起草与保存

1. 将草稿写入 `thesis/drafts/<chapter-or-section>.md`（或用户指定路径）。
2. 遵循 `.agents/rules/thesis-academic-style.md`：
   - 学术中文表达严谨克制，禁用空洞套话与 AI 味排比；
   - 数学符号、术语缩写与 `wiki/concepts/notation-conventions.md` 保持一致；
   - 严禁编造任何文献年份、实验数值或对比结论；缺失项显式写 `[待补充引用: ...]` 或 `[待补充实验数据: ...]`；
   - 文中引用标记使用与 `thesis/references.bib` 一致的 Key（如 `\cite{Author2024Slug}` 或 `[@Author2024Slug]`，按用户模板约定）。

## 第四步：写后核验与日志记录

1. 自检草稿中出现的所有引用 Key 是否均存在于 `thesis/references.bib`，所有实验数字是否均能在 `wiki/own-work/` 找到对应来源。
2. 如产生了重要阶段性章稿，在 `wiki/log.md` 末尾追加 `## [YYYY-MM-DD] write | <章节名>`。
