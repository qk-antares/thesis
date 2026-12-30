---
name: wiki-ingest
description: >-
  Ingest raw thesis materials (literature PDFs, thesis proposals, personal research
  papers/logs, guidelines, thesis templates, and method code repositories) from raw/
  into structured pages in wiki/, sync wiki/index.md, thesis/references.bib,
  thesis/profile.md, and append an entry to wiki/log.md. Use this skill whenever the
  user adds or points to new materials in raw/ or asks to read, organize, or extract
  papers, codebases, proposals, or experiment results into the knowledge base.
---

# Wiki Ingest Workflow

将 `raw/` 中的原始材料一次性编译为 `wiki/` 中可交叉引用、持续复用的结构化知识页。**严禁修改 `raw/` 下的任何原文件。**

## 第一步：确认待摄入目标与现有知识状态

1. 确定本次摄入的 `raw/` 文件或代码仓库路径。
2. 阅读 `wiki/index.md` 与 `wiki/schema.md`，了解已有页面、命名约定和当前概念/方法覆盖情况。
3. 如需确认页面模板，按需读取 [references/page-templates.md](references/page-templates.md)。

## 第二步：按材料类型提取与编译

### A. 参考文献 PDF / Markdown（`raw/literature/`）
按 `raw/README.md` 的七类章节前缀导航按首次出现位置选择所属主题。原始 PDF 与精读笔记分别存入对应的 `pdfs/<类目>/` 与 `notes/<类目>/`。
1. 若为 PDF，运行辅助脚本分段提取文本（避免大文件一次性撑爆上下文）：
   ```bash
   python3 .agents/skills/wiki-ingest/scripts/extract_pdf.py "raw/literature/pdfs/<类目>/<file>.pdf" --pages 1-6
   ```
   根据目录与章节页码继续读取实验、消融和结论页。
2. 在 `wiki/sources/<类目>/<first-author>-<year>-<slug>.md` 创建文献编译页：
   - 必须包含忠实摘要、研究动机/解决的痛点、核心方法、实验数据集与关键指标、原文明确承认的局限性、以及与本论文研究点的潜在关联。
3. 若该论文提出了后续会重点对比或借鉴的核心算法，在 `wiki/methods/<method-slug>.md` 建立或补充方法剖析页（双向链接至 `sources/`）。
4. 将核验过的真实引用元数据追加/更新至 `thesis/references.bib`（若缺少卷期/页码等字段，以 `% TODO` 标注，绝不猜测）。

### B. 开题报告与研究框架（`raw/proposal/`）
1. 读取或用 `extract_pdf.py` 提取开题材料。
2. 将原始文档拆解编译为 `wiki/sources/` 与 `wiki/own-work/`（如研究背景问题梳理、研究点一/二/三设计）。
3. 同步更新 `thesis/profile.md` 中的题目、核心科学问题、研究点映射与章节规划，并创建或更新 `wiki/concepts/notation-conventions.md` 固化符号表。

### C. 个人研究成果与实验记录（`raw/own-research/`）
1. 编译至 `wiki/own-work/`（如 `rp1-<slug>.md`、`exp-<dataset>.md`）。
2. **严格记录原始实验设置、超参、对比基线、主实验数值与消融结论**；未测项显式标注 `[待补充实验]`，不得外推。
3. 反向链接到其所对比或改进的 `wiki/methods/` 与 `wiki/sources/`。

### D. 研究方法或个人代码仓库（`raw/code/`）
1. **先用结构扫描器概览仓库**，再定向阅读核心源码：
   ```bash
   python3 .agents/skills/wiki-ingest/scripts/scan_repo.py "raw/code/<repo-name>"
   ```
2. 重点追踪并记录：入口脚本、数据预处理与特征构建、模型前向传播结构、损失函数与优化目标、关键超参默认配置、评估指标计算方式，以及代码实现与原论文描述之间的差异（若有）。
3. 编译至 `wiki/methods/<repo-or-method-slug>.md`（或若为本人实验代码，关联至 `wiki/own-work/`），写明 `raw/code/...` 中的精确文件路径。

### E. 学院规范与优秀范文（`raw/guidelines/`、`raw/templates/`）
1. 用 `extract_pdf.py` 提取目录、章节结构、字数/图表/公式/参考文献格式要求。
2. 提炼至 `wiki/style-guides/`，供 `thesis-write` 与 `thesis-polish` 复用，并同步补充 `thesis/profile.md` 中的格式约束。

## 第三步：跨页综合与同步收尾（必做）

1. **增量更新综合页**：若本次摄入改变了某个子领域的对比格局或补充了新基线，同步更新 `wiki/syntheses/` 中对应的综述或对比矩阵；若发现与既有页面存在口径矛盾，在受影响页面标注 `status: needs-review` 并记录冲突点。
2. **更新 `wiki/index.md`**：为所有新建或实质改写的页面更新索引条目与一句话摘要。
3. **追加 `wiki/log.md`**：在末尾追加标准 `## [YYYY-MM-DD] ingest | <标题>` 记录。
4. **向用户汇报**：简明列出本次编译的页面、提取出的关键联系或冲突，以及发现的缺失信息。
