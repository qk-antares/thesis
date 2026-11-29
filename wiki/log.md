# Thesis Wiki Audit Log

> 本文件为只追加（Append-only）审计日志。禁止删改历史条目。
> 格式约定：`## [YYYY-MM-DD] <ingest | query | lint | write | init> | <标题>`

## [2026-11-28] init | 初始化计算机硕士毕业论文 LLM Wiki 工作区
- **Inputs**: Antigravity 工作区规范与 Karpathy LLM Wiki 架构设计
- **Pages**: 创建 `GEMINI.md`、`README.md`、`.agents/rules/`、`.agents/skills/`、`raw/`、`wiki/schema.md`、`wiki/index.md`、`wiki/log.md`、`thesis/profile.md`、`thesis/references.bib`
- **Notes**: 完成三层架构（`raw/` 只读、`wiki/` 编译层、`thesis/` 产出层）与五项核心技能初始化，待用户投入开题报告、个人研究成果、参考文献与代码仓库后开始首次 `wiki-ingest`。

## [2026-11-28] ingest | 摄入三篇往届硕士毕业论文结构模板
- **Inputs**: `raw/templates/用户特征增强的时空学术信息个性化推荐方法.md`、`raw/templates/融合时空特征的学术知识图谱实体对齐方法.md`、`raw/templates/学术网络中时序超图的关联推理.md`（含各自 `_assets` 静态资源目录）
- **Pages**: 新建 `wiki/style-guides/tpl-zhao-2025-structure.md`、`wiki/style-guides/tpl-liu-2025-structure.md`、`wiki/style-guides/tpl-ji-2025-structure.md`、`wiki/style-guides/csu-cs-thesis-structure-guide.md`；更新 `wiki/index.md`
- **Notes**: 按用户要求剥离原文具体领域概念与方法内容，仅抽取结构框架、章节层级、篇幅/图表配比及学术修辞衔接范式；三篇模板均采用高度统一的六章结构（绪论 → 相关理论 → 方法一 → 方法二 → 原型系统 → 总结与展望）。

## [2026-11-28] ingest | 摄入论文全局定位、开题参考资料及 TGN 两篇核心文献与精读笔记
- **Inputs**: `raw/proposal/研究背景.md`、`raw/proposal/研究现状.md`、`raw/proposal/研究点二：时序图增强的引文链接预测模型.md`、`raw/proposal/基于引文网络的学术文献个性化推荐系统.md`、`raw/literature/2020_arXiv_TGN.pdf`、`raw/literature/2024_SDU-AAAI_TGN-TRec.pdf`、`raw/literature/tgn-notes/*`
- **Pages**: 新建 `wiki/sources/rossi-2020-tgn.md`、`wiki/sources/shen-2024-tgn-trec.md`、`wiki/sources/proposal-background-and-survey.md`、`wiki/methods/tgn-framework.md`、`wiki/methods/tgn-trec.md`、`wiki/concepts/academic-paper-recommendation.md`、`wiki/concepts/notation-conventions.md`、`wiki/own-work/rp1-local-citation-recommendation.md`、`wiki/own-work/rp2-temporal-citation-link-prediction.md`、`wiki/own-work/rp3-citation-recommendation-system.md`、`wiki/syntheses/tgn-to-citation-recommendation-evolution.md`；更新 `thesis/profile.md`、`thesis/references.bib`、`wiki/index.md`
- **Notes**: 确立全局题目《图结构增强的学术文献推荐方法》及“局部推荐（第 3 章）+ 全局时序图推荐（第 4 章）+ 原型系统（第 5 章）”主线；识别出研究点二与 `TGN-TRec (2024)` 的关键差异化打磨点、时间编码 $\phi(t)$ 维度表述冲突（`needs-review`）以及防信息泄漏更新顺序中的梯度链路核验需求。
