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

## [2026-11-29] ingest | 摄入局部文献推荐与 GraphRAG 9 篇核心文献并评估研究点一方案
- **Inputs**: `raw/literature/2021_Scientometrics_SCR-NTR.pdf`、`2022_arXiv_HAtten.pdf`、`2024_ACL_SymTax.pdf`、`2024_LREC-COLING_ILCiteR.pdf`、`2024_NeurIPS_HippoRAG.pdf`、`2025_ICML_HippoRAG2.pdf`、`2025_EMNLP_CiteBART.pdf`、`2025_KDD_LitFM.pdf`、`2026_WWW_CiteRAG.pdf` 及 `paper-read-notes/*`、`graph-rag-notes/*`
- **Pages**: 新建 9 篇 `wiki/sources/`、5 篇 `wiki/methods/`、1 篇 `wiki/concepts/`（Transformer 架构）、1 篇 `wiki/syntheses/`（局部引文推荐五大范式）；更新 `wiki/own-work/rp1-local-citation-recommendation.md`、`thesis/references.bib`、`wiki/index.md`
- **Notes**: 完成研究点一“HAtten+LitFM 召回 → 引用意图引导 GraphRAG 扩充 → LLM 重排”构想的知识库沉淀与可行性评估，标记 5 项核心技术隐患（字段不对称与端到端反传显存、施引边方向与时间防泄露、轻量级意图排序替代在线 LLM、小模型生成标题门槛与序号选排、`ArSyTa/LitFM-CS` 基准适配）供用户决策。

## [2026-11-29] query | 研究点一 (/grill-me) 技术实现方案定稿为 CiteGRAG
- **Inputs**: 用户 6 轮决策确认（`LitFM-CS`/`ArSyTa` 子集与单卡 24G–48G LoRA 算力、冻结 `SciBERT`/`SPECTER2` 离线字段向量 + 可训字段 `Document Encoder`、`LitFM` 图召回、出边+时间受限入边/共引 1~2 跳扩展、`SciCite` 3 类软意图分布、Top-20 证据增强 `Qwen2.5-7B`/`Qwen3-8B` Listwise 编号重排、模板五节紧凑结构）
- **Pages**: 更新 `wiki/own-work/rp1-local-citation-recommendation.md`（升为 `verified`）、`wiki/concepts/notation-conventions.md`（补全第 3 章无冲突数学符号表）、`thesis/profile.md`、`wiki/index.md`
- **Notes**: 研究点一技术路线已与第 3 章结构模板和第 4 章时序图符号完全对齐，下一步可直接启动第 1 章/第 3 章写作或研究点一代码实现。

## [2026-11-29] ingest | 摄入两份摘要标注模板与摘要草稿并整理摘要写作规范
- **Inputs**: `raw/templates/abstract-templates/abstract_template_blockchain.jpg`、`raw/templates/abstract-templates/abstract_template_medical_mri.jpg`、`raw/proposal/摘要草稿.md`
- **Pages**: 新建 `wiki/style-guides/abstract-writing-template.md`；更新 `wiki/index.md`
- **Notes**: 提炼出“总起 5 槽位 + 研究点(1)(2) 6 槽位 + 系统(3) 5 槽位”的摘要写作模板，并将按用户反馈意见完善正式摘要写入 `thesis/drafts/`。

## [2026-11-29] write | 起草并完善中英文摘要（`thesis/drafts/00_abstract.md`）
- **Inputs**: `wiki/style-guides/abstract-writing-template.md`、`wiki/style-guides/csu-cs-thesis-structure-guide.md`、`wiki/own-work/rp1-local-citation-recommendation.md`、`wiki/own-work/rp2-temporal-citation-link-prediction.md`、`wiki/own-work/rp3-citation-recommendation-system.md`、`raw/proposal/摘要草稿.md`
- **Pages**: 新建 `thesis/drafts/00_abstract.md`；补充 `wiki/style-guides/abstract-writing-template.md` 溯源及 `csu-cs-thesis-structure-guide.md` 交叉链接
- **Notes**: 按用户反馈重点重写了总起段【研究思路对策】、补全研究点一 `CiteGRAG` 六槽位贡献、精炼研究点二学术表达与防信息泄露描述，扩充至 6 个规范关键词并给出备选方案；未运行实验的数值保留 `[待补充...]` 占位符。

## [2026-11-30] write | 重构研究点一、二组织架构并同步更新知识库与正式摘要
- **Inputs**: 用户重构决策（第 3 章改为“文本+时序门控融合文献表示学习”，第 4 章改为“基于第 3 章表示与单/多意图 GraphRAG 的统一局部/全局文献推荐”，第 4 章召回不再重复做 LitFM 邻域均值聚合，全局模式显式构造多意图向量）
- **Pages**: 新建 `wiki/own-work/rp1-paper-representation-learning.md`、`wiki/own-work/rp2-intent-guided-paper-recommendation.md`（替代旧命名文件）；更新 `wiki/own-work/rp3-citation-recommendation-system.md`、`wiki/concepts/academic-paper-recommendation.md`、`wiki/concepts/notation-conventions.md`、`wiki/methods/*`、`wiki/sources/*`、`wiki/syntheses/*`、`wiki/index.md`、`thesis/profile.md`、`thesis/drafts/00_abstract.md`
- **Notes**: 完成全库因果递进对齐（表示学习 → 意图推荐 → 原型系统），并同步重写中英文摘要草稿。

## [2026-11-30] write | 敲定方法命名并精简润色论文摘要（`thesis/drafts/00_abstract.md`）
- **Inputs**: 用户确认的两个研究点名称（“时序网络增强的文献表示学习方法”、“引用意图引导的学术文献推荐模型”）、摘要第一段修改版、`raw/proposal/摘要草稿.md` 及三篇模板篇幅基准
- **Pages**: 更新 `thesis/drafts/00_abstract.md`、`thesis/profile.md`、`wiki/own-work/rp1-paper-representation-learning.md`、`wiki/own-work/rp2-intent-guided-paper-recommendation.md`、`wiki/index.md`
- **Notes**: 对齐总起段与 3 项主要贡献的简明表达，控制篇幅贴合实验室模板区间。
