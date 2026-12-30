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

## [2026-11-30] lint | 对照当前技术路线与摘要的全工作区一致性检查
- **Inputs**: 当前 `thesis/drafts/00_abstract.md`、`thesis/profile.md`、32 篇 Wiki 内容页、工作区规则与技能；交叉核对 13 轮历史交互、Git 版本与相关原始材料。
- **Pages**: 本次仅追加本审计记录；未修改摘要、知识页正文、Frontmatter、索引或原始材料。没有新增或重命名内容页，索引导航集合不变。
- **Notes**: 确定性检查扫描 32 篇内容页、144 项原始资源与 22 条 BibTeX，报告 0 项结构问题。语义检查发现：方法/文献关联段落及索引仍有旧研究点分工；HAtten 适配建议与冻结编码器决策不符；重排模型选型、局部上下文可选性、下游任务暂定状态及术语未完全同步；系统全局推荐仍沿用链接概率排序表述。待核验项包括伪查询重建目标及维度、BPR 负样本记号、历史快照时点、Raw Message Store 训练步骤与推理状态更新/参数再训练的边界。门控冷启动收益与“0% 标题幻觉”等表述应区分设计预期、输出约束和实验结论；另有状态标记、统计口径及维护元数据问题。按用户本次检查范围仅报告，未裁决或修改技术事实；详细位置与建议见本轮检查回复。原始材料、历史日志中的旧设计和摘要有意省略的实现细节不按路线冲突处理。

## [2026-11-30] lint | 按用户指定范围修复研究点归属与英文摘要共 14 项不一致
- **Inputs**: 用户明确列出的 14 项修复要求；当前 `thesis/profile.md`、研究点一/二档案与中文摘要。
- **Pages**: 更新系统档案中的两种推荐模式对接说明、两篇综合页、开题资料编译页、LitFM/SymTax 方法页、ILCiteR/HippoRAG/HippoRAG 2/LitFM/CiteRAG/CiteBART 文献页、`wiki/index.md` 及英文摘要研究点一的问题描述；同步所改内容页的 `updated` 日期。
- **Notes**: 第 3 章对应文献表示学习，第 4 章统一局部与全局推荐；TGN 综合页按现有表示学习档案更新定位与比较表，LitFM 方法页明确原方法与本文借鉴边界。原始材料及已有历史日志保持原样。用户明确暂不处理上一轮“已经确定的路线，还有以下几处未同步或表达不准确”项下的问题，技术方案的不规范细节也暂时搁置；本次未修改研究点一/二技术档案、系统其余技术描述或中文摘要。
- **Validation**: `lint_wiki.py` 检查 32 篇内容页、144 项原始资源和 22 条 BibTeX，确定性问题为 0；`git diff --check` 通过。范围核对确认本轮仅涉及指定修复及索引/日志维护，中文摘要、研究点一/二技术档案、文献对照矩阵中的外部方法信息与既有日志均保持原样。

## [2026-11-30] write | 草拟全论文六章目录初稿（`thesis/drafts/00_toc.md`）
- **Inputs**: `wiki/style-guides/csu-cs-thesis-structure-guide.md`、`wiki/style-guides/tpl-*-2025-structure.md`、`thesis/profile.md`、`wiki/own-work/rp1-paper-representation-learning.md`、`wiki/own-work/rp2-intent-guided-paper-recommendation.md`、`wiki/own-work/rp3-citation-recommendation-system.md`
- **Pages**: 新建 `thesis/drafts/00_toc.md`
- **Notes**: 参照实验室三篇范文完成 6 章结构目录初稿（页码留空），并列出第 1.2 节、第 2 章子节深度、第 4.4 节实验拆分及第 5.4 节/文末项等 4 处结构待确认项。

## [2026-11-30] ingest | 摄入历史开题版《国内外研究现状》并同步目录已确认项
- **Inputs**: `raw/proposal/国内外研究现状.md`、用户确认的目录 `4.4` 与 `5.4` 意见
- **Pages**: 更新 `wiki/sources/proposal-background-and-survey.md`、`thesis/drafts/00_toc.md`
- **Notes**: 记录旧稿“文献内容/协同过滤/学术网络”三分法及其中已过时的 `GSID` 口径冲突（`superseded`）；`4.4` 已调整为与 `3.4` 完全对称的 4 小节，待用户最终拍板 `1.2` 与第 2 章拆分方案。

## [2026-11-30] write | 定稿全论文六章目录（`thesis/drafts/00_toc.md`）
- **Inputs**: 用户对 `1.2`（新三节）、第 2 章（3+1 含三级子标题均衡结构）、`4.4`（与 `3.4` 对称）与 `5.4`/文末项的最终确认
- **Pages**: 更新 `thesis/drafts/00_toc.md`、`thesis/profile.md`
- **Notes**: 完整六章目录已全部锁定（页码留空），可直接用于第 1 章绪论起草与后续各章展开。

## [2026-11-30] write | 起草 1.1 研究背景与意义

- **Inputs**：目录定稿提交 `2c0f930`、中文摘要、开题《研究背景》、实验室结构指南与三篇模板的 1.1 正文。政策核对《国务院公报》2025 年第 25 号，论文产出数字核对美国国家科学委员会《2026 年科学与工程指标》图 29。
- **Pages**：新建 [1.1 研究背景与意义](../thesis/drafts/01_01_research_background_and_significance.md)，同步 [参考文献库](../thesis/references.bib) 中的政策出处与统计报告条目。
- **Notes**：以写作中的全局调研和局部引证需求引出时序文献表示与引用意图。去掉小节标题并去除首尾空白后按字符串计数，草稿为 1813 个字符，三篇模板为 1431、1948、2026 个字符（最后一篇含表格）。

## [2026-11-30] ingest | 为第 1.2 节归档 23 篇补充文献

- **Inputs**：从会议论文集、ACL Anthology、作者高校主页及 arXiv 取得的 23 篇 PDF，涉及引文推荐、学术网络表示、文献检索及引文归属评测。
- **Pages**：PDF 归档至 `raw/literature/`，对应中文笔记收录于 `wiki/sources/`，同步索引及参考文献库。[文献对照表](syntheses/survey-paper-recommendation-evidence.md)按正文引文顺序关联 23 篇新增和 11 篇原有文献的 PDF、笔记与实验用途。HAtten 补录 ECIR 2022 正式发表信息。
- **Notes**：优先选用国际高水平会议论文，保留 SDP 研讨会的 MDCR 作为候选池构造及跨领域评测的直接依据。新文献与原库查重后归档，原库 PDF 保留原版本。

## [2026-11-30] write | 起草 1.2 国内外研究现状

- **Inputs**：定稿目录、开题版研究现状、实验室结构指南、三篇模板的 1.2 及本节引用的 34 篇原文。
- **Pages**：[1.2 国内外研究现状](../thesis/drafts/01_02_related_work.md)。
- **Notes**：按文献内容、学术网络与大语言模型三类方法展开，比较查询粒度、引文监督、推理时可用信息及评测范围。去除 1.2 标题和首尾空白后，Markdown 正文长 4,683 个字符；引文键替换为本节顺序编号后为 4,150 个字符。模板同节分别为 4,121、4,176、4,713 个字符，独立引文分别为 37、35、33 篇。

## [2026-12-01] write | 起草 1.3 研究思路与研究内容、1.4 论文组织架构

- 依据定稿目录、中文摘要和三个研究点档案撰写 [1.3 研究思路与研究内容](../thesis/drafts/01_03_research_approach_and_content.md) 和 [1.4 论文组织架构](../thesis/drafts/01_04_thesis_organization.md)。前者从引用用途切入，说明文献表示、候选推荐与系统应用的衔接，后者按定稿的六章分别交代内容。
- 排除本节标题、图片标记、独立图注、章间分隔线及首尾空白，保留段间换行。两节正文分别为 1,090 和 935 个字符，三篇模板对应范围分别为 973–1,409 和 685–1,003 个字符。

## [2026-12-01] ingest | 预训练与大语言模型技术原始文献

- 从 ACL Anthology 与 NeurIPS 论文集取得 7 篇正式论文，其中 4 篇发表于 2024–2026 年。已将 [PDF](../raw/literature/pretrain-llm-pdf/) 与[中文文献笔记](sources/pretrain-llm/)逐篇对应，并更新知识库索引和参考文献库。两会均列入 [CCF 人工智能类会议 A 类目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)。
- 笔记记录方法、评测条件、原文表格位置及适用范围。Transformer 的翻译分数依原文表 2，ModernBERT 的作者依 PDF 首页署名。

## [2026-12-01] write | 起草 2.1 预训练与大语言模型技术

- [正文](../thesis/drafts/02_01_pretraining_and_large_language_models.md)按定稿目录说明 Transformer、领域预训练及大语言模型与参数高效微调，含 5 个编号公式和 1 幅自绘掩码示意图。
- 取各模板 Markdown 正文从 2.1 节标题后至 2.2 节标题前，去除首尾空白，保留三级标题、公式、图片标记和段间换行。《融合时空特征的学术知识图谱实体对齐方法》为 3,230 字符、7 篇独立引文，《用户特征增强的时空学术信息个性化推荐方法》为 973 字符、6 篇，《学术网络中时序超图的关联推理》为 7,165 字符、0 处显式编号引文。将区间引文展开后去重。
- 草稿 Markdown 正文 3,551 字符，引用键按本节首次出现的次序还原为编号后 3,421 字符，独立引文 7 篇。以内容最接近的实体对齐模板为主要参照。

## [2026-12-01] ingest | 图表示学习方法的文献与原文依据

- 将 8 篇正文引文的 [PDF](../raw/literature/gnn-pdf/) 与[中文文献笔记](sources/gnn/)逐篇对应，同步索引和 BibTeX。其中 5 篇发表于 2024–2026 年。HGT 复用已有 WWW 引用键和作者公开版 PDF，其余 7 篇为新归档的会议或期刊论文集全文。
- 时序记忆部分对照了 [TGN 原作笔记](sources/gnn/rossi-2020-tgn.md) 与 [TGL 的 PVLDB 正式复现](sources/gnn/zhou-2022-tgl.md)。正文注明 TGN 的作者，编号引文指向 TGL 对消息、记忆、采样与预测顺序的说明。TGN 的研讨会版本未计入本节 8 篇正式引文。

## [2026-12-01] write | 起草 2.2 图表示学习方法

- [正文](../thesis/drafts/02_02_graph_representation_learning.md)按定稿目录介绍静态图神经网络、异构图表示学习和时序图神经网络。式（2-6）至（2-9）承接上一节，图 2-2 以三条引文事件说明历史可见范围。
- 比较各模板从 2.2 标题后至 2.3 标题前的 Markdown 字符串，去除首尾空白，保留公式、三级标题、图片标记和换行。三篇模板中，《学术网络中时序超图的关联推理》为 2,620 字符、0 处显式编号引文，《用户特征增强的时空学术信息个性化推荐方法》为 3,698 字符、8 篇独立引文，《融合时空特征的学术知识图谱实体对齐方法》为 4,041 字符、16 篇独立引文。区间引文展开去重。
- 草稿保留引用键为 3,897 字符，将引用键按首次出现顺序换成本节编号后为 3,776 字符，8 篇独立引文。以模板中位数为参照，长度相差 78 字符。

## [2026-12-01] ingest | 检索增强生成的论文与原文依据

- [7 篇论文全文](../raw/literature/rag-pdf/)和[7 篇中文文献笔记](sources/rag/)已逐篇对应。RAG 与 DPR 提供生成概率、内积检索和对比训练的原始定义，其余 5 篇为 2024–2026 年发表于 NeurIPS、ACL、ICML、EMNLP 的研究。
- HippoRAG 2 复用已有的 ICML 正式版全文和 BibTeX 键，专题笔记定位到段落节点、种子分布和表 3 的检索实验。其余 6 篇新增 BibTeX 条目，7 篇均已编入[知识库索引](index.md)。

## [2026-12-01] write | 起草 2.3 检索增强生成

- [正文](../thesis/drafts/02_03_retrieval_augmented_generation.md)按定稿目录介绍向量检索增强生成与图检索增强生成。式（2-10）至式（2-14）说明内积召回、检索损失、序列生成概率、个性化 PageRank 和连通子图的选择。图 2-3 用两条具有不同施引语境的引用边说明查找方法原作的过程。
- 各模板取 2.3 标题后至 2.4 标题前的 Markdown 字符串并去除首尾空白，保留内部标题、公式、图片标记与换行。《学术网络中时序超图的关联推理》为 1,790 字符、0 处显式编号引文，《用户特征增强的时空学术信息个性化推荐方法》为 3,743 字符、7 篇独立引文，《融合时空特征的学术知识图谱实体对齐方法》为 6,191 字符、13 篇独立引文。区间引文展开后去重。
- 草稿正文为 3,891 个字符。按首次出现的次序将引用键换为数字编号后为 3,771 个字符，比三篇模板的中位数多 28 个字符。独立引文 7 篇。

## [2026-12-01] write | 绘制第 3 章架构示意图并起草 3.1 至 3.3 节（`thesis/drafts/03_chapter3.md`）

- **Inputs**：定稿目录 [00_toc.md](../thesis/drafts/00_toc.md)、[rp1-paper-representation-learning.md](own-work/rp1-paper-representation-learning.md)、[notation-conventions.md](concepts/notation-conventions.md)、[csu-cs-thesis-structure-guide.md](style-guides/csu-cs-thesis-structure-guide.md)、[references.bib](../thesis/references.bib) 与三篇毕业论文模板。
- **Pages**：新建第 3 章草稿 [03_chapter3.md](../thesis/drafts/03_chapter3.md)（含章前导读、`3.1 研究动机`、`3.2 问题描述与模型架构`、`3.3 时序网络增强的文献表示学习`）；新建 3 组原生图源文件与 2x PNG 导出图（`thesis/drafts/figures/fig_3_1_tnpr_architecture.drawio{.png}`、`fig_3_2_hierarchical_text_encoder.drawio{.png}`、`fig_3_3_temporal_citation_network.drawio{.png}`）；更新 [notation-conventions.md](concepts/notation-conventions.md) 中 $\phi(\Delta t)$ 维度定义与 GRU 门控避冲突记号说明。
- **Notes**：草稿 Markdown 总长 15,902 字符（去空白 14,808 字符，汉字 4,871 字），包含 3 幅结构/流程图、表 3-1 符号汇总、定义 3.1–3.2、18 个编号公式（`3-1` 至 `3-18`）与 14 条核验引文键。三篇模板对应 `3.1~3.3` 汉字数分别为 3,788、4,468 与 6,061 字，草稿汉字篇幅位于高标准区间；三幅示意图均已通过 `drawio` CLI 导出并在视觉核验后修正连线交叉与容器标题换行问题。

## [2026-12-01] lint | 按第 1.2 节与第 2 章统一文献归档

- [原始资料导航](../raw/README.md#文献分类导航)和[文献索引](index.md)使用同一套七类目录。归档包含 54 份独立 PDF、12 篇原始笔记、3 份原阅读索引和 57 篇 Wiki 编译页。两组原文副本（HGT、HippoRAG 2）经 SHA-256 核对一致，各自的两篇编译页保留并互链。
- 已更新 Markdown 链接、Wiki 来源字段、BibTeX 中的原文路径，以及 Agent 的摄入示例。早期日志的纯文本路径记录当时的投入位置。相应批次可从[时序图精读索引](../raw/literature/other-notes/temporal-graph-index.md)、[引文推荐精读索引](../raw/literature/other-notes/citation-recommendation-index.md)和[HippoRAG 系列精读索引](../raw/literature/rag-notes/INDEX.md)查阅现址。
- 已逐项比对 PDF 哈希、原始笔记正文及三份批次索引的表格内容。为第 2 章的专题笔记补入相关文献导航。体检覆盖 78 篇 Wiki 内容页、188 项原始资料、66 个 BibTeX 条目，未发现断链、缺失来源、漏索引页面、孤页或缺失引文键。

## [2026-12-01] write | 绘制第 4 章架构与图扩充示意图并起草 4.1 至 4.3 节（`thesis/drafts/04_chapter4.md`）

- **Inputs**：定稿目录 [00_toc.md](../thesis/drafts/00_toc.md)、[rp2-intent-guided-paper-recommendation.md](own-work/rp2-intent-guided-paper-recommendation.md)、[notation-conventions.md](concepts/notation-conventions.md)、[csu-cs-thesis-structure-guide.md](style-guides/csu-cs-thesis-structure-guide.md)、[references.bib](../thesis/references.bib) 与三篇毕业论文模板。
- **Pages**：新建第 4 章草稿 [04_chapter4.md](../thesis/drafts/04_chapter4.md)（含章前导读、`4.1 研究动机`、`4.2 问题描述与模型架构`、`4.3 引用意图引导的学术文献推荐`）；新建 2 组原生图源文件与 2x PNG 导出图（`thesis/drafts/figures/fig_4_1_igpr_architecture.drawio{.png}`、`fig_4_2_intent_graph_expansion.drawio{.png}`）；更新 [notation-conventions.md](concepts/notation-conventions.md)（补充 `IGPR` 阶段二/三符号并将状态更新为 `verified`）及 [index.md](index.md)。
- **Notes**：确定第 4 章模型简称为 `IGPR`（Intent-Guided Paper Recommendation）；三篇模板对应实验前方法小节汉字数分别为 2,905、4,100 与 5,371 字，本文草稿与第 3 章保持一致细节深度与体例；两幅示意图均已通过 `drawio` CLI 导出并在视觉核验后修正图 4-2 连线通道与索引框换行问题。

## [2026-12-02] write | 起草 2.4 本章小结

- [2.4 本章小结](../thesis/drafts/02_04_chapter_summary.md)用一个自然段概括 2.1 至 2.3，并说明这些技术如何用于文献表示学习、候选检索和重排。
- 去除节标题、章间分隔线和首尾空白后，三篇模板同节正文分别为 97、154、286 个字符，均为单段。本节正文为 149 个字符。

## [2026-12-02] polish | 修订 1.1 研究背景与意义的图文与引文

- [1.1 草稿](../thesis/drafts/01_01_research_background_and_significance.md)新增两幅图。图 1-1 裁自[美国国家科学委员会图 29 原图](../raw/literature/other-figures/nsbsep20261-fig029.png)，保留全部图线、坐标轴与图例，数据与官网配套表核对。图 1-2 合并[开题材料](../raw/proposal/研究现状.md)的局部与全局推荐子图。
- 以唯一文献计，1.1 从 4 项增至 12 项。时序超图、用户特征推荐、实体对齐三篇模板的 1.1 分别为 9、10、14 项，文末参考文献分别为 69、78、92 项。草稿全文已引用 61 项，文献库共 66 项。

## [2026-12-28] write | 调整研究点二标题为“意图感知图检索增强的文献推荐模型”并全库同步
- **Inputs**: 导师对原研究点二标题（“引用意图引导的学术文献推荐模型”）未显式体现图结构机制的修改意见及用户最终确认的新标题
- **Pages**: 更新 `thesis/drafts/00_abstract.md`、`thesis/drafts/00_toc.md`、`thesis/profile.md`、`wiki/own-work/rp2-intent-guided-paper-recommendation.md`、`wiki/own-work/rp1-paper-representation-learning.md`、`wiki/own-work/rp3-citation-recommendation-system.md`、`wiki/methods/citerag-multi-level-rag.md`、`wiki/methods/hatten-prefetcher.md`、`wiki/methods/hipporag-ppr-memory.md`、`wiki/methods/litfm-graph-retriever.md`、`wiki/methods/symtax-pipeline.md`、`wiki/syntheses/local-citation-recommendation-paradigms.md`、`wiki/syntheses/tgn-to-citation-recommendation-evolution.md`、`wiki/index.md`
- **Notes**: 统一将研究点二标题与第 4 章相关表述调整为“意图感知图检索增强的文献推荐模型”，同步更新中英文摘要、目录（`第 4 章`、`4.3`、`4.3.2`）、论文总档案及全库交叉引用表述，并保留原文件 slug（`rp2-intent-guided-paper-recommendation.md`）以确保历史链接稳定。

## [2026-12-30] write | 调换第 2 章 2.1/2.2 节顺序并重构 `raw/literature/` 与 `wiki/sources/` 目录

- **Inputs**：用户指令（调换 `2.1`/`2.2`、按 `pdfs/` + `notes/` 与章节前缀重构 `raw/literature/` 和 `wiki/sources/`、以 `/home/debian/workspace/codex/paper_read/papers/` 为准补充/覆盖精读笔记并摄入 `2025_arXiv_SciRGC`、合并重复编译页）。
- **Pages**：
  - 任务一：对调 [02_01_graph_representation_learning.md](../thesis/drafts/02_01_graph_representation_learning.md)（式 `2-1`–`2-4`、图 `2-1`）与 [02_02_pretraining_and_large_language_models.md](../thesis/drafts/02_02_pretraining_and_large_language_models.md)（式 `2-5`–`2-9`、图 `2-2`）及对应图片文件名；同步更新 [00_toc.md](../thesis/drafts/00_toc.md)、[01_04_thesis_organization.md](../thesis/drafts/01_04_thesis_organization.md) 与 [profile.md](../thesis/profile.md)。
  - 任务二：重构 `raw/literature/{pdfs,notes}/{01_02_01-content-based-rec,01_02_02-network-based-rec,01_02_03-llm-based-rec,02_01-gnn,02_02-pretrain-llm,02_03-rag,other}/`，共归档 55 篇 PDF（新增 `2025_arXiv_SciRGC.pdf`）与 54 份 Markdown（44 份外部笔记覆盖/补全，保留 6 份工作区独有论文笔记与 4 份索引/专题笔记）；同步将 `wiki/sources/` 目录重命名并按首次出现位置归档，合并 `Hu2020HGT` 与 `JimenezGutierrez2025HippoRAG2` 重复页，新增 [li-2025-scirgc.md](sources/other/li-2025-scirgc.md) 及 BibTeX 条目 `Li2025SciRGC`；同步更新 [index.md](index.md)、[schema.md](schema.md)、[raw/README.md](../raw/README.md) 与 `wiki-ingest` 技能规范。
- **Notes**：正文第 1.2 与第 2 章共引用 54 篇不重复文献，54 篇 PDF 100% 归位且 0 错位、0 重复；其中 5 篇（`TGAT`、`LitSearch`、`GraphSAGE`、`TGL`、`Transformer`）在两边笔记目录中均暂无精读笔记。
