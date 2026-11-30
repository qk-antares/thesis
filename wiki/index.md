# Thesis Wiki Index

> 本文件是知识库的全局内容目录。检索知识库时请先阅读本文件定位目标页面，再按需打开具体条目。
> 页面维护规范见 [schema.md](schema.md)，操作历史见 [log.md](log.md)。

## 1. 文献与原始资料 (`sources/`)

- [Rossi et al. (2020) TGN: 用于动态图深度学习的时序图网络](sources/rossi-2020-tgn.md) — 提出基于节点记忆、Raw Message Store 延迟更新与 1 层时间图注意力的通用 CTDG 框架（`Rossi2020TGN`）。
- [Shen et al. (2024) TGN-TRec: 基于时序图神经网络的动态引文网络论文推荐](sources/shen-2024-tgn-trec.md) — 将 TGN 迁移至 31 万篇 PaperWithCode 动态引文网络，结合 SciBERT 初始化与 Graph Transformer 实现全局推荐（`Shen2024TGNTRec`）。
- [Qiu et al. (2021) SCR-NTR: 融合网络与文本表示的科学引文推荐模型](sources/qiu-2021-scr-ntr.md) — 早期 `HeGAN` 异质网与 `BERT` 摘要拼接融合及 RF 链接预测模型（`Qiu2021SCRNTR`）。
- [Gu et al. (2022) HAtten: 层级注意力文本编码器与 SciBERT 重排局部引文推荐](sources/gu-2022-hatten.md) — 提出 `HAtten` 轻量化层级编码器双塔高速预取 + `SciBERT` 精排范式及 320 万上下文数据集（`Gu2022HAtten`）。
- [Goyal et al. (2024) SymTax: 共生关系扩充与双曲分类融合的局部引文推荐](sources/goyal-2024-symtax.md) — 提出预取-1跳出度共生扩充-双曲分类重排三阶段架构及 827 万 `ArSyTa` 数据集（`Goyal2024SymTax`）。
- [Ghosh Roy & Han (2024) ILCiteR: 基于证据的可解释零训练局部引文推荐](sources/ghosh-roy-2024-ilciter.md) — 构建 21 万历史施引原句证据库，按 Query 长度条件集成词法与 `SciBERT` 排序（`GhoshRoy2024ILCiteR`）。
- [Jiménez Gutiérrez et al. (2024) HippoRAG: 受海马体启发的大模型长期记忆 GraphRAG 框架](sources/jimenez-gutierrez-2024-hipporag.md) — 结合 OpenIE 开放 KG、同义边与 PPR 实现单步多跳联想检索，指出无关系语义 PPR 占错因 24%（`JimenezGutierrez2024HippoRAG`）。
- [Jiménez Gutiérrez et al. (2025) HippoRAG 2: 融合段落节点与识别记忆的非参数持续学习](sources/jimenez-gutierrez-2025-hipporag2.md) — 引入段落节点与 Query-to-Triple 匹配及识别记忆过滤，全面修复初代基础 QA 退化（`JimenezGutierrez2025HippoRAG2`）。
- [Çelik & Tekir (2025) CiteBART: 基于生成式预训练的端到端局部引文推荐](sources/celik-2025-citebart.md) — 对 `BART-base` 做作者-年份引文跨度掩码持续预训练，端到端生成局部推荐（`Celik2025CiteBART`）。
- [Zhang et al. (2025) LitFM: 面向引文图的检索增强结构感知文献基座模型](sources/zhang-2025-litfm.md) — 提出带伪查询重建与多样性重排的自监督图检索器及 5 任务 LoRA 微调文献基座（`Zhang2025LitFM`）。
- [Zheng et al. (2026) CiteRAG: 面向学术引文预测的多层级 RAG 基准与框架](sources/zheng-2026-citerag.md) — 提出 55 万篇三层级 CS 语料、位置级 `PACA@k` 与检索增强 `CitationRetriever-8B / Generator-30B`（`Zheng2026CiteRAG`）。
- [开题资料编译：研究背景与国内外研究现状基线](sources/proposal-background-and-survey.md) — 梳理开题背景、信息过载痛点、局部/全局推荐分类及 `[1]`–`[12]` 初始参考文献清单。

## 2. 方法与代码剖析 (`methods/`)

- [TGN 连续时间动态图通用架构剖析](methods/tgn-framework.md) — 详解 TGN 五大组件、防信息泄漏 Raw Message Store 机制与消融超参规律。
- [TGN-TRec 动态引文网络论文推荐模型剖析](methods/tgn-trec.md) — 详解 TGN-TRec 的 SciBERT 初始化、自学习消息模块、TransConv 卷积与已知局限。
- [HAtten 层级注意力预取与 SciBERT 精排剖析](methods/hatten-prefetcher.md) — 详解 Paragraph/Document Encoder、`Type Embedding` 与在线难负例挖掘策略。
- [SymTax 三阶段局部引文推荐剖析](methods/symtax-pipeline.md) — 详解预取、1 跳出度共生扩充与庞加莱球双曲分类融合重排架构。
- [LitFM 图检索器与多任务知识注入基座剖析](methods/litfm-graph-retriever.md) — 详解邻域消息传递 $c_n$、伪查询 $\ell_1$ 重建 $p_n$、InfoNCE 与多样性重排。
- [HippoRAG 与 HippoRAG 2 基于 PPR 的联想图检索剖析](methods/hipporag-ppr-memory.md) — 对比两代图索引（短语节点 vs 段落+短语异构图）与边语义/PPR 的演进启示。
- [CiteRAG 多层级混合 RAG 与引文生成器剖析](methods/citerag-multi-level-rag.md) — 详解三层级 RRF 混合检索、ChatML SFT 与 `4B vs 30B` 能力门槛启示。

## 3. 核心概念与术语符号 (`concepts/`)

- [学术文献推荐核心概念与任务边界](concepts/academic-paper-recommendation.md) — 界定局部文献推荐 vs 全局文献推荐，及文本/结构/时序三维特征与 CTDG 范式。
- [核心概念与全篇数学符号约定表](concepts/notation-conventions.md) — 统一全篇中英文术语与 CTDG/TGN/BPR 数学符号（含 3 项待统一口径检查项）。
- [Transformer 三大架构辨析：Encoder (BERT) vs. Decoder (GPT) vs. Encoder-Decoder (BART)](concepts/transformer-architectures-bert-gpt-bart.md) — 对比三类架构的注意力掩码、预训练目标、张量维度及引文任务选型依据。

## 4. 个人研究与实验账本 (`own-work/`)

- [研究点一：融合文本语义与时序网络特征的学术文献表示学习方法](own-work/rp1-paper-representation-learning.md) — 对应第 3 章，采用“冻结 SciBERT + 层级文本编码”与“TGN 连续时间动态图”双分支门控融合，输出 $\mathbf{z}_n(t)$ 支撑下游任务与第 4 章。
- [研究点二：基于引文图与意图推理的文献推荐模型](own-work/rp2-intent-guided-paper-recommendation.md) — 对应第 4 章，消费第 3 章表示做伪查询召回 → 单/多意图 GraphRAG 扩充 → 7B/8B LoRA Listwise 编号重排，统一局部与全局推荐。
- [研究点三（第 5 章）：基于引文网络的学术文献个性化推荐系统](own-work/rp3-citation-recommendation-system.md) — 对应第 5 章，规划引文网络爬取可视化、局部推荐与带增量更新的全局推荐三大功能。

## 5. 跨文献综合与研究脉络 (`syntheses/`)

- [从 TGN 到动态引文推荐的技术演进与差异对比](syntheses/tgn-to-citation-recommendation-evolution.md) — 横向对比 TGN、TGN-TRec 与本文研究点二的核心机制、损失函数与创新切入点。
- [局部文献推荐（LCR）五大技术范式演进综合](syntheses/local-citation-recommendation-paradigms.md) — 汇总双模态融合、纯文本预取精排、图扩充、证据/生成式与 GraphRAG/LLM 五大流派及研究点一定位。

## 6. 学院规范与范文提炼 (`style-guides/`)

- [实验室硕士学位论文通用结构与写作范式指南](style-guides/csu-cs-thesis-structure-guide.md) — 综合 2025 届 3 篇硕士论文提炼的六章骨架、篇幅配比、摘要与章节写作模板。
- [硕士学位论文摘要精雕模板与槽位规范](style-guides/abstract-writing-template.md) — 综合两份标注版摘要模板（区块链、医学 MRI）提炼的总起 5 槽位、算法 6 槽位与系统 5 槽位写作规范。
- [模板卡片：专业学位硕士论文结构特征（赵婕 2025）](style-guides/tpl-zhao-2025-structure.md) — 电子信息专硕结构模板（含第 1 章三图布局、第 3/4 章三步法及第 5 章多场景展示）。
- [模板卡片：专业学位硕士论文结构特征（刘晓东 2025）](style-guides/tpl-liu-2025-structure.md) — 电子信息专硕结构模板（含 1.3 双难点引出、第 3/4 章四段实验对称结构及部署细节）。
- [模板卡片：学术学位硕士论文结构特征（暨仕佳 2025）](style-guides/tpl-ji-2025-structure.md) — 计算机科学与技术学硕结构模板（含背景数据表、方法双节拆分及可视化实验小节）。
