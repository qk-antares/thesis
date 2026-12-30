# Thesis Wiki Index

> 本文件是知识库的全局内容目录。检索知识库时请先阅读本文件定位目标页面，再按需打开具体条目。
> 页面维护规范见 [schema.md](schema.md)，操作历史见 [log.md](log.md)。

## 1. 文献与原始资料 (`sources/`)

按本文章节和论文的主要用途归档。跨章节引用共用同一份 PDF，各主题的原文和已有精读笔记见[原始资料导航](../raw/README.md#文献分类导航)。

### 基于文献内容的推荐方法（第 1.2.1 节）

- [Gu et al. (2022) HAtten: 层级注意力文本编码器与 SciBERT 重排局部引文推荐](sources/01_02_01-content-based-rec/gu-2022-hatten.md) — 提出 `HAtten` 轻量化层级编码器双塔高速预取 + `SciBERT` 精排范式及 320 万上下文数据集（`Gu2022HAtten`）。
- [Ghosh Roy & Han (2024) ILCiteR: 基于证据的可解释零训练局部引文推荐](sources/01_02_01-content-based-rec/ghosh-roy-2024-ilciter.md) — 构建 21 万历史施引原句证据库，按 Query 长度条件集成词法与 `SciBERT` 排序（`GhoshRoy2024ILCiteR`）。
- [Context-aware Citation Recommendation（WWW 2010）](sources/01_02_01-content-based-rec/he-2010-contextaware.md) — 用历史施引语境估计篇级与位置级相关性。
- [A Neural Probabilistic Model for Context Based Citation Recommendation（AAAI 2015）](sources/01_02_01-content-based-rec/huang-2015-npm.md) — 学习施引上下文到被引论文的条件概率。
- [Neural Citation Network for Context-Aware Citation Recommendation（SIGIR 2017）](sources/01_02_01-content-based-rec/ebesu-2017-ncn.md) — 根据局部语境和作者关系为候选标题评分。
- [Content-Based Citation Recommendation（NAACL 2018）](sources/01_02_01-content-based-rec/bhagavatula-2018-citeomatic.md) — 内容驱动的两阶段篇级引文推荐。
- [SciBERT: A Pretrained Language Model for Scientific Text（EMNLP 2019）](sources/01_02_01-content-based-rec/beltagy-2019-scibert.md) — 科学语料预训练与领域词表（首次出现于 1.2.1）。
- [SPECTER: Document-level Representation Learning using Citation-informed Transformers（ACL 2020）](sources/01_02_01-content-based-rec/cohan-2020-specter.md) — 以引文三元组监督篇级文本编码。
- [Large-scale Evaluation of Transformer-based Article Encoders on the Task of Citation Recommendation（Workshop on Scholarly Document Processing 2022）](sources/01_02_01-content-based-rec/medic-2022-mdcr.md) — 跨领域难候选评测与词项检索基线。
- [Multi-Vector Models with Textual Guidance for Fine-Grained Scientific Document Similarity（NAACL 2022）](sources/01_02_01-content-based-rec/mysore-2022-aspire.md) — 以共引句监督文献不同方面的匹配。
- [Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings（EMNLP 2022）](sources/01_02_01-content-based-rec/ostendorff-2022-scincl.md) — 从引文图近邻选择对比训练样本。
- [SciRepEval: A Multi-Format Benchmark for Scientific Document Representations（EMNLP 2023）](sources/01_02_01-content-based-rec/singh-2023-scirepeval.md) — 按任务形式评测并适配科学文献表示。

### 基于学术网络的推荐方法（第 1.2.2 节）

- [Shen et al. (2024) TGN-TRec: 基于时序图神经网络的动态引文网络论文推荐](sources/01_02_02-network-based-rec/shen-2024-tgn-trec.md) — 将 TGN 迁移至 31 万篇 PaperWithCode 动态引文网络，结合 SciBERT 初始化与 Graph Transformer 实现全局推荐（`Shen2024TGNTRec`）。
- [Qiu et al. (2021) SCR-NTR: 融合网络与文本表示的科学引文推荐模型](sources/01_02_02-network-based-rec/qiu-2021-scr-ntr.md) — 早期 `HeGAN` 异质网与 `BERT` 摘要拼接融合及 RF 链接预测模型（`Qiu2021SCRNTR`）。
- [Goyal et al. (2024) SymTax: 共生关系扩充与双曲分类融合的局部引文推荐](sources/01_02_02-network-based-rec/goyal-2024-symtax.md) — 提出预取-1跳出度共生扩充-双曲分类重排三阶段架构及 827 万 `ArSyTa` 数据集（`Goyal2024SymTax`）。
- [ClusCite: Effective Citation Recommendation by Information Network-Based Clustering（KDD 2014）](sources/01_02_02-network-based-rec/ren-2014-cluscite.md) — 在异构学术网络中按兴趣群组学习相关性与权威性。
- [Generative Adversarial Network Based Heterogeneous Bibliographic Network Representation for Personalized Citation Recommendation（AAAI 2018）](sources/01_02_02-network-based-rec/cai-2018-ganhbnr.md) — 结合节点内容与结构的个性化引文推荐。
- [hyperdoc2vec: Distributed Representations of Hypertext Documents（ACL 2018）](sources/01_02_02-network-based-rec/han-2018-hyperdoc2vec.md) — 保留引用方向与施引语境的文献表示。
- [Heterogeneous Graph Transformer（WWW 2020）](sources/01_02_02-network-based-rec/hu-2020-hgt.md) — 面向异构学术图的类型感知注意力与消息计算（合并原 1.2.2 与 2.1.2 笔记）。
- [Inductive Representation Learning on Temporal Graphs（ICLR 2020）](sources/01_02_02-network-based-rec/xu-2020-tgat.md) — 基于历史邻域和时间差的归纳式图表示（首次出现于 1.2.2）。
- [Rossi et al. (2020) TGN: 用于动态图深度学习的时序图网络](sources/01_02_02-network-based-rec/rossi-2020-tgn.md) — 提出基于节点记忆、Raw Message Store 延迟更新与 1 层时间图注意力的通用 CTDG 框架（`Rossi2020TGN`，首次出现于 1.2.2）。
- [Dual Attention Model for Citation Recommendation（COLING 2020）](sources/01_02_02-network-based-rec/zhang-2020-dacr.md) — 结合章节和已有引文的双注意力局部推荐。
- [Recommending Missed Citations Identified by Reviewers: A New Task, Dataset and Baselines（LREC-COLING 2024）](sources/01_02_02-network-based-rec/long-2024-rmcnet.md) — 从同行评审中发现稿件漏引的论文。

### 基于大语言模型的推荐方法（第 1.2.3 节）

- [Structural Scaffolds for Citation Intent Classification in Scientific Publications（NAACL 2019）](sources/01_02_03-llm-based-rec/cohan-2019-scicite.md) — 从施引语句辨认背景、方法与结果比较意图（首次出现于 1.2.3）。
- [Çelik & Tekir (2025) CiteBART: 基于生成式预训练的端到端局部引文推荐](sources/01_02_03-llm-based-rec/celik-2025-citebart.md) — 对 `BART-base` 做作者-年份引文跨度掩码持续预训练，端到端生成局部推荐（`Celik2025CiteBART`）。
- [Zhang et al. (2025) LitFM: 面向引文图的检索增强结构感知文献基座模型](sources/01_02_03-llm-based-rec/zhang-2025-litfm.md) — 提出带伪查询重建与多样性重排的自监督图检索器及 5 任务 LoRA 微调文献基座（`Zhang2025LitFM`）。
- [Zheng et al. (2026) CiteRAG: 面向学术引文预测的多层级 RAG 基准与框架](sources/01_02_03-llm-based-rec/zheng-2026-citerag.md) — 提出 55 万篇三层级 CS 语料、位置级 `PACA@k` 与检索增强 `CitationRetriever-8B / Generator-30B`（`Zheng2026CiteRAG`）。
- [Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents（EMNLP 2023）](sources/01_02_03-llm-based-rec/sun-2023-rankgpt.md) — 通过候选编号排列进行列表式重排。
- [CiteME: Can Language Models Accurately Cite Scientific Claims?（NeurIPS Datasets and Benchmarks 2024）](sources/01_02_03-llm-based-rec/press-2024-citeme.md) — 检验语言模型能否还原科学论断的真实出处。
- [LitSearch: A Retrieval Benchmark for Scientific Literature Search（EMNLP 2024）](sources/01_02_03-llm-based-rec/ajith-2024-litsearch.md) — 以真实调研问题比较论文检索与重排。
- [Jiménez Gutiérrez et al. (2024) HippoRAG: 受海马体启发的大模型长期记忆 GraphRAG 框架](sources/01_02_03-llm-based-rec/jimenez-gutierrez-2024-hipporag.md) — 结合 OpenIE 开放 KG、同义边与 PPR 实现单步多跳联想检索（`JimenezGutierrez2024HippoRAG`，首次出现于 1.2.3）。
- [Jiménez Gutiérrez et al. (2025) HippoRAG 2: 融合段落节点与识别记忆的非参数持续学习](sources/01_02_03-llm-based-rec/jimenez-gutierrez-2025-hipporag2.md) — 引入段落节点与 Query-to-Triple 匹配及识别记忆过滤（合并原 1.2.3 与 2.3.2 笔记，`JimenezGutierrez2025HippoRAG2`）。
- [Authority Bias in Conversational Search Engines for Academic Paper Recommendation.（EMNLP 2026）](sources/01_02_03-llm-based-rec/jinadu-2026-authoritybias.md) — 固定文献内容后检验大模型的权威偏好。
- [CiteGuard: Faithful Citation Attribution for LLMs via Retrieval-Augmented Validation（ACL 2026）](sources/01_02_03-llm-based-rec/choi-2026-citeguard.md) — 以检索证据校验科学论断的引文归属。

### 图表示学习方法（第 2.1 节）

- [采样聚合与未见节点的表示（NeurIPS 2017）](sources/02_01-gnn/hamilton-2017-graphsage.md)
- [特征相异邻居与链接解码器（NeurIPS 2024）](sources/02_01-gnn/zhu-2024-feature-heterophily.md)
- [逐节点控制初始特征的保留比例（AAAI 2026）](sources/02_01-gnn/shirzadi-2026-adaptive-irc.md)
- [多条元路径的组合与标签分布学习（NeurIPS 2024）](sources/02_01-gnn/jin-2024-hgdl.md)
- [时序邻居采样、节点记忆与批量更新（PVLDB 2022）](sources/02_01-gnn/zhou-2022-tgl.md)
- [时间游走矩阵与节点对的相对表示（NeurIPS 2024）](sources/02_01-gnn/lu-2024-tpnet.md)
- [长短间隔的编码与特定节点对的历史（NeurIPS 2025）](sources/02_01-gnn/yu-2025-tami.md)

### 预训练与大语言模型技术（第 2.2 节）

- [Transformer（NeurIPS 2017）](sources/02_02-pretrain-llm/vaswani-2017-transformer.md) — 以自注意力建立序列依赖。
- [DAPT（ACL 2020）](sources/02_02-pretrain-llm/gururangan-2020-dapt.md) — 领域语料与任务语料上的继续预训练。
- [QLoRA（NeurIPS 2023）](sources/02_02-pretrain-llm/dettmers-2023-qlora.md) — 量化基础权重并训练低秩适配器。
- [PiSSA（NeurIPS 2024）](sources/02_02-pretrain-llm/meng-2024-pissa.md) — 低秩更新的初始化与主奇异分量。
- [ModernBERT（ACL 2025）](sources/02_02-pretrain-llm/warner-2025-modernbert.md) — 局部与全局注意力交替的双向编码器。
- [长上下文整表重排（ACL 2025）](sources/02_02-pretrain-llm/liu-2025-full-ranking.md) — 用候选编号序列监督长上下文列表重排。
- [SemCSE-Multi（ACL 2026）](sources/02_02-pretrain-llm/brinner-2026-semcse-multi.md) — 按研究方面比较科学摘要的语义表示。

### 检索增强生成（第 2.3 节）

- [检索结果作为生成模型的潜变量（NeurIPS 2020）](sources/02_03-rag/lewis-2020-rag.md)
- [双编码器、内积检索与困难负例（EMNLP 2020）](sources/02_03-rag/karpukhin-2020-dpr.md)
- [用同一语言模型筛选上下文与生成回答（NeurIPS 2024）](sources/02_03-rag/yu-2024-rankrag.md)
- [面向互补证据的段落集合选择（ACL 2025）](sources/02_03-rag/lee-2025-setr.md)
- [兼顾相关性与连通性的证据子图（NeurIPS 2024）](sources/02_03-rag/he-2024-g-retriever.md)
- [多跳检索中的桥接证据与上下文截断（EMNLP 2026）](sources/02_03-rag/guo-2026-bdtr.md)

### 其他资料（拓展文献与开题资料）

- [开题资料编译：研究背景与国内外研究现状基线](sources/other/proposal-background-and-survey.md) — 梳理开题背景、信息过载痛点、局部/全局推荐分类及 `[1]`–`[12]` 初始参考文献清单。
- [Li & Chen (2025) SciRGC: 多粒度引文推荐与引文句偏好对齐](sources/other/li-2025-scirgc.md) — 融合协同过滤召回、意图增强重排与 CoT/DPO 引文句生成的拓展对比文献（`Li2025SciRGC`）。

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
- [核心概念与全篇数学符号约定表](concepts/notation-conventions.md) — 统一全篇中英文术语与第 3 章（TNPR）/第 4 章（IGPR）数学符号体系（两项口径检查已落实修正）。
- [Transformer 三大架构辨析：Encoder (BERT) vs. Decoder (GPT) vs. Encoder-Decoder (BART)](concepts/transformer-architectures-bert-gpt-bart.md) — 对比三类架构的注意力掩码、预训练目标、张量维度及引文任务选型依据。

## 4. 个人研究与实验账本 (`own-work/`)

- [研究点一：时序网络增强的文献表示学习方法](own-work/rp1-paper-representation-learning.md) — 对应第 3 章，采用“冻结 SciBERT + 层级文本编码”与“TGN 连续时间动态图”双分支门控融合，输出 $\mathbf{z}_n(t)$ 支撑下游任务与第 4 章。
- [研究点二：意图感知图检索增强的文献推荐模型](own-work/rp2-intent-guided-paper-recommendation.md) — 对应第 4 章，消费第 3 章表示做伪查询召回 → 单/多意图感知 GraphRAG 扩充 → 7B/8B LoRA Listwise 编号重排，统一局部与全局推荐。
- [研究点三（第 5 章）：基于引文网络的学术文献个性化推荐系统](own-work/rp3-citation-recommendation-system.md) — 对应第 5 章，规划引文网络爬取可视化、局部推荐与带增量更新的全局推荐三大功能。

## 5. 跨文献综合与研究脉络 (`syntheses/`)

- [从 TGN 到动态引文推荐的技术演进与差异对比](syntheses/tgn-to-citation-recommendation-evolution.md) — 对比 TGN、TGN-TRec 与第 3 章研究点一的表示学习设计及其对第 4 章推荐的支撑。
- [局部文献推荐（LCR）五大技术范式演进综合](syntheses/local-citation-recommendation-paradigms.md) — 汇总五大技术范式，定位第 4 章研究点二及其与第 3 章表示学习的衔接。

- [国内外文献推荐研究对照表](syntheses/survey-paper-recommendation-evidence.md) — 按 1.2 三节回查引文、实验任务、本文使用的证据和本地 PDF。

## 6. 学院规范与范文提炼 (`style-guides/`)

- [实验室硕士学位论文通用结构与写作范式指南](style-guides/csu-cs-thesis-structure-guide.md) — 综合 2025 届 3 篇硕士论文提炼的六章骨架、篇幅配比、摘要与章节写作模板。
- [硕士学位论文摘要精雕模板与槽位规范](style-guides/abstract-writing-template.md) — 综合两份标注版摘要模板（区块链、医学 MRI）提炼的总起 5 槽位、算法 6 槽位与系统 5 槽位写作规范。
- [模板卡片：专业学位硕士论文结构特征（赵婕 2025）](style-guides/tpl-zhao-2025-structure.md) — 电子信息专硕结构模板（含第 1 章三图布局、第 3/4 章三步法及第 5 章多场景展示）。
- [模板卡片：专业学位硕士论文结构特征（刘晓东 2025）](style-guides/tpl-liu-2025-structure.md) — 电子信息专硕结构模板（含 1.3 双难点引出、第 3/4 章四段实验对称结构及部署细节）。
- [模板卡片：学术学位硕士论文结构特征（暨仕佳 2025）](style-guides/tpl-ji-2025-structure.md) — 计算机科学与技术学硕结构模板（含背景数据表、方法双节拆分及可视化实验小节）。
