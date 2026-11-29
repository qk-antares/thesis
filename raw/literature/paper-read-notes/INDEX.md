# 文献阅读全局索引表（Literature Index）

> 本文件由 `paper-digest` Skill 自动维护，用于快速查阅已整理的顶会论文、核心研究内容概述、精读笔记与原始 PDF 备份。

- **已整理文献总数**：7 篇
- **最后更新时间**：2026-11-28 10:45

<!-- PAPER_INDEX_START -->
| 编号 | 年份/会议 | 论文简称与标题 | 研究方向/标签 | 研究内容概述（问题 · 方法 · 结论） | 精读笔记 | PDF备份 |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | 2026 WWW | **2026_WWW_CiteRAG**<br>What Should I Cite? A RAG Benchmark for Academic Citation Prediction（面向学术引文预测的 RAG 基准） | RAG, Citation Prediction, Benchmark, Contrastive Learning | 针对学术引文预测缺乏层次化文本建模与系统 RAG 评测的痛点，提出含 554k 三层级语料与双粒度任务的 CiteRAG 基准，并结合对比微调多级检索器 CitationRetriever-8B 与微调生成器 CitationGenerator-30B，在 Task 1/2 显著超越强闭源基线并将幻觉率降至 4.9%。 | [笔记](notes/2026_WWW_CiteRAG.md) | [PDF](pdfs/2026_WWW_CiteRAG.pdf) |
| 2 | 2025 EMNLP | **2025_EMNLP_CiteBART**<br>CiteBART: Learning to Generate Citations for Local Citation Recommendation（基于生成式预训练的局部引文推荐） | Local Citation Recommendation, Generative Pre-training, BART, Hallucination Analysis | 针对两阶段检索重排方法强依赖候选文献元数据的问题，提出端到端生成式框架 CiteBART，通过掩码括号作者-年份引文词元对 BART-base 持续预训练（Global 版拼接引用论文标题与摘要），在 ACL-200/Refseer/Arxiv 刷新 SOTA 且 Top-3 幻觉率仅约 4%。 | [笔记](notes/2025_EMNLP_CiteBART.md) | [PDF](pdfs/2025_EMNLP_CiteBART.pdf) |
| 3 | 2025 KDD | **2025_KDD_LitFM**<br>LitFM: A Retrieval Augmented Structure-aware Foundation Model For Citation Graphs（面向引文图的检索增强结构感知文献基座模型） | Citation Graph, Foundation Model, Graph RAG, Instruction Tuning, Related Work Generation | 针对学术文献生成中的引文/知识/上下文幻觉及马太效应，提出面向引文图的文献基座模型 LitFM：融合带伪查询重建与主题多样性重排的自监督图检索器、5类节点/边级任务 LoRA 微调 LLM 及 6步 CoT 综述生成管线，在三大领域基准上全面超越 GPT-4o。 | [笔记](notes/2025_KDD_LitFM.md) | [PDF](pdfs/2025_KDD_LitFM.pdf) |
| 4 | 2024 ACL Findings | **2024_ACL_SymTax**<br>SymTax: Symbiotic Relationship and Taxonomy Fusion for Effective Citation Recommendation（融合共生关系与分类体系的引文推荐） | Local Citation Recommendation, Hyperbolic Space, Taxonomy Fusion, Symbiosis | 针对局部引文推荐孤立上下文不足与忽略人类引用行为的痛点，提出三阶段模型 SymTax（预取器 + 基于引文图1跳出度共生关系的扩充器 + 融合 arXiv-ACM 分类并投影至双曲空间的重排器）及 827 万上下文数据集 ArSyTa，在 5 个数据集上全面大幅超越 SOTA。 | [笔记](notes/2024_ACL_SymTax.md) | [PDF](pdfs/2024_ACL_SymTax.pdf) |
| 5 | 2024 LREC-COLING | **2024_LREC-COLING_ILCiteR**<br>ILCiteR: Evidence-grounded Interpretable Local Citation Recommendation（基于证据的可解释局部引文推荐） | Local Citation Recommendation, Interpretability, Evidence-Grounded, Zero-Training | 针对局部引文推荐缺乏可解释性及模型重训练成本高的问题，提出免训练框架 ILCiteR：从 S2ORC 构建超 20 万条证据片段数据库，用 BM25 预取证据并按长度条件融合 SciBERT 语义重排，再结合证据排名、总支持度与年份推荐论文并附带支撑原句。 | [笔记](notes/2024_LREC-COLING_ILCiteR.md) | [PDF](pdfs/2024_LREC-COLING_ILCiteR.pdf) |
| 6 | 2022 arXiv | **2022_arXiv_HAtten**<br>Local Citation Recommendation with Hierarchical-Attention Text Encoder and SciBERT-based Reranking（基于层级注意力文本编码器与 SciBERT 重排器的局部引文推荐） | Local Citation Recommendation, Prefetching & Reranking, Hierarchical Attention, SciBERT | 针对局部引文推荐中的速度-精度权衡及以往“作弊式 Oracle 预取”评测失真问题，提出两阶段系统：用双层层级注意力编码器 HAtten 高速预取候选，再用三元组微调的 SciBERT 精排，在端到端提升 R@10 的同时将 arXiv 推荐总耗时降低 90%，并构建 320 万上下文数据集。 | [笔记](notes/2022_arXiv_HAtten.md) | [PDF](pdfs/2022_arXiv_HAtten.pdf) |
| 7 | 2021 Scientometrics | **2021_Scientometrics_SCR-NTR**<br>A scientific citation recommendation model integrating network and text representations（融合网络与文本表示的科学引文推荐模型 SCR-NTR） | Citation Recommendation, Heterogeneous Network, Text Representation, Link Prediction | 针对单模态引文推荐信息残缺的痛点，提出松耦合四阶段模型 SCR-NTR，将异质科研网络表征（优选 HeGAN）与论文摘要文本表征（优选 BERT）经向量拼接融合及哈达玛积构造边特征，用 LR/随机森林预测引用链接，在 AMiner 上 micro-F1 达 96.76%。 | [笔记](notes/2021_Scientometrics_SCR-NTR.md) | [PDF](pdfs/2021_Scientometrics_SCR-NTR.pdf) |
<!-- PAPER_INDEX_END -->
