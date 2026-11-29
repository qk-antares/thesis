# 文献阅读全局索引表（Literature Index）

> 本文件由 `paper-digest` Skill 自动维护，用于快速查阅已整理的顶会论文、核心研究内容概述、精读笔记与原始 PDF 备份。

- **已整理文献总数**：2 篇
- **最后更新时间**：2026-11-28 16:17

<!-- PAPER_INDEX_START -->
| 编号 | 年份/会议 | 论文简称与标题 | 研究方向/标签 | 研究内容概述（问题 · 方法 · 结论） | 精读笔记 | PDF备份 |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | 2025 ICML | **2025_ICML_HippoRAG2**<br>From RAG to Memory: Non-Parametric Continual Learning for Large Language Models（从 RAG 到记忆：面向大语言模型的非参数持续学习 / HippoRAG 2） | GraphRAG, Continual Learning, Long-Term Memory, Multi-Hop QA, Personalized PageRank | 针对结构增强 RAG 在基础事实 QA 与长文本理解上的退化问题，HippoRAG 2 将段落节点纳入开放 KG（Dense-Sparse Integration），结合 Query-to-Triple 匹配与 LLM 识别记忆过滤三元组后运行 PPR，在事实、语义理解与联想任务上全面超越 NV-Embed-v2，联想任务平均提升 7%。 | [笔记](notes/2025_ICML_HippoRAG2.md) | [PDF](pdfs/2025_ICML_HippoRAG2.pdf) |
| 2 | 2024 NeurIPS | **2024_NeurIPS_HippoRAG**<br>HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models（受神经生物学启发的大语言模型长期记忆框架） | GraphRAG, Multi-Hop QA, Personalized PageRank, Long-Term Memory | 针对传统 RAG 无法跨段落整合知识与迭代检索代价高的问题，受海马体索引理论启发，联合 LLM OpenIE 构图、稠密编码器同义连接与图上 PPR 实现单步多跳联想检索，在 MuSiQue 与 2Wiki 上 R@5 最高提升超 20%，且在线检索比 IRCoT 便宜 10-30 倍、快 6-13 倍。 | [笔记](notes/2024_NeurIPS_HippoRAG.md) | [PDF](pdfs/2024_NeurIPS_HippoRAG.pdf) |
<!-- PAPER_INDEX_END -->
