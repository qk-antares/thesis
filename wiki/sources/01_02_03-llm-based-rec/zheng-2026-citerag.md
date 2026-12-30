---
title: "Zheng et al. (2026) CiteRAG: 面向学术引文预测的多层级 RAG 基准与框架"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2026_WWW_CiteRAG.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2026_WWW_CiteRAG.md
  - raw/literature/notes/other/citation-recommendation-index.md
citekey: Zheng2026CiteRAG
tags:
  - literature
  - citation-recommendation
  - rag
  - benchmark
---

# What Should I Cite? A RAG Benchmark for Academic Citation Prediction

- **作者与发表信息**：Leqi Zheng, Jiajun Zhang, Canzhi Chen, Chaokun Wang 等 (清华大学 / 中科大 / 北理工 / 自动化所 / 北大) — *WWW '26* (April 2026)
- **Citekey**：`Zheng2026CiteRAG`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2026_WWW_CiteRAG.pdf)、[原始笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2026_WWW_CiteRAG.md)
- **方法深度剖析**：[CiteRAG 多层级混合 RAG 与微调生成器剖析](../../methods/citerag-multi-level-rag.md)

## 1. 核心思想与实验结论
- 提出包含 **554,719 篇** CS 论文的三层级语料库（Level 1 标题+摘要、Level 2 +引言、Level 3 全文去参考文献+结论）与双粒度任务：**Task 1 列表级**（7,267 例）和 **Task 2 位置级**（8,541 例，`[ref]` 占位符）。
- 提出对比微调多级检索器 `CitationRetriever-8B`（RRF 融合三层级）+ 监督微调生成器 `CitationGenerator-30B`（`Qwen3-Coder-30B`，ChatML JSON 输出含 `reasoning`）。
- 在 Task 2 上 `PACA@20` 达 `0.303`（比最强闭源 `Gemini-2.5-Pro` 的 `0.170` 高 **78.2%**），幻觉率由 `17.4%` 降至 **`4.9%`**；同时证明 `4B` 小模型（NDCG@20 `0.129`）在复杂引文生成重排上显著弱于 `30B`（`0.367`）。

## 2. 局限性与对研究点二的关联
- **局限**：完全基于纯文本三层级切片与 RRF 融合，**未显式利用引文网络结构或他人历史引用句语义**；Task 2 检索阶段仅用 `Title + Abstract` 查询，未融合局部上下文导致长句细节过载与嵌套从句失误。
- **研究点二关联**：为“重排阶段微调 LLM”提供了完整的 SFT+RAG 范式及 `PACA@k`、`CDE`、`Halluc.` 评测维度，同时也暴露了**小参数模型（如 4B）直接端到端生成标题列表的能力门槛问题**。

## 相关文献

- [双编码器段落检索（DPR）](../02_03-rag/karpukhin-2020-dpr.md)
- [检索段落如何参与生成概率计算（RAG）](../02_03-rag/lewis-2020-rag.md)
