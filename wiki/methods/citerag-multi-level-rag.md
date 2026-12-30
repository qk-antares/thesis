---
title: "CiteRAG 多层级混合 RAG 与引文生成器剖析"
type: method
status: verified
created: 2026-11-29
updated: 2026-12-28
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2026_WWW_CiteRAG.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2026_WWW_CiteRAG.md
citekey: Zheng2026CiteRAG
tags:
  - method
  - citation-recommendation
  - rag
  - llm-finetuning
---

# CiteRAG 多层级混合 RAG 与微调生成器剖析

- **对应文献**：[Zheng et al. (2026) CiteRAG](../sources/01_02_03-llm-based-rec/zheng-2026-citerag.md)（`Zheng2026CiteRAG`）
- **关联页面**：[LitFM](litfm-graph-retriever.md) | [研究点二（意图感知的文献推荐）](../own-work/rp2-intent-guided-paper-recommendation.md)

## 1. 核心架构
1. **三层级语料切片**：`Level 1`（领域+标题+摘要）、`Level 2`（+引言，去引用标记）、`Level 3`（全文去参考文献+结论）。
2. **对比微调多级检索器 `CitationRetriever-8B`**：基于 `Qwen3-Embedding-8B` 用 400k 跨层级正样本对做 InfoNCE 对比微调，推理时对三层级并行检索后做 **RRF 倒数排名融合**取 Top-$R$（最优 $R=10$）。
3. **监督微调生成器 `CitationGenerator`（4B / 30B）**：在 ChatML 格式下输入查询论文（Task 2 含 `[ref]` 章节局部上下文）与 Top-$R$ 检索摘要，自回归生成包含有序标题列表与 `reasoning` 依据的结构化 JSON。

## 2. 评测指标与算力门槛警示
- **创新评测指标**：位置感知准确率 `PACA@k`、跨类别引用多样性熵 `CDE`、引文幻觉率 `Halluc.`（RAG 使 30B 幻觉率从 `17.4%` 降至 `4.9%`）。
- **算力与容量门槛**：`CitationGenerator-4B` 在全部配置下显著弱于 `30B`（Task 1 NDCG@20 仅 `0.129` vs `0.367`），说明**让小模型直接从候选文本中靠自由生成（Generative Reranking）输出准确长标题列表极易产生格式或标题幻觉**；若算力有限（7B/8B 级别或更小），改为**判别式打分 / 候选序号选择（如 LitFM 的候选 ID 挑选或 Listwise/Pairwise 打分）**比直接生成完整论文标题稳健得多。
