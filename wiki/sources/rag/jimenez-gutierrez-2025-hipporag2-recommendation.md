---
title: "Jiménez Gutiérrez et al. (2025) HippoRAG 2: 融合段落节点与识别记忆的非参数持续学习"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-01
source:
  - raw/literature/rag-pdf/2025_ICML_HippoRAG2.pdf
  - raw/literature/rag-notes/2025_ICML_HippoRAG2.md
  - raw/literature/rag-notes/INDEX.md
citekey: JimenezGutierrez2025HippoRAG2
tags:
  - literature
  - graph-rag
  - continual-learning
  - personalized-pagerank
---

# From RAG to Memory: Non-Parametric Continual Learning for Large Language Models

- **作者与机构**：Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi, Sizhe Zhou, Yu Su — *ICML 2025* (PMLR 267)
- **Citekey**：`JimenezGutierrez2025HippoRAG2`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/rag-pdf/2025_ICML_HippoRAG2.pdf)、[原始笔记](../../../raw/literature/rag-notes/2025_ICML_HippoRAG2.md)
- **方法深度剖析**：[HippoRAG 与 HippoRAG 2 联想图检索剖析](../../methods/hipporag-ppr-memory.md)

## 1. 核心演进与结论
- 针对初代 HippoRAG 在简单事实问答（`NQ`）与长叙事理解（`NarrativeQA`）上的能力退化，提出三项升级：
  1. **Dense-Sparse Integration**：把原始文本段落直接作为**段落节点**纳入开放 KG（`"contains"` 上下文边相连），且**不向语料注入 LLM 摘要噪声**；
  2. **Query-to-Triple**：用完整查询向量直接匹配三元组（贡献了最大的 +12.5%~+27.5% 召回增益）；
  3. **识别记忆（Triple Filtering）**：由 LLM 过滤相关三元组后与全局段落弱种子联合运行 PPR。
- 首次在事实记忆、语义理解与多跳联想三大维度上全面超越最强 7B 稠密检索 `NV-Embed-v2`（多跳 `2Wiki` R@5 达 `90.4` vs `76.5`）。

## 2. 对研究点二的参考价值
- 印证了**“查询应匹配带有关系语境的边/三元组（Query-to-Triple / Query-to-Citing-Sentence），而非仅匹配孤立节点”**，以及保留原文段落/摘要信号的重要性。

同一论文的第 2 章技术笔记见[方法与原文依据](jimenez-gutierrez-2025-hipporag2.md)。
