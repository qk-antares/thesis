---
title: "Jiménez Gutiérrez et al. (2025) HippoRAG 2: 融合段落节点与识别记忆的非参数持续学习"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2025_ICML_HippoRAG2.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2025_ICML_HippoRAG2.md
  - raw/literature/notes/other/hipporag-index.md
citekey: JimenezGutierrez2025HippoRAG2
tags:
  - literature
  - graph-rag
  - continual-learning
  - personalized-pagerank
  - retrieval-augmented-generation
---

# From RAG to Memory: Non-Parametric Continual Learning for Large Language Models

Bernal Jiménez Gutiérrez、Yiheng Shu、Weijian Qi、Sizhe Zhou、Yu Su，ICML 2025（PMLR 267）。原文定位见方法示意图、表 2–3 与附录检索失败分析。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2025_ICML_HippoRAG2.pdf) · [精读笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2025_ICML_HippoRAG2.md) · [发表页面](https://proceedings.mlr.press/v267/gutierrez25a.html)

## 研究问题

仅按段落相似度检索容易遗漏通过中间事实关联的多跳材料；仅在抽取的概念短语间传播又会损失原文段落特有的上下文（导致初代 HippoRAG 在简单事实问答 `NQ` 与长叙事理解 `NarrativeQA` 上退化）。HippoRAG 2 将原始段落节点与抽取短语/三元组统一纳入检索图。

## 输入、方法与核心演进

1. **Dense-Sparse Integration**：离线抽取三元组并构建短语与段落间的 `"contains"` 上下文连接，直接保留原始文本段落作为段落节点，避免向语料注入 LLM 摘要噪声。
2. **Query-to-Triple**：查询时以完整查询向量直接匹配事实三元组（消融中贡献最大的 +12.5%~+27.5% 召回增益）。
3. **识别记忆（Triple Filtering）与 PPR 传播**：由语言模型筛选相关三元组，将相关短语与原文段落按不同权重设为个性化 PageRank 的初始种子分布，传播后按段落得分排序检索原文；若筛选后无可用三元组，则回退至段落相似度检索。

## 实验与证据

表 3 报告前 5 个段落召回率（R@5）：在 `2Wiki` 上，HippoRAG 2 达 `90.4`（对比 7B 稠密检索基线 `NV-Embed-v2` 的 `76.5`）；在 `HotpotQA` 上达 `96.3`（对比 `NV-Embed-v2` 的 `94.5`）。表 2 另行报告下游问答效果，可与候选召回情况对照。

## 适用范围与本论文的联系

- 1.2.3 节将其作为关联证据检索增强的代表工作；2.3.2 节借此说明式（2-13）中个性化 PageRank 种子分布的意义。
- 对第 4 章[研究点二](../../own-work/rp2-intent-guided-paper-recommendation.md)而言，本文印证了“**查询应匹配带关系语境的边/三元组（类比历史施引句），而非仅匹配孤立节点**”，并凸显保留原文段落/摘要信号的重要性。知识图谱中的事实三元组与学术引文边承载不同语义，后者还须回到历史施引句理解其具体引用用途。

[HippoRAG 与 HippoRAG 2 联想图检索剖析](../../methods/hipporag-ppr-memory.md) · [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)

## 相关文献

- [初代 HippoRAG 联想图检索](jimenez-gutierrez-2024-hipporag.md)
- [按奖赏与边代价选择连通子图（G-Retriever）](../02_03-rag/he-2024-g-retriever.md)
- [基于 HippoRAG 2 等骨干比较多跳检索与桥接证据重排（BDTR）](../02_03-rag/guo-2026-bdtr.md)
