---
title: "Jiménez Gutiérrez et al. (2024) HippoRAG: 受海马体启发的大模型长期记忆 GraphRAG 框架"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2024_NeurIPS_HippoRAG.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2024_NeurIPS_HippoRAG.md
  - raw/literature/notes/other/hipporag-index.md
citekey: JimenezGutierrez2024HippoRAG
tags:
  - literature
  - graph-rag
  - personalized-pagerank
  - multi-hop-qa
---

# HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models

- **作者与机构**：Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga, Yu Su — *NeurIPS 2024*
- **Citekey**：`JimenezGutierrez2024HippoRAG`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2024_NeurIPS_HippoRAG.pdf)、[原始笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2024_NeurIPS_HippoRAG.md)
- **方法深度剖析**：[HippoRAG 与 HippoRAG 2 联想图检索剖析](../../methods/hipporag-ppr-memory.md)

## 1. 核心思想与实验结论
- 针对标准 RAG 无法单步跨段落整合与多轮检索（IRCoT）高成本问题，利用 LLM OpenIE 构建无模式开放 KG、稠密编码器补充同义边（阈值 $\tau=0.8$），并在图上以节点特异性 $s_i = |P_i|^{-1}$ 加权运行 **Personalized PageRank (PPR)** 实现单步多跳联想检索。
- 在 `2WikiMultiHopQA` 与 `MuSiQue` 上单步 `R@5` 最高超越 `ColBERTv2` 逾 20%（`2Wiki` 89.1 vs 68.2），在线检索比 IRCoT 便宜 10–30 倍、快 6–13 倍。

## 2. 局限性与对研究点二的警示（极重要！）
- **关键错误归因（Table 11）**：`NER` 偏置占 48%、`OpenIE` 遗漏占 28%、**`PPR` 搜索忽略边上关系语义占 24%**。
- **消融警示（Table 5）**：直接无权重地扩展 1-hop 邻居（`Nodes & Neighbors`）虽略高于仅用查询节点（59.2 vs 56.2），但远低于有权重选择的 PPR（72.9），证明**盲目扩展邻域会引入严重噪声，边选择/加权策略决定扩充上限**。
- 此外，该缺陷在续作 [HippoRAG 2](jimenez-gutierrez-2025-hipporag2.md) 中通过加入段落节点和 Query-to-Triple 得到了大幅修复。
