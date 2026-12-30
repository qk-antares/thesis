---
title: "HippoRAG 与 HippoRAG 2 基于 PPR 的联想图检索剖析"
type: method
status: verified
created: 2026-11-29
updated: 2026-12-28
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2024_NeurIPS_HippoRAG.pdf
  - raw/literature/pdfs/01_02_03-llm-based-rec/2025_ICML_HippoRAG2.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2024_NeurIPS_HippoRAG.md
  - raw/literature/notes/01_02_03-llm-based-rec/2025_ICML_HippoRAG2.md
citekey: JimenezGutierrez2024HippoRAG
tags:
  - method
  - graph-rag
  - personalized-pagerank
---

# HippoRAG 与 HippoRAG 2 联想图检索剖析

- **对应文献**：[HippoRAG (NeurIPS 2024)](../sources/01_02_03-llm-based-rec/jimenez-gutierrez-2024-hipporag.md)（`JimenezGutierrez2024HippoRAG`）、[HippoRAG 2 (ICML 2025)](../sources/01_02_03-llm-based-rec/jimenez-gutierrez-2025-hipporag2.md)（`JimenezGutierrez2025HippoRAG2`）
- **关联页面**：[研究点二（意图感知的文献推荐）](../own-work/rp2-intent-guided-paper-recommendation.md)

## 1. 核心设计演进（HippoRAG 1 → 2）
1. **初代 HippoRAG（2024）**：
   - 离线用 LLM OpenIE 抽开放 KG（名词短语节点 + 关系边）+ 稠密编码器补同义边（余弦 $>0.8$）+ 节点-段落映射矩阵 $\mathbf{P}$；
   - 在线做 Query NER 对齐种子节点，乘以节点特异性 $s_i = |P_i|^{-1}$ 后运行 **PPR（阻尼系数 0.5）**，通过 $\mathbf{P}^\top \vec{n}'$ 聚合为段落得分；
   - **关键短板**：NER 偏置占错因 48%，且**PPR 忽略边上的关系语义占错因 24%**，盲目扩展 1-hop 邻域会大幅降点。
2. **HippoRAG 2（2025）**：
   - 引入 **Dense-Sparse Integration**：把原始段落直接建为**段落节点**并用 `"contains"` 边连接短语节点（绝不添加 LLM 摘要污染检索池）；
   - 引入 **Query-to-Triple**：用完整 Query 匹配事实三元组（贡献最大 +12.5%~+27.5% 召回增益），经 LLM 识别记忆过滤后，联合短语种子与弱段落种子运行 PPR。

## 2. 迁移到引文图扩充的关键启示
- 引文图天然自带确定性的有向边（论文 $u \to$ 论文 $v$）和**真实边文本属性（历史施引句 Citing Sentence / 引用意图）**，不需要像开放文本那样昂贵地全库跑 LLM OpenIE 构图。
- 在引文图扩充中，用**历史施引句与当前引用上下文的匹配 / 引用意图排序**替代无语义 PPR，本质上同时解决了 HippoRAG 1 中“PPR 忽略边语义（24% 错误）”与 HippoRAG 2 中“Query-to-Triple 匹配边关系”的痛点！
