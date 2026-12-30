---
title: "LitFM 图检索器与多任务知识注入基座剖析"
type: method
status: verified
created: 2026-11-29
updated: 2026-12-28
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2025_KDD_LitFM.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2025_KDD_LitFM.md
citekey: Zhang2025LitFM
tags:
  - method
  - graph-rag
  - citation-graph
  - foundation-model
---

# LitFM 图检索器与指令微调基座剖析

- **对应文献**：[Zhang et al. (2025) LitFM](../sources/01_02_03-llm-based-rec/zhang-2025-litfm.md)（`Zhang2025LitFM`）
- **关联页面**：[CiteRAG](citerag-multi-level-rag.md) | [研究点二（意图感知的文献推荐）](../own-work/rp2-intent-guided-paper-recommendation.md)

## 1. 原版自监督图检索器核心公式与研究点二的借鉴边界
> 以下公式描述 `LitFM` 原方法。本文第 4 章[研究点二](../own-work/rp2-intent-guided-paper-recommendation.md)仅借鉴伪查询重建与 InfoNCE/重建联合训练目标，在第 3 章融合文献表示上进行候选投影与伪查询重建，不再重复执行原版的 1 层邻域均值聚合。

1. **初始特征与查询编码**：原版用冻结 `BERT-base-uncased` 编码节点 $z_i = LM(T_i) + LM(A_i) \in \mathbb{R}^{768}$，查询投影 $q_x = W^q LM(x) + b^q \in \mathbb{R}^{d_1}$。
2. **1 层邻居感知候选表示（Graph Augmentation）**：
   $$c_j = W^{c1} z_j + \frac{1}{|N(j)|}\sum_{k \in N(j)} W^{c2} z_k + b^c \in \mathbb{R}^{d_1}$$
3. **伪查询嵌入重建（Pseudo-Query Embedding）**：将引文边 $(i, j)$ 视为“源论文 $i$ 是目标论文 $j$ 的理想查询”，用 MLP 预测 $p_j = \operatorname{MLP}(c_j)$，通过 $\ell_1$ 重建损失 $\mathcal{L}_{\text{re}} = \sum_{(i,j)\in\mathcal{G}} \|z_i - p_j\|_1$ 迫使 $p_j$ 逼近施引论文 $z_i$。
4. **联合自监督对比损失与推理检索**：
   - 相似度定义：$\operatorname{sim}(i, j) = \cos(q_i, c_j + p_j)$；
   - 优化 $\mathcal{L}_{\text{nce}} + \mathcal{L}_{\text{re}}$（InfoNCE 每个正例配 10 个负例）；
   - 在线检索取增强余弦相似度 Top-$k$：$V_k(x) = \operatorname{argtop}_{n \in V} \cos(q_x, c_n + p_n)$。
   - **消融铁律**：移除伪查询 $p_j$ 或移除邻居聚合 $c_j$ 均会造成精度暴跌（Physics P@10 从 `0.832` 分别跌至 `0.643` 和 `0.141`）。
5. **多样性重排（抑制马太效应）**：按与主题中心向量的负余弦相似度排名 + 原相似度排名之和筛选。

## 2. LLM 多任务指令微调（Vicuna-7B/13B + LoRA）
- 混合节点级（标题生成、摘要补全）与边级（链接预测、引文推荐、引用句生成）5 类任务，LoRA（`rank=8, alpha=32`）微调，在推理 Prompt 中嵌入检索论文的标题/摘要作为 `Graph Augmentation`。
- **注意边界**：原版 `Citation Recommendation` 指令任务是在 **10 篇候选（1 正 + 9 负）** 中选 1 篇（输出序号），且输入为篇级 `Title + Abstract`，与百万库局部上下文精排的候选规模和输入粒度不同。
