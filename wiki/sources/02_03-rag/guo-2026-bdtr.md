---
title: "多跳检索中的桥接证据与上下文截断"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_03-rag/2026_EMNLP_BDTR.pdf
  - raw/literature/notes/02_03-rag/2026_EMNLP_BDTR.md
citekey: Guo2026BDTR
tags:
  - literature
  - retrieval-augmented-generation
---

# Beyond Static Retrieval: Opportunities and Pitfalls of Iterative Retrieval in GraphRAG

Guo 等，EMNLP 2026 主会。第 4–5 节、表 1–3。 [本地 PDF](../../../raw/literature/pdfs/02_03-rag/2026_EMNLP_BDTR.pdf) · [精读笔记](../../../raw/literature/notes/02_03-rag/2026_EMNLP_BDTR.md) · [发表页面](https://aclanthology.org/2026.emnlp-main.1897/)

## 研究问题

多轮检索可能扩大候选集合，却把连接两项事实的桥接文档留在靠后位置。取前几个结果作为生成上下文时，推理链仍可能缺少必要的连接。

## 输入、方法与预测目标

BDTR 用互补的推理提示辅助后续检索。在最后一轮，模型根据问题生成推理链，由验证器从候选中选出能够支撑该链的文档，再调整排序，让原先靠后的桥接材料有机会进入生成器。

## 实验与证据

作者在 HotpotQA、2WikiMultiHopQA 与 MuSiQue 上评测问答 EM、F1。表 2 固定 HippoRAG 2 骨干，对比 HotpotQA 的检索效果。采用 IRCoT 时 Recall@2 为 0.8300，采用 BDTR 时为 0.8925，两者的 Recall@5 分别为 0.9725 和 0.9815。

## 适用范围与本论文的联系

第 2.3.2 节借该实验说明候选池的覆盖情况与前列证据的可用性应分别考察。原文研究多跳问答，验证器额外调用语言模型，其效果与成本均受问题类型和检索骨干影响。 [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)
