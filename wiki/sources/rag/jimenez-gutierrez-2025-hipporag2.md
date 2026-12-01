---
title: "从事实三元组和段落种子传播查询相关性"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-01
source:
  - raw/literature/rag-pdf/2025_ICML_HippoRAG2.pdf
citekey: JimenezGutierrez2025HippoRAG2
tags:
  - literature
  - retrieval-augmented-generation
---

# From RAG to Memory: Non-Parametric Continual Learning for Large Language Models

Jiménez Gutiérrez 等，ICML 2025。方法示意图、表 2–3、附录的检索失败分析。 [本地 PDF](../../../raw/literature/rag-pdf/2025_ICML_HippoRAG2.pdf) · [发表页面](https://proceedings.mlr.press/v267/gutierrez25a.html)

## 研究问题

只按段落相似度检索，容易遗漏通过中间事实联系起来的材料。只在抽取的概念间传播，又可能损失原段落特有的上下文。HippoRAG 2 将段落及其短语一起纳入检索图。

## 输入、方法与预测目标

离线抽取三元组、构建短语和段落间的连接。查询时先匹配事实三元组，再由语言模型筛选。相关短语和原文段落以不同权重作为个性化 PageRank 的起点，传播后按段落得分检索原文。若筛选后没有可用三元组，系统回退到段落相似度检索。

## 实验与证据

表 3 报告前五个段落的召回率。在 2Wiki 上，HippoRAG 2 与 NV-Embed-v2 分别为 90.4 和 76.5，在 HotpotQA 上分别为 96.3 和 94.5。表 2 另行报告问答效果，可与候选召回情况对照。

## 适用范围与本论文的联系

第 2.3.2 节借此解释式（2-13）中种子分布的意义。知识图谱中的事实三元组与文献网络中的引用边承载不同信息，后者还需回到历史施引句理解其用途。[已有的研究点二文献笔记](jimenez-gutierrez-2025-hipporag2-recommendation.md) [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)

## 相关文献

- [按奖赏与边代价选择连通子图（G-Retriever）](he-2024-g-retriever.md)
- [基于 HippoRAG 2 等骨干比较多跳检索与桥接证据重排（BDTR）](guo-2026-bdtr.md)
