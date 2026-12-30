---
title: "以共引句监督文献不同方面的匹配"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2022_NAACL_ASPIRE.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2022_NAACL_ASPIRE.md
citekey: Mysore2022ASPIRE
tags:
  - literature
  - scholarly-retrieval
---

# Multi-Vector Models with Textual Guidance for Fine-Grained Scientific Document Similarity

Sheshera Mysore、Arman Cohan、Tom Hope，NAACL，2022。原文定位见 §§3–5，表 1–2、附录 B。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2022_NAACL_ASPIRE.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2022_NAACL_ASPIRE.md) · [来源页面](https://aclanthology.org/2022.naacl-main.331/)

## 研究问题与方法

一对论文可在方法上相关而在结果上无关。ASPIRE 将摘要编码为句子向量集合，以共同引用两篇论文的句子提供弱监督，比较最佳句对匹配与最优传输的多句匹配，返回针对查询方面的文献排序。

## 实验与证据

CSFCube 提供背景、方法、结果三个方面的专家标注，另评估 RELISH、改写后的 TREC-COVID 和 SciDocs。表 1 按查询方面报告 MAP 和 NDCG；快速单匹配模型也有竞争力。

## 适用范围与本文关联

方面相似性与当前论断是否应引某文是不同标注。其监督设计说明施引句可表达两篇工作因何被联系起来。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
