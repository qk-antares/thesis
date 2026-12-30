---
title: "内容驱动的两阶段篇级引文推荐"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2018_NAACL_Citeomatic.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2018_NAACL_Citeomatic.md
citekey: Bhagavatula2018Citeomatic
tags:
  - literature
  - scholarly-retrieval
---

# Content-Based Citation Recommendation

Chandra Bhagavatula、Sergey Feldman、Russell Power、Waleed Ammar，NAACL，2018。原文定位见 §§3–5，表 1–4。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2018_NAACL_Citeomatic.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2018_NAACL_Citeomatic.md) · [来源页面](https://aclanthology.org/N18-1022/)

## 研究问题与方法

将待写稿件和候选的题摘映射为文献向量，先取近邻，再利用文本匹配特征训练判别排序器。训练中的已观察引文提供正例，难负例用于区分相似但未被引用的论文。

## 实验与证据

评测使用 DBLP、PubMed 和约七百万篇的 OpenCorpus。表 1 给出按年切分，表 2 比较 F1@20 与 MRR，表 3 考察难负例和交叉特征。加入作者等元数据会提高自引论文排名。

## 适用范围与本文关联

以历史参考文献为标签会奖励自引。适用于比较召回与重排的分工，不能从篇级 F1 直接判断位置级匹配。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
