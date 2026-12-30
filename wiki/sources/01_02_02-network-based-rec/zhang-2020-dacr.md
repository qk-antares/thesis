---
title: "结合章节和已有引文的双注意力局部推荐"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_COLING_DualAttention.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2020_COLING_DualAttention.md
citekey: Zhang2020DACR
tags:
  - literature
  - scholarly-retrieval
---

# Dual Attention Model for Citation Recommendation

Yang Zhang、Qiang Ma，COLING，2020。原文定位见 §§3–5，表 1–2。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2020_COLING_DualAttention.pdf) · [精读笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2020_COLING_DualAttention.md) · [来源页面](https://aclanthology.org/2020.coling-main.283/)

## 研究问题与方法

DACR 将局部词、所在章节与稿件中已有的其他引用作为输入。自注意力学习局部词和结构上下文的联系，加性注意力聚合重要信息，输出被引文献的排序。

## 实验与证据

DBLP 含 649,114 篇，ACL Anthology 含 20,408 篇。表 1 按时间与章节列出划分，表 2 报告前十位 Recall、MAP、MRR 与 nDCG。比较章节信息和两种注意力的贡献。

## 适用范围与本文关联

这里的结构上下文指同一稿件中的其他引文；章节与词权重均不能直接充当人工标注的引用意图。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
