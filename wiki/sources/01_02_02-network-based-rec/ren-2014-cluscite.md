---
title: "在异构学术网络中按兴趣群组学习相关性与权威性"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2014_KDD_ClusCite.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2014_KDD_ClusCite.md
citekey: Ren2014ClusCite
tags:
  - literature
  - scholarly-retrieval
---

# ClusCite: Effective Citation Recommendation by Information Network-Based Clustering

Xiang Ren、Jialu Liu、Xiao Yu、Urvashi Khandelwal、Quanquan Gu、Lidan Wang、Jiawei Han，KDD，2014。原文定位见 §§3–4，表 1–3 与推荐实验。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2014_KDD_ClusCite.pdf) · [精读笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2014_KDD_ClusCite.md) · [来源页面](https://hanj.cs.illinois.edu/pdf/kdd14_xren.pdf)

## 研究问题与方法

以论文、作者、发表地等实体及其关系构网，联合学习对象的软群组归属、各群组的相关性特征权重与相对权威性。给定稿件后，按其所涉及的群组为候选文献打分。

## 实验与证据

DBLP 和 PubMed 实验子网分别包含 137,298 与 100,215 篇论文。表 3 给出网络规模，后续实验用 Recall@M 和 MRR 衡量找回原引文及首个命中的排名。DBLP 上相对最强基线的 Recall@50 提升 17.68%。

## 适用范围与本文关联

群组权威性从已有关系归纳。不能由此判断某一条历史引用在方法或背景论证中的用途。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
