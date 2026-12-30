---
title: "基于历史邻域和时间差的归纳式图表示"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-01
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_ICLR_TGAT.pdf
citekey: Xu2020TGAT
tags:
  - literature
  - scholarly-retrieval
---

# Inductive Representation Learning on Temporal Graphs

Da Xu、Chuanwei Ruan、Evren Korpeoglu、Sushant Kumar、Kannan Achan，ICLR，2020。原文定位见 §§3–4，表 1–4。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2020_ICLR_TGAT.pdf) · [来源页面](https://arxiv.org/abs/2002.07962)

## 研究问题与方法

图的邻域随时间变化。TGAT 只聚合查询时刻之前的邻居，将可学习的连续时间编码与特征组合，经注意力生成时刻相关的表示，用于预测后续交互或节点状态。

## 实验与证据

Reddit、Wikipedia 和工业交互数据按时间切分，比较已见和未见节点。表 1–2 用准确率和平均精度 AP 评估未来边，表 3 用 AUC 评估动态节点分类，另比较固定与可学时间编码。

## 适用范围与本文关联

原始实验并非引文推荐。1.2.2 只引用其针对时序邻域的建模机制，具体文献场景另由 TGN-TRec 支撑。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
