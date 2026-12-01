---
title: "面向异构学术图的类型感知注意力"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-01
source:
  - raw/literature/gnn-pdf/2020_WWW_HGT.pdf
citekey: Hu2020HGT
tags:
  - literature
  - scholarly-retrieval
---

# Heterogeneous Graph Transformer

Ziniu Hu、Yuxiao Dong、Kuansan Wang、Yizhou Sun，WWW，2020。原文定位见 §§3–5，表 1–3。[本地 PDF](../../../raw/literature/gnn-pdf/2020_WWW_HGT.pdf) · [来源页面](https://arxiv.org/abs/2003.01332)

## 研究问题与方法

HGT 根据源节点、关系和目标节点的类型计算注意力与消息变换，通过相对时间编码描述关系跨度，并使用面向异构图的小批量采样。输出节点表示后进行论文主题、发表场所等预测。

## 实验与证据

Open Academic Graph 约 1.79 亿个节点、22 亿余条边，实验区分全图和学科子图，按年份划分。表 2 报告领域及发表场所预测的 NDCG 与 MRR，比较去除类型或时间建模后的变体。

## 适用范围与本文关联

这是异构学术图表示的依据，不能把领域预测的排名指标解释为局部引文推荐结果。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)

同一论文的第 2 章技术笔记见[方法与原文依据](hu-2020-hgt-typed-messages.md)。
