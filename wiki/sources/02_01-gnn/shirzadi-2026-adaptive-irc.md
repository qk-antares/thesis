---
title: "逐节点控制初始特征的保留比例"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_01-gnn/2026_AAAI_AdaptiveIRC.pdf
  - raw/literature/notes/02_01-gnn/2026_AAAI_AdaptiveIRC.md
citekey: Shirzadi2026AdaptiveIRC
tags:
  - literature
  - graph-representation-learning
---

# Adaptive Initial Residual Connections for GNNs with Theoretical Guarantees

Shirzadi、Safarpoor Dehkordi、Zehmakan，AAAI 2026，25392–25400 页。式（1）、图 2 和表 1。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2026_AAAI_AdaptiveIRC.pdf) · [精读笔记](../../../raw/literature/notes/02_01-gnn/2026_AAAI_AdaptiveIRC.md) · [发表页面](https://doi.org/10.1609/aaai.v40i30.39733)

## 研究问题

多层聚合可能削弱节点间的差异。若所有节点共享一个残差强度，也忽略了各节点从邻域借取信息的需求不同。

## 输入、方法与预测目标

对经归一化邻接矩阵聚合的上一层表示和初始节点特征分别作变换，通过对角矩阵及其补矩阵控制每个节点的混合比例。可从节点初始特征学习系数并跨层共享，也可按 PageRank 设置。作者分析表征的狄利克雷能量及其变化，对下游节点分类输出类别。

## 实验与证据

在 Cora、CiteSeer、PubMed、三张 WebKB 图、Chameleon、Squirrel、Actor 共九个图上预测节点标签，图的同配程度差异较大。图 2 按深度观察狄利克雷能量，表 1 报告十次实验的测试准确率和标准差。例如 Cora 上可学习版本为 80.1±1.0%，基于 PageRank 的版本为 80.7±0.4%。

## 适用范围与本论文的联系

作者给出的保证依赖传播算子、权重等数学条件；表征能量也不能直接换算为节点分类准确率。2.1.1 以该方法说明残差连接如何保留初始特征。 [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)
