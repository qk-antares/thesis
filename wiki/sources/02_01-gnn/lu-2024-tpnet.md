---
title: "时间游走矩阵与节点对的相对表示"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_01-gnn/2024_NeurIPS_TPNet.pdf
  - raw/literature/notes/02_01-gnn/2024_NeurIPS_TPNet.md
citekey: Lu2024TPNet
tags:
  - literature
  - graph-representation-learning
---

# Improving Temporal Link Prediction via Temporal Walk Matrix Projection

Lu、Sun、Zhu、Lv，NeurIPS 2024 主会。第 2–3 节、图 2、表 1–2、第 6 节。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2024_NeurIPS_TPNet.pdf) · [精读笔记](../../../raw/literature/notes/02_01-gnn/2024_NeurIPS_TPNet.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ff7bf6014f7826da531aa50f4538ee19-Abstract-Conference.html)

## 研究问题

分别压缩两个端点的历史，可能忽略二者之间的多步连接。直接枚举时间游走或存储每对节点间的计数，计算和存储成本较高。

## 输入、方法与预测目标

以时间戳边流为输入，为每种游走长度构造矩阵，元素聚合两端点之间符合时间次序的游走。路径权重由各步相对于查询时刻的指数衰减权重相乘。用随机特征传播隐式维护矩阵投影，从节点表示中提取两端的相对编码，估计给定时刻的连边分数。

## 实验与证据

在 13 个时间图上按时间划分训练、验证、测试，使用 AP 与 ROC-AUC。前者衡量按分数排序后的平均精度，后者衡量正例排在负例前的能力。表 1 在已见节点、随机负采样条件下，TPNet 在 Wikipedia 的 AP 为 99.32±0.03，TGN 为 98.45±0.06（百分制）。表 2 做模块消融，效率实验另比较时间开销。

## 适用范围与本论文的联系

第 6 节指出矩阵构造需要事先选定，时间衰减可能不适合长程依赖很强的图。2.1.3 据此区分静态可达的路径与受时序约束的游走。 [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)
