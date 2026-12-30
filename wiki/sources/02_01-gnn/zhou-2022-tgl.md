---
title: "时序邻居采样、节点记忆与批量更新"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-01
source:
  - raw/literature/pdfs/02_01-gnn/2022_PVLDB_TGL.pdf
citekey: Zhou2022TGL
tags:
  - literature
  - graph-representation-learning
---

# TGL: A General Framework for Temporal GNN Training on Billion-Scale Graphs

Zhou 等，PVLDB 15(8)，1572–1580 页。第 2.1–2.2 节式（1）–（4）、图 2、表 3–6。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2022_PVLDB_TGL.pdf) · [发表页面](https://www.vldb.org/pvldb/vol15/p1572-zhou.pdf)

## 研究问题

时间邻居采样、跨事件记忆更新和批内时间依赖使普通图训练难以直接扩展到大规模事件流。作者建立统一训练框架以复现和比较多种时序模型，包括 TGN。

## 输入、方法与预测目标

给定按时间记录的边事件和特征，Temporal-CSR 从历史边中采样；邮箱保留端点消息，更新器聚合已有消息并更新记忆。消息传递模块利用可见的记忆与邻接信息计算动态表示，再做链接预测或动态节点分类。图 2 交代当前批次预测与为后续批次写入消息之间的顺序。框架还比较较大批次造成的记忆滞后。

## 实验与证据

除 Wikipedia、Reddit、MOOC、LastFM 四组较小事件流外，还在 GDELT 和 MAG 上测试。表 3 的 MAG 约含 1.22 亿节点和 13 亿条时序边。表 5 比较链接预测平均精度 AP 和每轮训练时间；在 Wikipedia 的 TGN 配置，原实现为 98.34 AP 和 17.7 秒，TGL 为 99.62 AP 和 2.1 秒（AP 为百分制）。计算时间与硬件、批量及采样条件相关。

## 适用范围与本论文的联系

同一批次的后续交互可能读到滞后的状态，需区分按事件的理论更新顺序和批训练实现。2.1.3 引用此处的正式复现，TGN 模型原作者为 Rossi 等；原作属于 ICML 2020 的 GRL+ 研讨会。[TGN 原作笔记](../01_02_02-network-based-rec/rossi-2020-tgn.md) · [研讨会原文](https://grlplus.github.io/papers/58.pdf) [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)
