---
title: "多条元路径的组合与标签分布学习"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_01-gnn/2024_NeurIPS_HGDL.pdf
  - raw/literature/notes/02_01-gnn/2024_NeurIPS_HGDL.md
citekey: Jin2024HGDL
tags:
  - literature
  - graph-representation-learning
---

# HGDL: Heterogeneous Graph Label Distribution Learning

Jin、Lian、He、Zhu，NeurIPS 2024 主会。第 3–5 节，第 6 节表 1–2，补充材料表 4。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2024_NeurIPS_HGDL.pdf) · [精读笔记](../../../raw/literature/notes/02_01-gnn/2024_NeurIPS_HGDL.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/47eb2874a790d5b1f554b9bb93b3de9d-Abstract-Conference.html)

## 研究问题

同一名作者可横跨多个研究领域，单一类别难以刻画其研究方向的分布。不同元路径表征的结构也可能与节点属性有不同程度的一致性。

## 输入、方法与预测目标

输入包括异构图、目标节点属性、选定元路径与训练节点的标签分布。先用注意力融合不同路径的拓扑，再考虑节点内容和路径拓扑的一致性学习表示。用 KL 散度及附加约束训练，最后为目标节点输出各标签的概率。

## 实验与证据

作者在既有图上构造 DRUG、ACM、DBLP、YELP、URBAN 五组标签分布任务。DBLP 含 27,325 个节点、148,246 条边，标签对应数据库、数据挖掘、人工智能和信息检索四个领域。五次重复实验中，表 2 的 DBLP 测试 KL 散度为 0.057，去掉拓扑融合模块为 0.070，越低越好。其余指标为余弦距离、Canberra 距离、Chebyshev 距离、Clark 距离（均越低越好）及交集得分（越高越好）。

## 适用范围与本论文的联系

作者指出 Canberra 与 Clark 距离上的改善有限，实验中的目标分布来自对已有图的再构造。2.1.2 借其说明元路径的选择与组合如何改变表示所依赖的结构。 [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)
