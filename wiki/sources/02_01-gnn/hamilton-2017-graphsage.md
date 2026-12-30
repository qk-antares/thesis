---
title: "采样聚合与未见节点的表示"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-01
source:
  - raw/literature/pdfs/02_01-gnn/2017_NeurIPS_GraphSAGE.pdf
citekey: Hamilton2017GraphSAGE
tags:
  - literature
  - graph-representation-learning
---

# Inductive Representation Learning on Large Graphs

Hamilton、Ying、Leskovec，NeurIPS 2017。第 3 节算法 1 给出逐层采样和聚合，第 4 节表 1 给出归纳式分类结果。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2017_NeurIPS_GraphSAGE.pdf) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html)

## 研究问题

固定给训练节点分配一个可学习向量，难以处理训练之后出现的新节点。作者学习从节点特征与局部邻域生成表示的共享函数。

## 输入、方法与预测目标

输入为图和节点属性。先从目标节点递归采样固定数量的邻居，再从最外层向中心聚合。均值、池化与 LSTM 是文中的不同聚合器。典型更新先拼接中心表示与邻居摘要，再做线性变换、非线性激活和归一化。可按节点标签训练，也可用随机游走产生的共现节点对与负例学习嵌入。

## 实验与证据

在引文图上预测论文主题，在 Reddit 上预测帖子所属社区，在多张蛋白质相互作用图上预测节点功能。引文数据包含 302,424 个节点，2000–2004 年用于训练，2005 年的数据用于验证与测试。表 1 的监督式均值聚合在引文图上得到 0.820 的微平均 F1，仅使用原始特征为 0.575。F1 衡量标签预测的精确率与召回率。图 2 另比较训练与推理时间。

## 适用范围与本论文的联系

新节点需要具有可用属性或结构信息，均值聚合也可能丢失邻域内部的差异。2.1.1 采用算法 1 的均值拼接形式说明一层传播，式中省略输出归一化。[作者项目页](https://snap.stanford.edu/graphsage/) [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)

## 相关文献

- [邻居特征相异时的聚合与链接预测](zhu-2024-feature-heterophily.md)
- [深层传播中逐节点保留初始特征](shirzadi-2026-adaptive-irc.md)
