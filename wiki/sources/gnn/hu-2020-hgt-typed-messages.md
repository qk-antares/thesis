---
title: "按节点与边类型计算注意力和消息"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-01
source:
  - raw/literature/gnn-pdf/2020_WWW_HGT.pdf
citekey: Hu2020HGT
tags:
  - literature
  - graph-representation-learning
---

# Heterogeneous Graph Transformer

Hu、Dong、Wang、Sun，The Web Conference 2020。归档沿用工作区中的作者公开版 arXiv:2003.01332v1，引用条目对应 WWW 正式发表版本。原文第 3 节、图 2 和表 2。 [本地 PDF](../../../raw/literature/gnn-pdf/2020_WWW_HGT.pdf) · [发表页面](https://doi.org/10.1145/3366423.3380027)

## 研究问题

学术网络同时包含作者、论文、机构和发表场所。作者研究如何在不预先指定全部元路径的情况下保留不同邻居及关系的语义。

## 输入、方法与预测目标

输入为节点属性、类型及关系类型。针对每条入边，源和目标节点按各自类型求键、查询，按关系变换计算注意力，并以源类型、关系和目标类型组成的三元组设置先验系数。消息也按源节点类型与边类型变换。各头分别加权聚合，再按目标节点类型更新。相对时间编码和异构子图采样是原文另行设计的模块。

## 实验与证据

Open Academic Graph 全图约有 1.79 亿节点及 20 多亿条边。作者在全图和计算机科学、医学子图上按论文年份划分，考察论文领域预测、场所预测及作者消歧。表 2 报告 NDCG 和 MRR，分别强调前列预测的等级与正确候选的倒数排名，并用变体区分相对时间编码及类型建模的贡献。

## 适用范围与本论文的联系

论文实验面向带多类实体与关系的学术图，预测任务和引文推荐的标签不同。2.2.2 仅展开单头边注意力；第 3 章的引文图使用论文节点和有时序的有向引用。[已有任务笔记](hu-2020-hgt.md) [第 2.2 节草稿](../../../thesis/drafts/02_02_graph_representation_learning.md)

## 相关文献

- [邻居采样与聚合的基本形式（GraphSAGE）](hamilton-2017-graphsage.md)
- [异构图中的元路径组合（HGDL）](jin-2024-hgdl.md)
