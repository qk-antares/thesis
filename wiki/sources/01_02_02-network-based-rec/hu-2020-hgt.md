---
title: "Hu et al. (2020) HGT: 面向异构学术图的类型感知注意力与消息计算"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_WWW_HGT.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2020_WWW_HGT.md
citekey: Hu2020HGT
tags:
  - literature
  - scholarly-retrieval
  - graph-representation-learning
---

# Heterogeneous Graph Transformer

Ziniu Hu、Yuxiao Dong、Kuansan Wang、Yizhou Sun，The Web Conference（WWW）2020。归档沿用工作区中的作者公开版 `arXiv:2003.01332v1`，引用条目对应 WWW 正式发表版本。原文定位见第 3–5 节、图 2、表 1–3。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2020_WWW_HGT.pdf) · [精读笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2020_WWW_HGT.md) · [发表页面](https://doi.org/10.1145/3366423.3380027)

## 研究问题

学术网络同时包含作者、论文、机构和发表场所等多类实体与关系。作者研究如何在不预先手工指定全部元路径的前提下，保留不同邻居节点及关系类型的异构语义，并刻画关系的时间跨度。

## 输入、方法与预测目标

- **类型感知注意力与消息传递**：输入为节点属性、节点类型及关系类型。针对每条入边，源节点与目标节点按各自类型分别映射为键和查询，按关系变换计算注意力，并以源类型、关系和目标类型三元组设置可学习先验系数。消息同样按源节点类型与边类型参数化变换，多头加权聚合后按目标节点类型更新表示。
- **相对时间编码与采样**：引入相对时间编码描述关系时间跨度，并设计面向大规模异构图的小批量采样策略（HGSampling）。输出节点表示后应用于论文主题/领域预测、发表场所预测与作者消歧等任务。

## 实验与证据

Open Academic Graph 全图约含 1.79 亿个节点、20 多亿条边（原稿亦统计约 22 亿余条边）。实验在全图以及计算机科学、医学学科子图上按论文发表年份划分，考察论文领域预测、场所预测及作者消歧。表 2 报告 NDCG 与 MRR 指标，并通过去除相对时间编码或类型建模的消融变体区分各自贡献。

## 适用范围与本论文的联系

论文实验面向包含多类实体与关系的学术图，预测任务和局部引文推荐的标签不同，不能将领域预测排名指标直接解释为局部引文推荐效果。本文 1.2.2 节将其作为异构学术网络表示的代表方法，2.1.2 节展开其单头边注意力公式；第 3 章的引文图则聚焦论文节点与有时序的有向引用交互。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md) · [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)

## 相关文献

- [邻居采样与聚合的基本形式（GraphSAGE）](../02_01-gnn/hamilton-2017-graphsage.md)
- [异构图中的元路径组合（HGDL）](../02_01-gnn/jin-2024-hgdl.md)
