---
title: "特征相异邻居与链接解码器"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_01-gnn/2024_NeurIPS_FeatureHeterophily.pdf
  - raw/literature/notes/02_01-gnn/2024_NeurIPS_FeatureHeterophily.md
citekey: Zhu2024FeatureHeterophily
tags:
  - literature
  - graph-representation-learning
---

# On the Impact of Feature Heterophily on Link Prediction with Graph Neural Networks

Zhu 等，NeurIPS 2024 主会。第 3–5 节解释特征异配与编码、解码的关系，第 6 节表 1 和附录 A 给出实证比较。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2024_NeurIPS_FeatureHeterophily.pdf) · [精读笔记](../../../raw/literature/notes/02_01-gnn/2024_NeurIPS_FeatureHeterophily.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/79353864175b6b8c3d073cde84d7014a-Abstract-Conference.html)

## 研究问题

链路预测常假设相连节点有相似特征，但商品搭配、跨类关系和部分文献引文可能连接不同对象。作者考察这种情况下聚合与解码方式如何影响排序。

## 输入、方法与预测目标

输入为节点属性、训练边和待打分的节点对。作者定义以端点特征相似程度区分的同配、异配任务，分析点积或可学习解码器，并比较中心特征与邻居特征分开变换与混合聚合的差别。输出是候选边的分数，用真实边及负例训练和评估。

## 实验与证据

比较合成图及六个真实网络。表 1 的 ogbl-citation2 约有 293 万节点、3,039 万条边；SAGE 配点积时 MRR 为 71.39，配 MLP 为 83.67（百分制）。MRR 对正确候选的倒数排名求平均。ogbl-collab 用 Hits@50，其余表列数据用 MRR。分桶实验还区分端点特征相似度与节点度数。

## 适用范围与本论文的联系

理论分析对输入特征、图生成和解码器作了特定假设；不同数据集上的模型排序会变化。2.1.1 据此解释为何不能只从边的存在推出端点主题相似。 [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)
