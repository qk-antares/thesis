---
title: "长短间隔的编码与特定节点对的历史"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_01-gnn/2025_NeurIPS_TAMI.pdf
  - raw/literature/notes/02_01-gnn/2025_NeurIPS_TAMI.md
citekey: Yu2025TAMI
tags:
  - literature
  - graph-representation-learning
---

# TAMI: Taming Heterogeneity in Temporal Interactions for Temporal Graph Link Prediction

Yu 等，NeurIPS 2025 主会。第 3 节、表 1–3、图 5 与附录 C.3。 [本地 PDF](../../../raw/literature/pdfs/02_01-gnn/2025_NeurIPS_TAMI.pdf) · [精读笔记](../../../raw/literature/notes/02_01-gnn/2025_NeurIPS_TAMI.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/aa963ac256590bb7ad5fc26c68229a3a-Abstract-Conference.html)

## 研究问题

节点对的互动频率和时间间隔差异较大。截取节点最近若干条记录时，两个端点过去的共同互动可能落在截取范围之外。

## 输入、方法与预测目标

输入为待预测的节点对、查询时刻及以往事件。LTE 在编码时对时间间隔作对数变换。LHA 另外取目标节点对的历史互动并聚合成关系表示，与底层时序编码器的两个端点表示共同用于预测。二者可以分别接入已有模型。

## 实验与证据

在 13 个经典事件数据集和三个较新的 TGB 数据集上比较。经典数据按时间作 70/15/15 划分，表 1 使用 AP 并分别构造随机、历史和归纳负例，TGB 表 2 使用 MRR。图 5 按两端是否出现在彼此最近交互中分组，表 3 分解时间编码与关系历史的贡献。附录 C.3 显示时间间隔分布较均衡时，单加 LTE 带来的提升较小。

## 适用范围与本论文的联系

本论文对引文按论文对去重，同一对端点反复互动的先验与往返消息、交易数据不同。2.1.3 只说明历史的统计单位及时间间隔影响所提取的信息。 [第 2.1 节草稿](../../../thesis/drafts/02_01_graph_representation_learning.md)
