---
title: "保留引用方向与施引语境的文献表示"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2018_ACL_HyperDoc2Vec.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2018_ACL_HyperDoc2Vec.md
citekey: Han2018HyperDoc2Vec
tags:
  - literature
  - scholarly-retrieval
---

# hyperdoc2vec: Distributed Representations of Hypertext Documents

Jialong Han、Yan Song、Wayne Xin Zhao、Shuming Shi、Haisong Zhang，ACL，2018。原文定位见 §§3–5，表 3–6。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2018_ACL_HyperDoc2Vec.pdf) · [精读笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2018_ACL_HyperDoc2Vec.md) · [来源页面](https://aclanthology.org/P18-1222/)

## 研究问题与方法

为每篇论文学习输入和输出两个角色的表示，把施引文档与引用位置的词用于预测被引文档，通过负采样训练。词、施引方和被引方的向量可组合用于局部匹配。

## 实验与证据

NIPS、ACL Anthology 和 DBLP 三个全文集合按时间划分，DBLP 有 649,114 篇。表 4–5 报告分类宏、微 F1，表 6 比较前十位 Recall、MAP、MRR 和 nDCG。角色和初始化的选择影响两类任务。

## 适用范围与本文关联

从已观测引文语境学习的方向表示未显式维护连续时间状态。适合说明边方向与上下文的价值。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
