---
title: "学习施引上下文到被引论文的条件概率"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2015_AAAI_NPM.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2015_AAAI_NPM.md
citekey: Huang2015NPM
tags:
  - literature
  - scholarly-retrieval
---

# A Neural Probabilistic Model for Context Based Citation Recommendation

Wenyi Huang、Zhaohui Wu、Chen Liang、Prasenjit Mitra、C. Lee Giles，AAAI，2015。原文定位见 实验部分，表 1–3。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2015_AAAI_NPM.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2015_AAAI_NPM.md) · [来源页面](https://clgiles.ist.psu.edu/pubs/AAAI2015-neural-probabilistic.pdf)

## 研究问题与方法

上下文与被引论文标题未必共享词项。用局部词向量构造上下文表示，训练多层神经概率模型预测被引论文，并通过噪声样本估计大候选空间中的学习目标。推理时按给定上下文的条件得分返回论文。

## 实验与证据

2013 年 10 月的 CiteSeer 快照含 1,017,457 篇论文、10,760,318 条上下文配对。在作者的测试设置中 Recall@10 为 35.37%，表 1 同时报告前十位的 MRR、MAP 与 nDCG；表 2–3 比较噪声采样和表示维度。

## 适用范围与本文关联

被引论文的身份参与参数学习。该结果不能说明系统能仅凭标题推荐训练中从未出现的候选。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
