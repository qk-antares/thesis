---
title: "根据局部语境和作者关系为候选标题评分"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2017_SIGIR_NCN.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2017_SIGIR_NCN.md
citekey: Ebesu2017NCN
tags:
  - literature
  - scholarly-retrieval
---

# Neural Citation Network for Context-Aware Citation Recommendation

Travis Ebesu、Yi Fang，SIGIR，2017。原文定位见 §§3–4，表 1–2。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2017_SIGIR_NCN.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2017_SIGIR_NCN.md) · [来源页面](https://www.cse.scu.edu/~yfang/NCN.pdf)

## 研究问题与方法

为使未见过的标题也能参与匹配，NCN 对上下文做时延卷积与最大池化，结合作者向量和注意力，用循环解码器估计真实候选标题各词的条件概率。排序对象是库中候选论文。

## 实验与证据

RefSeer 清洗后有 855,735 篇论文、4,549,267 条上下文配对，依 2013 年前、当年和以后分训练、验证与测试。前十位的 Recall、MAP、MRR、NDCG 均在表 1 报告，其中 Recall 为 0.2910。

## 适用范围与本文关联

作者信息和词表覆盖会影响推理。研究说明了标题解码概率如何用于排序，不能据此推断自由生成的标题一定存在。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
