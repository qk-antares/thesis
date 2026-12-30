---
title: "结合节点内容与结构的个性化引文推荐"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2018_AAAI_GANHBNR.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2018_AAAI_GANHBNR.md
citekey: Cai2018GANHBNR
tags:
  - literature
  - scholarly-retrieval
---

# Generative Adversarial Network Based Heterogeneous Bibliographic Network Representation for Personalized Citation Recommendation

Xiaoyan Cai、Junwei Han、Libin Yang，AAAI，2018。原文定位见 实验部分，表 1–3。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2018_AAAI_GANHBNR.pdf) · [精读笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2018_AAAI_GANHBNR.md) · [来源页面](https://cdn.aaai.org/ojs/12037/12037-13-15565-1-2-20201228.pdf)

## 研究问题与方法

西北工业大学团队将异构书目网络中的不同节点映射到共同表示空间，以生成对抗学习融合内容与关系。将稿件题摘、作者等信息用于候选匹配，分别检验是否纳入作者偏好。

## 实验与证据

AAN 按 2013 年分界，训练 11,197 篇、测试 1,358 篇。DBLP 子集训练 33,016 篇、测试 3,172 篇。表 1–2 比较 MAP、MRR 与 Recall@20 至 @100；个性化版本在论文的比较设置中表现更好。

## 适用范围与本文关联

输入包含作者信息，匿名稿件或缺乏历史记录时需另行评估。适合作为国内团队以异构图做篇级推荐的代表作。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
