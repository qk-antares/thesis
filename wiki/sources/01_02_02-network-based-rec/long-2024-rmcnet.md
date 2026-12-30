---
title: "从同行评审中发现稿件漏引的论文"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2024_LRECCOLING_MissedCitations.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2024_LRECCOLING_MissedCitations.md
citekey: Long2024RMCNet
tags:
  - literature
  - scholarly-retrieval
---

# Recommending Missed Citations Identified by Reviewers: A New Task, Dataset and Baselines

Kehan Long、Shasha Li、Pancheng Wang、Chenlong Bao、Jintao Tang、Ting Wang，LREC-COLING，2024。原文定位见 §§3–6，表 1–3。[本地 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2024_LRECCOLING_MissedCitations.pdf) · [精读笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2024_LRECCOLING_MissedCitations.md) · [来源页面](https://aclanthology.org/2024.lrec-main.1196/)

## 研究问题与方法

国防科技大学团队从评审意见提取应补引的文献，构建 CitationR。RMCNet 同时编码投稿和已列参考文献，通过注意力学习哪些已有引用有助于找出漏引工作。

## 实验与证据

数据来自 ICLR 和 NeurIPS 的投稿及评审，表 1 区分总量与能辨认漏引的有效样本。原集与扩展候选集均用 MAP、MRR、NDCG、Recall@10。表 3 显示参考文献编码与汇聚方式影响效果。

## 适用范围与本文关联

标注限于评审明确指出的遗漏。适用于已有参考文献表的补全场景，与从零推荐整篇参考文献不同。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
