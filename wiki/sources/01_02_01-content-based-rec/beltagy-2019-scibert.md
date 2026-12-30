---
title: "科学语料预训练与领域词表"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2019_EMNLP_SciBERT.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2019_EMNLP_SciBERT.md
citekey: Beltagy2019SciBERT
tags:
  - literature
  - scholarly-retrieval
---

# SciBERT: A Pretrained Language Model for Scientific Text

Iz Beltagy、Kyle Lo、Arman Cohan，EMNLP，2019。原文定位见 §§2–5，表 1–2。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2019_EMNLP_SciBERT.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2019_EMNLP_SciBERT.md) · [来源页面](https://aclanthology.org/D19-1371/)

## 研究问题与方法

从科学论文全文学习领域语言表示，比较通用与科学词表、冻结向量与任务微调。模型输出上下文化的词表示，由序列标注、分类或句法预测头输出相应任务结果。

## 实验与证据

预训练语料为 Semantic Scholar 抽取的 114 万篇论文、约 31.7 亿词元，计算机与生物医学分别占 18% 和 82%。表 1–2 比较不同领域任务的 F1 和依存分析的 LAS/UAS，多个任务优于通用 BERT。

## 适用范围与本文关联

预训练目标不含推荐排序，原论文的任务成绩不能当成引文推荐效果。1.2.1 引用此文说明 HAtten 重排器的编码器来源。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)

## 相关文献

- [领域语料与任务语料上的继续预训练（DAPT）](../02_02-pretrain-llm/gururangan-2020-dapt.md)
- [按研究方面学习科学摘要的表示（SemCSE-Multi）](../02_02-pretrain-llm/brinner-2026-semcse-multi.md)
