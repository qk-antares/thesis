---
title: "按任务形式评测并适配科学文献表示"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2023_EMNLP_SciRepEval.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2023_EMNLP_SciRepEval.md
citekey: Singh2023SciRepEval
tags:
  - literature
  - scholarly-retrieval
---

# SciRepEval: A Multi-Format Benchmark for Scientific Document Representations

Amanpreet Singh、Mike D'Arcy、Arman Cohan、Doug Downey、Sergey Feldman，EMNLP，2023。原文定位见 §§3–6，表 1–3。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2023_EMNLP_SciRepEval.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2023_EMNLP_SciRepEval.md) · [来源页面](https://aclanthology.org/2023.emnlp-main.338/)

## 研究问题与方法

单一向量可能无法同时适合分类和检索。基准按分类、回归、近邻排序、临时查询检索划分任务；SPECTER2 比较共享表示与按任务形式增加控制码或适配器的训练方案。

## 实验与证据

24 项任务中 8 项为新增，表 1 逐项列出训练与测试规模。指标随任务而变，包括宏 F1、相关系数、MAP 和 nDCG。表 2–3 比较训练内外任务及控制码迁移，显示按形式适配的收益。

## 适用范围与本文关联

多任务汇总分不是引文推荐准确率。可据此区分用于文献表示评测和用于写作位置推荐评测的指标。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
