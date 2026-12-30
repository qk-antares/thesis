---
title: "以真实调研问题比较论文检索与重排"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-01
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2024_EMNLP_LitSearch.pdf
citekey: Ajith2024LitSearch
tags:
  - literature
  - scholarly-retrieval
---

# LitSearch: A Retrieval Benchmark for Scientific Literature Search

Anirudh Ajith、Mengzhou Xia、Alexis Chevalier、Tanya Goyal、Danqi Chen、Tianyu Gao，EMNLP，2024。原文定位见 §§2–4，表 2–3。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2024_EMNLP_LitSearch.pdf) · [来源页面](https://aclanthology.org/2024.emnlp-main.840/)

## 研究问题与方法

从施引段落生成问题并经人工检查，另请论文作者直接出题。给定自然语言问题，在学术论文语料中检索，并比较纯检索与加入大模型重排的结果。

## 实验与证据

597 个问题含 351 个由施引段落构造、246 个作者撰写的问题，检索库有 64,183 篇。表 3 区分宽泛与具体问题，报告 Recall@5 和 Recall@20；较强稠密检索器经重排后仍有增益。

## 适用范围与本文关联

作者提出的调研问题与原文本中的引用位置不同。模型在此处的增益不能直接外推到局部引文推荐。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
