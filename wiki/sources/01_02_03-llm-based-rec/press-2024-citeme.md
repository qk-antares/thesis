---
title: "检验语言模型能否还原科学论断的真实出处"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2024_NeurIPS_CiteME.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2024_NeurIPS_CiteME.md
citekey: Press2024CiteME
tags:
  - literature
  - scholarly-retrieval
---

# CiteME: Can Language Models Accurately Cite Scientific Claims?

Ori Press、Andreas Hochlehnert、Ameya Prabhu、Vishaal Udandarao、Ofir Press、Matthias Bethge，NeurIPS（Datasets and Benchmarks），2024。原文定位见 §§2–5，表 1–4。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2024_NeurIPS_CiteME.pdf) · [精读笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2024_NeurIPS_CiteME.md) · [来源页面](https://proceedings.neurips.cc/paper_files/paper/2024/file/0ef47f7b768e1a012e3d995ac8d8fac7-Paper-Datasets_and_Benchmarks_Track.pdf)

## 研究问题与方法

给出隐去引用的机器学习论文段落，要求输出原被引论文标题。比较闭卷模型与可搜索、阅读论文的 CiteAgent，并通过人工检索估计任务难度。

## 实验与证据

NeurIPS 数据与基准赛道论文。筛选后有 130 个样本，人工实验抽取其中 100 个，每题限时两分钟。指标是归属准确率。表 4 的同模型同提示对照中，GPT-4o 在有示例、无工具时为 7.6%，带搜索与阅读工具时为 35.3%。人工子样本为 69.7%。

## 适用范围与本文关联

测试集小且领域集中；原作者引用的论文也不是所有可支撑同一论述的论文的全集。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
