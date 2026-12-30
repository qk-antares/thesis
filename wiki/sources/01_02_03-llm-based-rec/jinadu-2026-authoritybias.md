---
title: "固定文献内容后检验大模型的权威偏好"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2026_EMNLP_AuthorityBias.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2026_EMNLP_AuthorityBias.md
citekey: Jinadu2026AuthorityBias
tags:
  - literature
  - scholarly-retrieval
---

# Authority Bias in Conversational Search Engines for Academic Paper Recommendation.

Uthman Jinadu、Parsa Ghazvinian、Anjila Budathoki、Benjamin M. Ampel、Rajshekhar Sunderraman、Yi Ding，EMNLP，2026。原文定位见 §§4–5，表 2–4。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2026_EMNLP_AuthorityBias.pdf) · [精读笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2026_EMNLP_AuthorityBias.md) · [来源页面](https://aclanthology.org/2026.emnlp-main.1069/)

## 研究问题与方法

固定标题、摘要与候选顺序，交换或抬高声望等元数据，要求模型从给定论文中选一篇。通过反事实干预考察元数据是否影响选择，并比较不同强度的去偏提示。

## 实验与证据

25 个计算机主题、250 个查询，每题 10 篇候选。对 8 个模型比较首选改变率、向高声望候选偏移的方向等指标；说明文字提及权威信息的频率与实际选择变化有差异。

## 适用范围与本文关联

研究范围是单轮、给定列表的首选判断，不包含全库召回。适合用于分析大模型重排时元数据引入的偏差。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
