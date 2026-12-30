---
title: "以引文三元组监督篇级文本编码"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2020_ACL_SPECTER.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2020_ACL_SPECTER.md
citekey: Cohan2020SPECTER
tags:
  - literature
  - scholarly-retrieval
---

# SPECTER: Document-level Representation Learning using Citation-informed Transformers

Arman Cohan、Sergey Feldman、Iz Beltagy、Doug Downey、Daniel Weld，ACL，2020。原文定位见 §§2、4–6，表 1–2。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2020_ACL_SPECTER.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2020_ACL_SPECTER.md) · [来源页面](https://aclanthology.org/2020.acl-main.207/)

## 研究问题与方法

科学文本预训练缺少文献之间的相关性信号。SPECTER 将标题、摘要编码为一个向量，以直接引文为正例，以随机论文或引用的引用为负例，优化三元组间隔损失。训练后只需候选文本即可计算表示。

## 实验与证据

训练约 68.4 万组三元组，验证约 14.5 万组。SciDocs 七项评测涵盖分类、用户活动、引文和推荐，使用 F1、MAP、NDCG 等任务指标。表 2 对照去除难负例等设置。

## 适用范围与本文关联

一篇文章由单向量表示，难以指定只比较背景或方法。引文图用作训练监督，与推理时传播图消息应予区分。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
