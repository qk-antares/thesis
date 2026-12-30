---
title: "从施引语句辨认背景、方法与结果比较意图"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2019_NAACL_SciCite.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2019_NAACL_SciCite.md
citekey: Cohan2019SciCite
tags:
  - literature
  - scholarly-retrieval
---

# Structural Scaffolds for Citation Intent Classification in Scientific Publications

Arman Cohan、Waleed Ammar、Madeleine van Zuylen、Field Cady，NAACL，2019。原文定位见 §§2–5，表 1–4。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2019_NAACL_SciCite.pdf) · [精读笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2019_NAACL_SciCite.md) · [来源页面](https://aclanthology.org/N19-1361/)

## 研究问题与方法

引文边只表示两篇论文之间存在引用。作者以施引句为输入，同时学习预测引用所在章节及句子是否需要引用，用这两个辅助任务改进主任务的意图分类。

## 实验与证据

SciCite 涵盖计算机与医学领域，6,627 篇论文中有 11,020 条实例，另在 ACL-ARC 上单独评测以考察不同标注体系下的表现。表 3–4 按宏 F1 比较基线和支架任务消融，完整模型在 SciCite 上为 84.0。

## 适用范围与本文关联

意图标签描述已发生引用的作用，不能直接作为未引用候选的相关性真值。可用于解释推荐时为何应关注边的施引语境。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
