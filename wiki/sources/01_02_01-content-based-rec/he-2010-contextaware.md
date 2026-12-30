---
title: "用历史施引语境估计篇级与位置级相关性"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2010_WWW_ContextAware.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2010_WWW_ContextAware.md
citekey: He2010ContextAware
tags:
  - literature
  - scholarly-retrieval
---

# Context-aware Citation Recommendation

Qi He、Jian Pei、Daniel Kifer、Prasenjit Mitra、C. Lee Giles，WWW，2010。原文定位见 §§3–6，尤其是 §6.1、图 5–7。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2010_WWW_ContextAware.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2010_WWW_ContextAware.md) · [来源页面](https://archives.iw3c2.org/www2010/proceedings/www/p421.pdf)

## 研究问题与方法

同一篇文献可在不同语境中被提到。以稿件题摘和引用位置前后各 50 个词构造查询，以既有施引上下文描述候选论文。非参数概率模型分别估计局部语境与文献的相关性，并可利用整篇稿件的信息排序。

## 实验与证据

CiteSeerX 中以 2008 年前的 456,787 篇去重论文构成历史库，含 1,810,917 个局部语境，以 2008 年初的 1,612 篇为测试稿件。屏蔽原有引文，分别考察篇级和位置级召回率、共引概率与 NDCG；原文第 6 节对照了候选范围和可用上下文。

## 适用范围与本文关联

恢复作者曾引用的论文不能穷尽可合理引用的作品。可用来解释 1.2.1 中两种查询粒度及早期统计匹配。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
