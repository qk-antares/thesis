---
title: "跨领域难候选评测与词项检索基线"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2022_SDP_ArticleEncoders.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2022_SDP_ArticleEncoders.md
citekey: Medic2022MDCR
tags:
  - literature
  - scholarly-retrieval
---

# Large-scale Evaluation of Transformer-based Article Encoders on the Task of Citation Recommendation

Zoran Medić、Jan Šnajder，Workshop on Scholarly Document Processing，2022。原文定位见 §§3–4，表 1–4。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2022_SDP_ArticleEncoders.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2022_SDP_ArticleEncoders.md) · [来源页面](https://aclanthology.org/2022.sdp-1.3/)

## 研究问题与方法

比较 BM25 和科学文本 Transformer 编码器，在扩大候选范围以及更换负例来源后重新评估。MDCR 从词项检索、稠密检索、引文图、热门与随机论文等来源构造候选。

## 实验与证据

覆盖 19 个 MAG 学科，每个学科 200 个查询，每个查询含 5 篇被引论文与 60 个负例，共 247,000 对。表 1–4 区分全库、领域内及构造的候选池，报告 MAP、NDCG 和不同深度的 Recall。BM25 在若干设置中仍有竞争力。

## 适用范围与本文关联

论文发表于 Scholarly Document Processing 专题研讨会。作为候选池构造对比较结论有影响的直接证据使用，各设置中的名次不能混用。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
