---
title: "检索结果作为生成模型的潜变量"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_03-rag/2020_NeurIPS_RAG.pdf
  - raw/literature/notes/02_03-rag/2020_NeurIPS_RAG.md
citekey: Lewis2020RAG
tags:
  - literature
  - retrieval-augmented-generation
---

# Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

Lewis 等，NeurIPS 2020。图 1、第 2 节、表 1–2。 [本地 PDF](../../../raw/literature/pdfs/02_03-rag/2020_NeurIPS_RAG.pdf) · [精读笔记](../../../raw/literature/notes/02_03-rag/2020_NeurIPS_RAG.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)

## 研究问题

知识密集型任务常需利用训练后才检索到的事实。作者将维基百科段落索引与生成模型相连，研究模型如何在只有任务输入与目标输出的条件下学习检索并使用文本。

## 输入、方法与预测目标

查询编码器从静态段落索引中找出候选，BART 分别读取查询和各个候选。RAG-Sequence 先求给定单篇文本时整个输出序列的概率，再按检索权重求和。RAG-Token 则在同一批候选上逐词元求加权和。训练时更新查询编码器和生成器，固定段落编码器，可沿用原索引。

## 实验与证据

表 1 在 Natural Questions 开放域问答上报告答案完全匹配率（EM）。RAG-Sequence 为 44.5，RAG-Token 为 44.1，表中 DPR 问答系统为 41.5。表 2 还给出生成和事实核验任务的结果。

## 适用范围与本论文的联系

式（2-12）采用序列级边缘化。模型生成正确答案与检索到直接支持该答案的原文是两项可分别检查的结果。需要交代论文出处的推荐任务还应保留文献标识。 [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)

## 相关文献

- [生成前逐个判断段落相关性（RankRAG）](yu-2024-rankrag.md)
- [按问题所需证据选择一组互补段落（SetR）](lee-2025-setr.md)
