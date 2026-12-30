---
title: "用同一语言模型筛选上下文与生成回答"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_03-rag/2024_NeurIPS_RankRAG.pdf
  - raw/literature/notes/02_03-rag/2024_NeurIPS_RankRAG.md
citekey: Yu2024RankRAG
tags:
  - literature
  - retrieval-augmented-generation
---

# RankRAG: Unifying Context Ranking with Retrieval-Augmented Generation in LLMs

Yu 等，NeurIPS 2024。第 3–4 节、表 1–3。 [本地 PDF](../../../raw/literature/pdfs/02_03-rag/2024_NeurIPS_RankRAG.pdf) · [精读笔记](../../../raw/literature/notes/02_03-rag/2024_NeurIPS_RankRAG.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/db93ccb6cf392f352570dd5af0a223d3-Abstract-Conference.html)

## 研究问题

第一阶段召回的文本可能仅与问题主题相近。将这些文本一并放入上下文，会占用输入空间，也增加生成器选取有效证据的难度。

## 输入、方法与预测目标

指令微调同时使用段落相关性判断和问答样例。推理时，检索器先返回较大的候选集，语言模型对每个问题和段落给出相关性判断，以生成 True 的概率排序。随后将排在前列的段落放入同一模型的生成上下文，预测最终答案。

## 实验与证据

作者在九项通用领域及五项生物医学基准上评测。表 2 中，8B 版本在 Natural Questions 的 EM 为 50.6，在 HotpotQA 的 EM 和 F1 分别为 35.3 和 46.7。表 3 通过删减训练数据考察不同监督的作用。

## 适用范围与本论文的联系

第 2.3.1 节借此说明召回数量和生成器可读取的数量可以分别设置。逐段相关性判断的开销随候选数增加，单项得分也没有直接刻画两段证据的信息重叠。 [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)
