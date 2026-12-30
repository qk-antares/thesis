---
title: "双编码器、内积检索与困难负例"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_03-rag/2020_EMNLP_DPR.pdf
  - raw/literature/notes/02_03-rag/2020_EMNLP_DPR.md
citekey: Karpukhin2020DPR
tags:
  - literature
  - retrieval-augmented-generation
---

# Dense Passage Retrieval for Open-Domain Question Answering

Karpukhin 等，EMNLP 2020。第 3–5 节、表 2。 [本地 PDF](../../../raw/literature/pdfs/02_03-rag/2020_EMNLP_DPR.pdf) · [精读笔记](../../../raw/literature/notes/02_03-rag/2020_EMNLP_DPR.md) · [发表页面](https://aclanthology.org/2020.emnlp-main.550/)

## 研究问题

开放域问答需要从数千万个段落中找出可能包含答案的材料。问题和答案段落可能使用不同词汇，词项重合程度不足以表示两者之间的语义联系。

## 输入、方法与预测目标

两个 BERT 编码器分别表示问题与段落，以内积打分。训练样本包含一个问题、正例段落和负例。同批其他问题的正例以及 BM25 召回的困难负例都可参与对比。部署时先编码全部段落并建索引，再按查询向量检索候选，供阅读器抽取答案。

## 实验与证据

表 2 的 Top-20 检索准确率统计前 20 个段落中至少一个包含答案的问题比例。在 Natural Questions 上，单数据集训练的 DPR 为 78.4%，BM25 为 59.1%。在 SQuAD 上，同一比较分别为 63.2% 和 68.8%。

## 适用范围与本论文的联系

式（2-10）和式（2-11）分别依据其双编码器打分与训练目标。上述评测采用答案字符串判断命中，引文推荐中的候选还需结合引用位置判断其用途。 [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)
