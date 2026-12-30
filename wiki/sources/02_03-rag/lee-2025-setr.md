---
title: "面向互补证据的段落集合选择"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_03-rag/2025_ACL_SetR.pdf
  - raw/literature/notes/02_03-rag/2025_ACL_SetR.md
citekey: Lee2025SetR
tags:
  - literature
  - retrieval-augmented-generation
---

# Shifting from Ranking to Set Selection for Retrieval Augmented Generation

Lee 等，ACL 2025 长文。第 3–4 节、表 1–2。 [本地 PDF](../../../raw/literature/pdfs/02_03-rag/2025_ACL_SetR.pdf) · [精读笔记](../../../raw/literature/notes/02_03-rag/2025_ACL_SetR.md) · [发表页面](https://aclanthology.org/2025.acl-long.861/)

## 研究问题

多跳问答需要几个段落分别支撑不同推理步骤。即使单项打分准确，截取固定数量的高分段落也可能反复提供同一个事实，遗漏另一项必要条件。

## 输入、方法与预测目标

SetR 一次读取问题和若干候选，生成入选段落的编号。作者比较直接选择、同时生成推理步骤，以及增加信息需求识别的版本。各问题可以返回不同数量的材料，再由问答模型根据所选集合生成结果。

## 实验与证据

表 1 从 BM25 或 BGE 排名前 20 的段落中选择上下文，在 HotpotQA、2WikiMultiHopQA、MuSiQue 和 MultiHopRAG 上评测。使用 BGE 时，带推理和信息需求识别的 SetR 平均选取 2.91 段，表中固定截断的排序方法每题取 5 段。

## 适用范围与本论文的联系

第 2.3.1 节据此区分单条材料的相关性与集合是否覆盖问题所需的依据。集合选择只能使用已召回的段落，解释结果时还应交代初始候选范围。 [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)
