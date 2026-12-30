---
title: "兼顾相关性与连通性的证据子图"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_03-rag/2024_NeurIPS_GRetriever.pdf
  - raw/literature/notes/02_03-rag/2024_NeurIPS_GRetriever.md
citekey: He2024GRetriever
tags:
  - literature
  - retrieval-augmented-generation
---

# G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering

He 等，NeurIPS 2024。第 5 节、式（7）–（8）、表 3。 [本地 PDF](../../../raw/literature/pdfs/02_03-rag/2024_NeurIPS_GRetriever.pdf) · [精读笔记](../../../raw/literature/notes/02_03-rag/2024_NeurIPS_GRetriever.md) · [发表页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/efaf1c9726648c8ba363a5c927440529-Abstract-Conference.html)

## 研究问题

文本属性图往往超过语言模型的输入长度。按相似度分别保留节点和边虽然能压缩输入，却容易丢失连接两个相关实体所需的中间节点。

## 输入、方法与预测目标

输入是问题和带有文本属性的图。先用向量表示检索与问题相关的节点和边，再按照相关程度分配奖赏，求解带奖赏的斯坦纳树问题。每条边引入一定代价以限制扩张。图编码器将选出的子图转为软提示，并与子图文字描述一起送入语言模型生成答案。

## 实验与证据

表 3 比较 ExplaGraphs、SceneGraphs 和 WebQSP 三组任务。在 WebQSP 的 Hit@1 指标上，G-Retriever 与 LoRA 组合的结果为 73.79 ± 0.70，同表单用 LoRA 为 66.03 ± 0.47。该结果对应知识图谱问答。

## 适用范围与本论文的联系

式（2-14）依据其奖赏与边代价目标，说明适度保留连接节点的理由。在引文图上，一条路径只能表明文献之间存在引用联系，要判断引用所支撑的具体论述仍需原文。 [第 2.3 节草稿](../../../thesis/drafts/02_03_retrieval_augmented_generation.md)
