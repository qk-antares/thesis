---
title: "领域语料与任务语料上的继续预训练"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_02-pretrain-llm/2020_ACL_DAPT.pdf
  - raw/literature/notes/02_02-pretrain-llm/2020_ACL_DAPT.md
citekey: Gururangan2020DAPT
tags:
  - literature
  - domain-adaptation
---

# Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks

Gururangan 等，ACL 2020。第 3–4 节，表 1–3、5–6。 [本地 PDF](../../../raw/literature/pdfs/02_02-pretrain-llm/2020_ACL_DAPT.pdf) · [精读笔记](../../../raw/literature/notes/02_02-pretrain-llm/2020_ACL_DAPT.md) · [正式发表页面](https://aclanthology.org/2020.acl-main.740/)

## 研究问题

通用预训练语料覆盖面广，但特定领域、特定任务所用文本的分布仍可能不同。作者分别考察选择同领域文本和选择任务本身的无标注输入是否有助于后续分类。

## 输入、方法与预测目标

从同一 RoBERTa 出发，DAPT 使用目标领域的无标注语料继续优化掩码语言建模目标，TAPT 只用任务训练集中的未标注文本进行适配。两步可以串联。完成自监督训练后，再用人工类别标签微调分类器；作者还比较了从领域语料中选择与任务样本相近的额外文本。

## 实验与证据

实验覆盖生物医学论文、计算机科学论文、新闻和评论四个领域、八项分类任务。以 ACL-ARC 为例，输入含引用上下文，标签为六类引用意图，训练、开发和测试集分别为 1,688、114、139 条。表 5 的测试宏平均 F1 从 63.0（RoBERTa）变为 75.4（DAPT）、67.4（TAPT）和 75.6（先 DAPT 后 TAPT），均为五个随机种子的均值。宏平均 F1 对各类等权，ChemProt 和 RCT 按原文采用微平均 F1。表 1 另以掩码语言建模损失衡量领域分布的适配情况。

## 局限与本论文的联系

表 6 用另一任务的文本做 TAPT，在同领域内也可能损失效果。第 2.2.2 节借此区分无标注领域语料、任务输入和监督标签，具体模型是否需要追加预训练须由下游任务决定。 [草稿 2.2](../../../thesis/drafts/02_02_pretraining_and_large_language_models.md)
