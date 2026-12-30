---
title: "用候选编号序列监督长上下文列表重排"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_02-pretrain-llm/2025_ACL_FullRanking.pdf
  - raw/literature/notes/02_02-pretrain-llm/2025_ACL_FullRanking.md
citekey: Liu2025FullRanking
tags:
  - literature
  - listwise-reranking
---

# Sliding Windows Are Not the End: Exploring Full Ranking with Long-Context Large Language Models

Liu 等，ACL 2025 长文。第 2–4 节，图 2、式（1）–（3）、表 1–2 及 Limitations。 [本地 PDF](../../../raw/literature/pdfs/02_02-pretrain-llm/2025_ACL_FullRanking.pdf) · [精读笔记](../../../raw/literature/notes/02_02-pretrain-llm/2025_ACL_FullRanking.md) · [正式发表页面](https://aclanthology.org/2025.acl-long.8/)

## 研究问题

在重叠滑窗内反复重排会多次读取同一段落，单趟窗口产生的排序又难以作为整份列表的监督标签。作者研究长上下文条件下的整表预测。

## 输入、方法与预测目标

输入由查询、带编号的候选段落和排序指令构成。作者用多趟滑窗构造整表教师标签，让学生模型逐词元预测编号排列，并给靠前位置的编号赋予较大损失权重。推理时模型读取整组候选并输出排序。

## 实验与证据

用 MS MARCO 查询构造监督，在 TREC DL 2019、2020 及八个 BEIR 数据集上重排 BM25 的前 100 个段落。表 1 报告 nDCG@10，图 1 比较单查询延迟。GPT-4o 教师条件下，RankMistral100 在 DL19 上为 72.55，滑窗 RankMistral20 为 70.34（百分制）。八个 BEIR 数据集的平均分由 51.85 变为 52.40，移除位置加权后的整表模型为 51.69。

## 局限与本论文的联系

模型依赖现有长上下文能力，作者将专门为排序设计长上下文模型列为后续方向。第 2.2.3 节引用的是条件生成及编号监督。原文数据为段落检索，本论文的重排对象为候选学术文献。 [草稿 2.2](../../../thesis/drafts/02_02_pretraining_and_large_language_models.md)
