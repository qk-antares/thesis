---
title: "通过候选编号排列进行列表式重排"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2023_EMNLP_RankGPT.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2023_EMNLP_RankGPT.md
citekey: Sun2023RankGPT
tags:
  - literature
  - scholarly-retrieval
---

# Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents

Weiwei Sun、Lingyong Yan、Xinyu Ma、Shuaiqiang Wang、Pengjie Ren、Zhumin Chen、Dawei Yin、Zhaochun Ren，EMNLP，2023。原文定位见 §§3–6，表 1–4。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2023_EMNLP_RankGPT.pdf) · [精读笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2023_EMNLP_RankGPT.md) · [来源页面](https://aclanthology.org/2023.emnlp-main.923/)

## 研究问题与方法

对已召回段落编号，把查询和候选交给语言模型生成相关性排列，使用滑动窗口处理较长列表。并比较排列蒸馏，以小型判别模型复用教师给出的顺序。

## 实验与证据

TREC DL、BEIR、Mr.TyDi 及为减少训练数据污染而构建的 NovelEval 覆盖多种检索任务。表 1–4 以 nDCG@10 等指标比较提示形式、教师和蒸馏模型；前排相关条目权重较高。

## 适用范围与本文关联

这是通用段落检索，候选来自上一阶段。不能用其得分推定作者写作时的推荐有效性。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)

## 相关文献

- [从窗口内排序到长上下文整表重排的训练与评测](../02_02-pretrain-llm/liu-2025-full-ranking.md)
