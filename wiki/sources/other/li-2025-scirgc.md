---
title: "Li & Chen (2025) SciRGC: 多粒度引文推荐与引文句偏好对齐"
type: source
status: verified
created: 2026-12-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/other/2025_arXiv_SciRGC.pdf
  - raw/literature/notes/other/2025_arXiv_SciRGC.md
citekey: Li2025SciRGC
tags:
  - literature
  - citation-recommendation
  - citation-intent
  - dpo
---

# SciRGC: Multi-Granularity Citation Recommendation and Citation Sentence Preference Alignment

Xiangyu Li、Jingqiang Chen（南京邮电大学），arXiv 预印本（`arXiv:2505.20103v2 [cs.DL]`，2025）。[本地 PDF](../../../raw/literature/pdfs/other/2025_arXiv_SciRGC.pdf) · [精读笔记](../../../raw/literature/notes/other/2025_arXiv_SciRGC.md)

## 研究问题与方法

针对双阶段局部引文推荐忽视全局引文协同结构与引文意图、且现有引文句生成难以贴合语境与人类偏好的问题，提出端到端框架 **SciRGC** 及评测框架 **CITEVAL**：

1. **多粒度召回（`Atten-CF`）**：融合 `HAtten` 风格双层分层注意力文本编码器与引文网络协同过滤（施引相似性 `ScCF`、被引相似性 `CsCF`），线性加权输出 Top-$K$ 候选。
2. **意图识别与意图增强重排（`SciBERT-Intent`）**：基于 `SciCite` 3 类意图（`Background / Method / Comparative`）训练意图分类器，将预测意图拼接至摘要/上下文后输入 `SciBERT` 做逐候选 Sigmoid 打分重排。
3. **推理与偏好对齐的引文句生成**：利用 `GPT-4` 零样本构建 CoT 推理样本，经 LoRA SFT 后再以人工高质量引文句为正例、SFT 生成句为负例执行 DPO 偏好对齐。

## 实验与证据

- 在 `ACL-200`、`FullTextPeerRead`、`RefSeer` 与 `arXiv` 四个基准上评测：`Atten-CF` 召回 MRR/R@10 在多数设置下优于 `BM25`、`Sent2vec` 与 `HAtten`（例如 `ACL-200` 上 MRR `0.186` vs `0.154`，`FullTextPeerRead` 上 `BM25` MRR `0.185` 略高于 `Atten-CF` 的 `0.180`）。
- 重排阶段 `SciBERT-Intent` 在全部 4 个数据集上稳定高于原生 `SciBERT`（如 `ACL-200` MRR `0.552` vs `0.531`、`RefSeer` `0.400` vs `0.380`、`arXiv` `0.291` vs `0.278`）。
- 400 条外部人工标注集上意图分类器 3 类召回率分别为 `0.91 / 0.87 / 0.95`；引文生成任务上 `SciRGC` 取得最高 CITEVAL 综合分 `84.22`（人工评分 `82.04`，略低于 `GPT-4` 的 `84.87`）。

## 适用范围与本文关联

- 该文当前未在正文第 1.2 与第 2 章中引用，暂归入 `other` 作为拓展对比参照。
- 局限：未开源代码，未披露各数据集具体规模/划分、`w_1/w_2` 权重、学生 LLM 具体基座名称及 `SFT vs DPO` 细粒度消融；且 `Atten-CF` 为静态协同过滤融合、`SciBERT-Intent` 仅在 Pointwise 重排侧拼接意图标签，未结合连续时间动态图（第 3 章 TNPR）或意图引导的图路径扩充与 Listwise LLM 重排（第 4 章 IGPR）。
