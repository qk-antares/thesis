---
title: "从引文图近邻选择对比训练样本"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2022_EMNLP_SciNCL.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2022_EMNLP_SciNCL.md
citekey: Ostendorff2022SciNCL
tags:
  - literature
  - scholarly-retrieval
---

# Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings

Malte Ostendorff、Nils Rethmeier、Isabelle Augenstein、Bela Gipp、Georg Rehm，EMNLP，2022。原文定位见 §§3–7，表 1–2。[本地 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2022_EMNLP_SciNCL.pdf) · [精读笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2022_EMNLP_SciNCL.md) · [来源页面](https://aclanthology.org/2022.emnlp-main.802/)

## 研究问题与方法

仅依靠直接引文构造正负对会错过没有直接引用的相关文献。SciNCL 在引文图向量空间按近邻位置控制正例和负例的采样，降低正负集合碰撞，再用三元组目标训练文本编码器。

## 实验与证据

在 SciDocs 的学科分类、用户行为、引文与推荐任务上，按各任务的 F1、MAP、NDCG 等指标比较；表 1 给出逐任务结果，表 2 考察初始化、训练量及高效训练设置。总体成绩超过论文对比的 SPECTER。

## 适用范围与本文关联

结果依赖图嵌入和采样边界。推荐时编码文本即可，不等于维护随引用事件实时更新的节点记忆。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
