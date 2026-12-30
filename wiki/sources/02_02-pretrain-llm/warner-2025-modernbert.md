---
title: "局部与全局注意力交替的双向编码器"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_02-pretrain-llm/2025_ACL_ModernBERT.pdf
  - raw/literature/notes/02_02-pretrain-llm/2025_ACL_ModernBERT.md
citekey: Warner2025ModernBERT
tags:
  - literature
  - transformer
---

# Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference

Warner 等，ACL 2025 长文。第 2.1 节、表 1–2、附录 D 和第 6 节。ACL 网页的 BibTeX 作者表与 PDF 署名有出入，文献库依 PDF 首页收录 Nathan Cooper，并采用首页所列 Griffin Adams。 [本地 PDF](../../../raw/literature/pdfs/02_02-pretrain-llm/2025_ACL_ModernBERT.pdf) · [精读笔记](../../../raw/literature/notes/02_02-pretrain-llm/2025_ACL_ModernBERT.md) · [正式发表页面](https://aclanthology.org/2025.acl-long.127/)

## 研究问题

在检索和分类服务中，编码器需要既保留双向上下文，又能在给定的显存和时间预算下处理长文本。作者重新考察编码器的注意力配置、输入填充与训练配置。

## 输入、方法与预测目标

以主要为英语的约两万亿词元做掩码预训练，支持 8,192 词元上下文。每三层使用一次全局注意力，其余层用 128 词元局部滑窗，并使用旋转位置编码。去填充机制减少对批内补齐位置的计算。输出的上下文化词元状态可供分类、单向量检索或多向量检索头使用。

## 实验与证据

评测包括 GLUE 语言理解任务、BEIR 检索、MLDR 长文档检索、CodeSearchNet 与 StackQA 的代码检索。检索的 nDCG@10 按相关等级及前十位的名次折损赋分，表 1 中 Base 规模在 BEIR 单向量设置为 41.6，表中 BERT 为 38.9（百分制）。另报告不同长度下的吞吐量与可容纳的最大批量。附录 D 分析局部注意力、位置编码等设计取舍。

## 局限与本论文的联系

第 6 节指出训练主要面向英语，向其他语言特别是低资源语言迁移仍需验证。第 2.2.1 节只用其局部与全局层说明注意力可见范围的设计。 [草稿 2.2](../../../thesis/drafts/02_02_pretraining_and_large_language_models.md)
