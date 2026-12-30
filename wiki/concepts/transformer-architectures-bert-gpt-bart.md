---
title: "Transformer 三大架构辨析：Encoder (BERT) vs. Decoder (GPT) vs. Encoder-Decoder (BART)"
type: concept
status: verified
created: 2026-11-29
updated: 2026-12-01
source:
  - raw/literature/notes/02_02-pretrain-llm/Transformer_Architectures_BERT_GPT_BART.md
tags:
  - concept
  - transformer
  - architecture
---

# Transformer 三大架构辨析（第 2 章理论基础素材）

- **原始笔记**：[原始笔记](../../raw/literature/notes/02_02-pretrain-llm/Transformer_Architectures_BERT_GPT_BART.md)
- **关联方法**：[CiteBART](../sources/01_02_03-llm-based-rec/celik-2025-citebart.md) | [HAtten](../methods/hatten-prefetcher.md) | [LitFM](../methods/litfm-graph-retriever.md) | [CiteRAG](../methods/citerag-multi-level-rag.md)

## 1. 核心架构对照
| 维度 | Encoder-only (BERT / SciBERT) | Decoder-only (GPT / Qwen / Vicuna) | Encoder-Decoder (BART / CiteBART) |
| :--- | :--- | :--- | :--- |
| **注意力可见性** | 双向自注意力（仅 Mask Padding） | 严格下三角因果自注意力（KV Cache） | Encoder 双向 + Decoder 因果 + Cross-Attention |
| **典型预训练目标** | MLM（1 个 `[MASK]` 对应 1 个词元）+ NSP | CLM（自回归下一词元预测） | 去噪自编码（Text Infilling：1 个 `<mask>` 还原不定长跨度） |
| **在文献推荐中的角色** | 双塔检索编码器 / Cross-Encoder 精排打分 | 指令微调精排 / RAG 列表与综述生成 | 端到端跨度填空式作者-年份引文生成 |

## 2. 架构选型洞见
- **局部引文推荐的双侧上下文特性**：引文占位符 `[ref]` 左右两侧文同样重要——Encoder（`HAtten` / `SciBERT`）和 Encoder-Decoder（`CiteBART`）天然双向可见；而采用 Decoder-only LLM 做精排/生成时，需通过 Prompt 结构化封装将完整上下文和候选集一同置入前缀中。

## 相关文献

- [Transformer 原作中的自注意力与编码器、解码器](../sources/02_02-pretrain-llm/vaswani-2017-transformer.md)
- [ModernBERT 中的局部与全局注意力](../sources/02_02-pretrain-llm/warner-2025-modernbert.md)
