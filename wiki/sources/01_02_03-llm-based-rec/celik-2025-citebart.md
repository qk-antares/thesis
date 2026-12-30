---
title: "Çelik & Tekir (2025) CiteBART: 基于生成式预训练的端到端局部引文推荐"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2025_EMNLP_CiteBART.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2025_EMNLP_CiteBART.md
  - raw/literature/notes/other/citation-recommendation-index.md
citekey: Celik2025CiteBART
tags:
  - literature
  - local-citation-recommendation
  - generative-pretraining
  - bart
---

# CiteBART: Learning to Generate Citations for Local Citation Recommendation

- **作者与发表信息**：Ege Yiğit Çelik, Selma Tekir — *EMNLP 2025* (pp. 1703–1719)
- **Citekey**：`Celik2025CiteBART`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2025_EMNLP_CiteBART.pdf)、[原始笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2025_EMNLP_CiteBART.md)
- **关联页面**：[Transformer 三大架构对比](../../concepts/transformer-architectures-bert-gpt-bart.md)、[局部引文推荐范式演进综合](../../syntheses/local-citation-recommendation-paradigms.md)

## 1. 核心思想与实验结论
- 摒弃“预取+重排”两阶段及候选论文元数据依赖，将括号“作者-年份”引文掩码为单个 `<mask>`，在 `BART-base`（Encoder-Decoder）上进行去噪重建持续预训练（`CiteBART-Global` 拼接引用论文自身标题与摘要），推理期用 Grouped Beam Search 直接生成 Top-10 引文字符串。
- 在 `ACL-200`（R@10 `0.739` / MRR `0.513`）、`Refseer`（`0.652` / `0.479`）和 `Arxiv`（`0.502` / `0.305`）上大幅超越 `SymTax` 与 `HAtten`，Top-3 宏观幻觉率约 `4.1%~5.3%`。
- **消融关键规律**：移除局部上下文使 EM 腰斩（`0.417` → `0.205`）；若训练期拼接推理期不可得的被引用论文元数据会导致崩溃（R@10 跌至 `0.111`）。

## 2. 局限性与本文定位
- **局限**：无法推荐未在训练集出现过的新论文（**闭库限制**），存在同名作者同年歧义，且在大数据集上持续预训练需 8~15 天。
- **本文定位**：第 1 章综述与第 4 章推荐实验的重要 SOTA 对比路线（代表“纯参数化生成式”分支，反衬出“图检索+RAG 重排”在**新论文可扩展性与防幻觉**上的必要性）。
