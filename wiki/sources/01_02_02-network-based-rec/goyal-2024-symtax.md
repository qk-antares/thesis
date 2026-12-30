---
title: "Goyal et al. (2024) SymTax: 共生关系扩充与双曲分类融合的局部引文推荐"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2024_ACL_SymTax.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2024_ACL_SymTax.md
  - raw/literature/notes/other/citation-recommendation-index.md
citekey: Goyal2024SymTax
tags:
  - literature
  - local-citation-recommendation
  - hyperbolic-space
  - citation-graph
---

# SymTax: Symbiotic Relationship and Taxonomy Fusion for Effective Citation Recommendation

- **作者与发表信息**：Karan Goyal, Mayank Goel, Vikram Goyal, Mukesh Mohania — *Findings of ACL 2024* (pp. 8997–9008)
- **Citekey**：`Goyal2024SymTax`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2024_ACL_SymTax.pdf)、[原始笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2024_ACL_SymTax.md)
- **方法深度剖析**：[SymTax 三阶段局部引文推荐剖析](../../methods/symtax-pipeline.md)

## 1. 核心贡献与主要结论
- **三阶段范式（Prefetcher → Enricher → Reranker）**：复用 `HAtten` 预取 Top-100；推理期 `Enricher` 利用候选论文的 **1 跳出度引用邻居（共生关系）**扩充候选池（`ArSyTa` 上取高频 Top-300）；重排器融合 `arXiv + ACM CCS98` 分类树并投影至庞加莱球双曲空间计算分离度，联合 `SciBERT/SPECTER` 文本表征打分。
- **构建 `ArSyTa` 数据集**：474,341 篇 CS 论文、**827 万条**完整前后句上下文，并在 5 个基准上全面超越 `HAtten`（`Recall@5` 提升 `19.74%~39.25%`；移除 Enricher 使 `ArSyTa` R@50 从 `0.5029` 跌至 `0.3105`）。

## 2. 局限性与对研究点一的关联
- **局限**：`Enricher` 直接展开全部 1 跳出度邻居并仅按频次截断 Top-300，既可能偏好高被引热门论文，又无法区分扩充边的具体引用意图；对尚未被他文引用的新发表论文可能存在冷启动覆盖不足。
- **研究点二关联**：[研究点二](../../own-work/rp2-intent-guided-paper-recommendation.md)借鉴其**“召回 → 图扩充 → 重排”三阶段总体框架**，但将 `Enricher` 升级为结合引用意图排序的 GraphRAG 图扩充。
