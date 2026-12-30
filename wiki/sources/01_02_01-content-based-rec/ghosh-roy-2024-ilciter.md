---
title: "Ghosh Roy & Han (2024) ILCiteR: 基于证据的可解释零训练局部引文推荐"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2024_LREC-COLING_ILCiteR.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2024_LREC-COLING_ILCiteR.md
  - raw/literature/notes/other/citation-recommendation-index.md
citekey: GhoshRoy2024ILCiteR
tags:
  - literature
  - local-citation-recommendation
  - interpretability
  - evidence-grounded
---

# ILCiteR: Evidence-grounded Interpretable Local Citation Recommendation

- **作者与发表信息**：Sayar Ghosh Roy, Jiawei Han (UIUC) — *LREC-COLING 2024* (pp. 8627–8638)
- **Citekey**：`GhoshRoy2024ILCiteR`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2024_LREC-COLING_ILCiteR.pdf)、[原始笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2024_LREC-COLING_ILCiteR.md)
- **关联页面**：[局部引文推荐范式演进综合](../../syntheses/local-citation-recommendation-paradigms.md)

## 1. 核心思想与实验结论
- 提出免训练、基于**历史引用证据片段**的可解释 LCR 框架：从 S2ORC 的 NER/SUMM/MT 论文抽取 **211,840 条** `(evidence_span, cited_paper, support)` 证据库。
- 流程：BM25 预取候选证据 → 按 Query 长度阈值（50 tokens）条件分流（短查询用双词法集成，长查询融入 `SciBERT` 语义排序）→ 按“最小证据排名 → 总支持度 → 年份”对论文排序并附带支撑原句。
- 实证发现：**无条件对短实体查询引入未微调 SciBERT 反而显著降点**，条件分流最优。

## 2. 局限性与对研究点二的启发
- **重要启发**：`ILCiteR` 证明了**“他人历史施引原句（Evidence Spans / Citing Sentences）”承载极高价值的引文对齐信号与可解释性**！这直接印证了[研究点二](../../own-work/rp2-intent-guided-paper-recommendation.md)扩充阶段“利用历史施引句决定扩充走哪条边”的设计直觉。
- **局限**：仅做字面精确去重导致同义证据碎片化；未结合论文全局摘要上下文；纯依赖已有证据库无法覆盖从未被引用过的新论文。
