---
title: "Gu et al. (2022) HAtten: 层级注意力文本编码器与 SciBERT 重排局部引文推荐"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2022_arXiv_HAtten.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2022_arXiv_HAtten.md
  - raw/literature/notes/other/citation-recommendation-index.md
citekey: Gu2022HAtten
tags:
  - literature
  - local-citation-recommendation
  - hierarchical-attention
  - prefetching
---

# Local Citation Recommendation with Hierarchical-Attention Text Encoder and SciBERT-based Reranking

- **作者与发表信息**：Nianlong Gu, Yingqiang Gao, Richard H.R. Hahnloser (UZH / ETH Zurich) — ECIR 2022，274–288 页。本地保存 arXiv:2112.01206v3 作者版本。[正式论文](https://link.springer.com/chapter/10.1007/978-3-030-99736-6_19)
- **Citekey**：`Gu2022HAtten`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_01-content-based-rec/2022_arXiv_HAtten.pdf)、[原始笔记](../../../raw/literature/notes/01_02_01-content-based-rec/2022_arXiv_HAtten.md)
- **方法深度剖析**：[HAtten 层级注意力预取器剖析](../../methods/hatten-prefetcher.md)

## 1. 核心贡献与主要结论
- **两阶段流水线（HAtten + SciBERT）**：用双层层级注意力编码器 `HAtten`（Paragraph Encoder + Document Encoder）在 GPU 上做 8ms 级高速预取，再用三元组微调的 `SciBERT` 精排。
- **破除“Oracle-BM25”虚假评测**：指出补回漏检真值会高估重排器，给出端到端速度-精度曲线，证明 `HAtten + SciBERT` 仅重排 200 篇即可达到 `BM25` 重排 2000 篇的精度，**端到端总耗时降低 90%**（`arXiv` R@10 达 `0.439`）。
- **构建 `arXiv` 大规模基准**：从 S2ORC 抽取 166 万篇论文、320 万条局部上下文（按时间切分）。

## 2. 局限性与对研究点一的关联
- **局限**：底层使用冻结 200 维 `GloVe` + 1 层 Transformer，缺乏前沿词义泛化；纯文本检索未利用引文图结构与分类体系；`±200` 字符窗口易截断词句。
- **研究关联**：[研究点一](../../own-work/rp1-paper-representation-learning.md)与[研究点二](../../own-work/rp2-intent-guided-paper-recommendation.md)均借鉴其**分字段层级编码结构**（`title` / `abstract` / `local context`），替代单层冻结 BERT。
