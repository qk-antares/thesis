---
title: "HAtten 层级注意力预取与 SciBERT 精排剖析"
type: method
status: verified
created: 2026-11-29
updated: 2026-12-28
source:
  - raw/literature/pdfs/01_02_01-content-based-rec/2022_arXiv_HAtten.pdf
  - raw/literature/notes/01_02_01-content-based-rec/2022_arXiv_HAtten.md
citekey: Gu2022HAtten
tags:
  - method
  - local-citation-recommendation
  - hierarchical-attention
---

# HAtten 层级注意力预取器剖析

- **对应文献**：[Gu et al. (2022) HAtten](../sources/01_02_01-content-based-rec/gu-2022-hatten.md)（`Gu2022HAtten`）
- **被复用与演进**：[SymTax](symtax-pipeline.md) | [研究点一（文献表示学习）](../own-work/rp1-paper-representation-learning.md) | [研究点二（意图感知的文献推荐）](../own-work/rp2-intent-guided-paper-recommendation.md)

## 1. 双层层级注意力架构（Prefetcher）
1. **Paragraph Encoder（段落级编码器）**：
   - 将每个输入字段（`local context`、`citing title`、`citing abstract`；候选端仅 `title`、`abstract`）经冻结 200d `GloVe` + `Positional Encoding` 送入 1 层 `Transformer Encoder Layer`；
   - 使用带可训练权重的多头注意力池化（`Multi-Head Pooling`）聚合为固定维度段落向量 $e_p$。
2. **Document Encoder（文档级编码器）**：
   - 引入可学习**段落类型嵌入矩阵（Type Embedding Matrix）**区分字段角色（标题 / 摘要 / 局部上下文），加到 $e_{p_i}$ 上再经 1 层 Transformer + `Multi-Head Pooling` 输出统一向量 $e_q$ / $e_d$。
3. **优化与负例挖掘**：
   - Triplet Loss（margin $m=0.1$），每 5,000 步刷新检查点从 Top-100 非引用候选中采样难负例，并利用高词重叠（Jaccard）非引用样本做正例扩展以缓解正例稀疏。

## 2. 迁移至研究点一的适配点
- **优势**：显式区分 `Title / Abstract / Local Context` 三种字段角色并保持独立段落表征（避免直接拼接进 512 token BERT 导致局部句被长摘要淹没）。
- **需改进处**：原版底层使用冻结 `GloVe`（200d），对未登录前沿专业术语不敏感；若接入[LitFM 图检索器](litfm-graph-retriever.md)，需改为科学预训练词元初始化或微调 SciBERT/SPECTER 段落编码器，并保持查询侧（3 字段）与候选侧（2 字段）投影空间对齐。
