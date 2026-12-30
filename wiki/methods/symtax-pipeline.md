---
title: "SymTax 三阶段局部引文推荐剖析"
type: method
status: verified
created: 2026-11-29
updated: 2026-12-28
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2024_ACL_SymTax.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2024_ACL_SymTax.md
citekey: Goyal2024SymTax
tags:
  - method
  - local-citation-recommendation
  - hyperbolic-space
---

# SymTax 三阶段局部引文推荐剖析

- **对应文献**：[Goyal et al. (2024) SymTax](../sources/01_02_02-network-based-rec/goyal-2024-symtax.md)（`Goyal2024SymTax`）
- **核心参照**：[HAtten](hatten-prefetcher.md) | [研究点二（意图感知的文献推荐）](../own-work/rp2-intent-guided-paper-recommendation.md)

## 1. 三阶段流水线设计
1. **Prefetcher（预取器）**：直接复用 `HAtten` 召回初始 Top-$m$（$m=100$）候选 $C_L$。
2. **Enricher（推理期共生关系扩充器）**：
   - 提取 $C_L$ 中每个节点在有向引文图 $G=(V,E)$ 中的 **1 跳出度邻居（ego network $N_o(c_i)$，即候选论文引用的参考文献）**，并入扩充列表 $E_L$；
   - 因稠密图扩充规模大，在 `ArSyTa` 上按**在 $C_L$ 邻域中被共同引用的频次**取 Top-300。
   - **本质**：仅依赖共引频次的启发式展开，**未区分出度/入度边上的施引上下文语义或引用意图**。
3. **Reranker（分类体系融合与双曲重排器）**：
   - 文本支路：`SciBERT` / `SPECTER` 编码 `[CLS] Context+Title+Abstract [SEP] Cand Title+Abstract` 得 $e_{tr}$；
   - 分类支路：将扁平 `arXiv` 类映射到层次 `ACM CCS98` 树（`SciBERT` 配向量均值融合，`SPECTER` 配 `GAT/APPNP` 图融合），投影至庞加莱球（$d=512$）计算双曲分离度 $s(e_q, e_c)$；
   - 用 Triplet Loss（$m=0.1$）端到端训练。

## 2. 对研究点二的启发
- `SymTax` 消融证明了**仅靠图扩充就能带来巨大召回跃升**（`ArSyTa` R@50 从 `0.3105` 升至 `0.5029`），且无需训练百万级全图 GNN（仅需 ~5GB 显存）。
- 缺点在于其扩充只看“1 跳出度频次”，忽略了用户当前引用句的细粒度意图，这正是研究点二结合[HippoRAG 联想图思路](hipporag-ppr-memory.md)与历史施引句排序的突破口。
