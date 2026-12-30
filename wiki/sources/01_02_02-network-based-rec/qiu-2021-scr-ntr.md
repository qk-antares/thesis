---
title: "Qiu et al. (2021) SCR-NTR: 融合网络与文本表示的科学引文推荐模型"
type: source
status: verified
created: 2026-11-29
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2021_Scientometrics_SCR-NTR.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2021_Scientometrics_SCR-NTR.md
  - raw/literature/notes/other/citation-recommendation-index.md
citekey: Qiu2021SCRNTR
tags:
  - literature
  - citation-recommendation
  - heterogeneous-network
---

# A scientific citation recommendation model integrating network and text representations

- **作者与发表信息**：Tianshuang Qiu, Chuanming Yu, Yunci Zhong, Lu An, Gang Li — *Scientometrics* (2021) 126:9199–9221
- **Citekey**：`Qiu2021SCRNTR`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记**：[论文 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2021_Scientometrics_SCR-NTR.pdf)、[原始笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2021_Scientometrics_SCR-NTR.md)
- **关联页面**：[局部引文推荐范式演进综合](../../syntheses/local-citation-recommendation-paradigms.md)

## 1. 核心思想与实验结论
- 针对纯网络或纯文本单模态信息残缺的痛点，提出松耦合四阶段框架 **SCR-NTR**：在含论文与作者节点的异质网络（`HeGAN`，64 维）与经因子分析降维的摘要文本表示（`BERT`，64 维）上做拼接融合（128 维），再对论文对做哈达玛积并用随机森林（RF）/ LR 预测引用链接。
- 在 AMiner 子集（31,355 论文、88,615 作者、保留 60% 残差引用边）上 `SCR-NTR_{HG+BR}` 取得 `96.76%` micro-F1（拼接融合显著优于概率融合）。

## 2. 局限性与论文定位
- **主要局限**：假设待预测论文已拥有 60% 已知引用边与合著关系，属于静态全局二分类设定，**面对刚撰写、无已知引文边的新论文（图冷启动）会退化**，且未使用局部引用上下文或时间因果约束。
- **本文定位**：第 1 章研究现状中“早期静态异质图+文本特征融合”对比代表。
