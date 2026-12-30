---
title: "Shen et al. (2024) TGN-TRec: 基于时序图神经网络的动态引文网络论文推荐"
type: source
status: verified
created: 2026-11-28
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.md
  - raw/literature/notes/other/temporal-graph-index.md
citekey: Shen2024TGNTRec
tags:
  - literature
  - citation-recommendation
  - temporal-graph
  - tgn
---

# Temporal Graph Neural Network-Powered Paper Recommendation on Dynamic Citation Networks

- **作者与发表信息**：Junhao Shen, Mohammad Ausaf Ali Haqqani, Beichen Hu, Cheng Huang, Xihao Xie, Tsengdar Lee, Jia Zhang — SDU@AAAI’24 (2024.2) / `arXiv:2408.15371v1` (2024.8)
- **Citekey**：`Shen2024TGNTRec`（亦对应开题背景参考文献 `[4]`，见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记位置**：[论文 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.pdf)、[原始笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.md)
- **方法深度剖析**：[TGN-TRec 动态引文推荐模型剖析](../../methods/tgn-trec.md)

## 1. 研究动机与解决的核心痛点
1. **静态引文图忽略时间维度**：既有基于 GNN 的论文推荐（GAT/GraphSAGE/GIN）将引文网络视为静态图，忽视论文学术影响力随新引用加入而发生跨社区演化的动态特性，且待推荐参考文献的新论文处于**未来时间点**。
2. **既有动态方法未充分适配科学引文**：早期工作多面向离散年度切片的引用次数预测或用户-物品二分图，缺乏“既有论文嵌入随新引用持续更新”及抑制过度消息交互的机制。

## 2. 核心方法与技术路线
- 构建 **TGN-TRec** 引擎，将 [TGN 框架](../../methods/tgn-framework.md)迁移至连续时间动态引文网络：
  - 使用 **SciBERT** 编码论文标题与摘要作为初始节点记忆 $\mathbf{S}(t_0)$；
  - 采用双向消息计算（对比 `Identity` 与 `Self-learned` 线性层）+ `last`/`mean` 聚合器 + **GRU 记忆更新器**；
  - 采用带时间编码与门控残差的 **Graph Transformer（TransConv）** 进行邻域注意力聚合；
  - 使用双线性映射拼接 + ReLU + Linear（架构图含 Sigmoid）输出引用排序得分。
- 详细机制见：[TGN-TRec 动态引文推荐模型剖析](../../methods/tgn-trec.md)。

## 3. 实验设置与主要结论（核对原文）
- **自建数据集**：基于 PaperWithCode 与 Semantic Scholar API 构建的时序引文网络（**313,278 篇论文**，1900–2023 年；**2,233,780 条引文边**，1985–2023 年；严格按时间切分 Train `<2021` / Val `2021–2022` / Test `2022–2023.03`）。
- **核心结果**（最优配置 `init=yes, Message=Sl, Aggregator=last`）：
  - **MRR = 0.975**（单正对单负相对排序；最优静态基线 GIN 为 0.970）
  - **Recall@10 / @20 / @50 = 0.460 / 0.690 / 0.940**（严格多负采样；较 GIN 分别提升约 +0.013 / +0.053 / +0.047）
  - **Precision@10 / @20 / @50 = 0.925 / 0.835 / 0.645**（Precision@10 较 GAT `0.902` 提升 +0.023）
- **关键消融发现**：SciBERT 语义初始记忆对收敛与性能起决定性作用（无初始化+`Sl` 时 MRR 跌至 0.7717）；`last` 聚合显著优于 `mean`；有良好初始化时自学习消息 `Sl` 优于 `Id`。

## 4. 局限性与对本文毕业论文的启示
- **原文局限与可批评点**：超大规模网络扩展性受限于记忆更新开销；原文未完整披露具体训练损失函数公式、batch size、隐层维度，且未与原版 TGN / TGAT / Jodie 做横向对比；未充分解决新发表查询论文冷启动与引用方向性不对称问题。
- **本文定位**：既可用于第 1 章研究背景（对应文献 `[4]`，阐明检索向主动推荐转型）与研究现状，也是第 3 章[研究点一（文献表示学习）](../../own-work/rp1-paper-representation-learning.md)最直接的同类对比基线与差异化切入参照（见[演进与差异对比](../../syntheses/tgn-to-citation-recommendation-evolution.md)）。
