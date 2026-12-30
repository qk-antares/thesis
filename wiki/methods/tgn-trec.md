---
title: "TGN-TRec 动态引文网络论文推荐模型剖析"
type: method
status: verified
created: 2026-11-28
updated: 2026-12-01
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.md
citekey: Shen2024TGNTRec
tags:
  - method
  - citation-recommendation
  - temporal-graph
  - graph-transformer
---

# TGN-TRec 动态引文网络论文推荐模型剖析

- **对应文献**：[Shen et al. (2024) TGN-TRec](../sources/01_02_02-network-based-rec/shen-2024-tgn-trec.md)（`Shen2024TGNTRec`）
- **底层基础**：[TGN 连续时间动态图通用架构剖析](tgn-framework.md)
- **横向对比**：[TGN 到动态引文推荐的技术演进](../syntheses/tgn-to-citation-recommendation-evolution.md)

## 1. 面向引文网络的领域适配设计

相比通用场景的 TGN，TGN-TRec 针对学术引文网络做了四项关键改造：
1. **SciBERT 语义初始化节点记忆**：利用 SciBERT 编码每篇论文的标题与摘要作为初始记忆 $\mathbf{S}(t_0)$，替代全零初始化，避免冷启动初期语义缺失。
2. **发表日期差时间戳定义**：将引用事件 $e_{ij}(t)$ 的时间戳定义为施引论文发表日距数据集最早论文发表日的天数。
3. **自学习消息函数（Self-learned, `Sl`）**：用可学习线性层替代直接拼接（`Id`），旨在抑制演化图中的过度消息交互（excessive message interchanges）。
4. **Graph Transformer（TransConv）聚合**：采用带缩放点积多头注意力与门控残差连接（`Gated Residual`）的 TransConv 层融合源/目标记忆与编码时间差特征 $\phi(t - t^-)$。

## 2. 推荐打分与预测输出
- 将源论文与目标论文在时刻 $t$ 的嵌入分别线性映射后拼接并经 ReLU 与输出线性层计算引用得分：
  $$\text{Score}_{e_{ij}} = \mathbf{W}_{\text{out}}\big(\operatorname{ReLU}(\mathbf{W}_i \mathbf{s}_i(t) \parallel \mathbf{W}_j \mathbf{s}_j(t))\big)$$
  （注：原文系统架构图在 $\mathbf{W}_{\text{out}}$ 后还绘有 `Sigmoid` 并送入排序流程）。

## 3. 实验表现与局限性（用于第 4 章对比基线设计参考）
- 在 313,278 篇论文、2,233,780 条引文边的 PaperWithCode 数据集上取得 `MRR = 0.975`、`Recall@50 = 0.940`、`Precision@10 = 0.925`。
- **消融铁律**：`SciBERT 初始化` + `Self-learned 消息` + `last 聚合` 组合最佳；若无语义初始记忆，`Sl` 反而严重退化（MRR 跌至 0.7717）。
- **缺失与可改进点**：
  1. 原文未公开损失函数公式、batch size、隐层维度，且未与原版 TGN / TGAT / BPR 排序损失对比；
  2. 采用无区分的双向消息传递，未精细建模施引/被引方向不对称性与新发表查询论文的推理冷启动；
  3. 仅以点对分类/打分视角设计推荐头，未显式利用排序对比损失（如 BPR）。
