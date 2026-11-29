---
title: "从 TGN 到动态引文推荐的技术演进与差异对比"
type: synthesis
status: verified
created: 2026-11-28
updated: 2026-11-28
source:
  - wiki/sources/rossi-2020-tgn.md
  - wiki/sources/shen-2024-tgn-trec.md
  - wiki/own-work/rp2-temporal-citation-link-prediction.md
tags:
  - synthesis
  - temporal-graph
  - citation-recommendation
---

# 从 TGN 到动态引文推荐的技术演进与差异对比

本综合页直接服务于**第 1 章 1.2 节（动态图文献推荐现状）**、**第 2 章（TGN 理论基础）**与**第 4 章（研究点二动机与创新点定位）**。

## 1. 三者技术对照矩阵

| 对比维度 | TGN (`Rossi2020TGN`, 2020) | TGN-TRec (`Shen2024TGNTRec`, 2024) | 本文研究点二（当前开题方案） |
| :--- | :--- | :--- | :--- |
| **定位与场景** | 通用 CTDG 编码框架（社交/社区交互预测与节点分类） | 动态引文网络全局论文推荐 | 面向时序引文网络的全局文献推荐（引文链接预测） |
| **节点初始特征 / Memory 初始化** | 实验数据集无节点特征，统一初始化为全零向量 $\mathbf{0}$ | **SciBERT 编码标题+摘要**作为初始节点记忆 $\mathbf{S}(t_0)$（消融证明决定收敛） | 当前表述为新节点记忆初始化为零向量 `[建议补充文本语义初始化]` |
| **消息函数与聚合** | `id` 拼接（可扩展 MLP）+ `last` / `mean` 聚合器 | `Id` 与 **Self-learned (`Sl`)** 线性层对比 + `last` / `mean` | 可学习双向 $\operatorname{msg}_s, \operatorname{msg}_d$ + `last` vs. `mean` 对比 |
| **记忆更新器** | GRU（或 LSTM） | GRU | GRU |
| **时序邻域嵌入模块** | 1 层多头时间图注意力（Time2Vec $\phi(\Delta t)$） | **Graph Transformer (TransConv)** + 门控残差 + $\phi(\Delta t)$ | $L$ 层多头时间图注意力 + 时间编码 $\phi(t - t_j)$ |
| **解码器与训练目标** | MLP 解码器 + **BCE 二元交叉熵** | 双线性映射拼接 + ReLU + Linear (+ Sigmoid) | 向量内积 $z_i^t \cdot z_j^t$ + **BPR 成对排序损失** |
| **防信息泄漏机制** | **Raw Message Store 延迟更新**：先用上一批原始消息更新记忆（保留梯度），再嵌入与算损失 | 沿用 TGN 批更新架构 | 提出先生成嵌入→算损失→再消息聚合与更新记忆 `[需核实消息/GRU梯度回传链路]` |

## 2. 对本文第 4 章设计的启示与突破口
1. **必须补强文本语义与冷启动初始化**：`TGN-TRec` 的消融实验已强有力证明，在引文网络中纯零初始化搭配可学习消息层难以收敛（MRR 跌至 `0.7717`），而 SciBERT 初始记忆可稳定达到 `0.975`。若研究点二仅用零向量初始化，面对刚发表、尚无任何引文交互的新论文（冷启动查询节点）会退化。
2. **BPR 排序目标与内积效率优势**：相较于 TGN 的二分类 BCE 与 TGN-TRec 复杂的双线性拼接打分，内积打分结合 BPR 成对排序损失天然契合 Top-$K$ 推荐排序，且推理期支持大规模向量内积高效检索（适合第 5 章系统增量推荐）。
3. **补充对比基线清单**：第 4 章实验除静态图基线（GCN、GAT、GraphSAGE、GIN）外，建议纳入 `TGAT`、`TGN` 与 `TGN-TRec` 作为直接时序基线，并在“消息函数 / 文本初始化 / 损失函数 / 施引-被引方向建模”上做出清晰消融验证。
