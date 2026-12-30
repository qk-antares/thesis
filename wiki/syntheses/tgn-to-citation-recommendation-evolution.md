---
title: "从 TGN 到动态引文推荐的技术演进与差异对比"
type: synthesis
status: verified
created: 2026-11-28
updated: 2026-12-28
source:
  - wiki/sources/gnn/rossi-2020-tgn.md
  - wiki/sources/network-based-rec/shen-2024-tgn-trec.md
  - wiki/own-work/rp1-paper-representation-learning.md
tags:
  - synthesis
  - temporal-graph
  - citation-recommendation
---

# 从 TGN 到动态引文推荐的技术演进与差异对比

本综合页直接服务于**第 1 章 1.2 节（动态图文献推荐现状）**、**第 2 章（TGN 理论基础）**与**第 3 章（研究点一：时序网络增强的文献表示学习方法）**。第 3 章输出的融合文献表示进一步作为第 4 章意图感知的文献推荐的候选表示基座。

## 1. 三者技术对照矩阵

| 对比维度 | TGN (`Rossi2020TGN`, 2020) | TGN-TRec (`Shen2024TGNTRec`, 2024) | 本文研究点一（当前表示学习方案） |
| :--- | :--- | :--- | :--- |
| **定位与场景** | 通用 CTDG 编码框架（社交/社区交互预测与节点分类） | 动态引文网络全局论文推荐 | 融合分层文本语义与 TGN 时序网络特征，经门控融合输出文献表示 $\mathbf{z}_n(t)$，用于候选下游任务及第 4 章推荐 |
| **节点初始特征 / Memory 初始化** | 实验数据集无节点特征，统一初始化为全零向量 $\mathbf{0}$ | **SciBERT 编码标题+摘要**作为初始节点记忆 $\mathbf{S}(t_0)$（消融证明决定收敛） | 独立文本分支生成 $\mathbf{h}_n^{\text{text}}$；时序分支记忆支持零初始化或以文本表征作为语义先验，具体选型待细化 |
| **消息函数与聚合** | `id` 拼接（可扩展 MLP）+ `last` / `mean` 聚合器 | `Id` 与 **Self-learned (`Sl`)** 线性层对比 + `last` / `mean` | 时序分支采用双向 $\operatorname{msg}_s, \operatorname{msg}_d$ 与批内消息聚合，拟对比 `last` / `mean` |
| **记忆更新器** | GRU（或 LSTM） | GRU | GRU |
| **时序邻域嵌入模块** | 1 层多头时间图注意力（Time2Vec $\phi(\Delta t)$） | **Graph Transformer (TransConv)** + 门控残差 + $\phi(\Delta t)$ | $L$ 层多头时间图注意力与时间编码生成 $\mathbf{h}_n^{\text{temp}}(t)$，再与 $\mathbf{h}_n^{\text{text}}$ 门控融合得到 $\mathbf{z}_n(t)$ |
| **解码器与训练目标** | MLP 解码器 + **BCE 二元交叉熵** | 双线性映射拼接 + ReLU + Linear (+ Sigmoid) | 链接预测候选任务采用内积（或双线性/MLP）解码与 BPR（或 BCE）；另可用分类头验证主题分类，具体下游任务待定 |
| **防信息泄漏机制** | **Raw Message Store 延迟更新**：先用上一批原始消息更新记忆（保留梯度），再嵌入与算损失 | 沿用 TGN 批更新架构 | 时序分支参照 TGN 的 Raw Message Store 延迟更新机制，仅以历史信息预测；具体训练步骤与梯度链路待后续细化 |

## 2. 对本文第 3 章表示学习设计的启示
1. **文本语义与时序网络特征的融合**：`TGN-TRec` 的初始化消融说明了文本语义在引文网络建模中的作用。研究点一在独立分层文本分支与 TGN 时序分支之间设置门控融合，形成兼顾主题语义与时序演化的文献表示；其效果待实验验证。
2. **区分表示学习与推荐任务**：第 3 章输出融合表示 $\mathbf{z}_n(t)$，链接预测与主题分类等属于候选验证任务；第 4 章再基于该表示执行召回、意图感知引文图扩充与重排。内积与 BPR 是当前链接预测候选任务的解码和优化选择，不再代表第 4 章推荐模型的整体架构。
3. **对比与消融定位**：`TGN`、`TGN-TRec` 等时序方法主要用于第 3 章表示学习的对比分析，并结合纯文本、纯时序及门控/拼接融合等变体评估表示质量。具体任务、数据集和实验配置随后续方案细化确定，详见[研究点一档案](../own-work/rp1-paper-representation-learning.md)。

[TGAT](../sources/01_02_02-network-based-rec/xu-2020-tgat.md)提供了以查询时刻为界聚合历史邻域的另一种表示方法，原文实验使用交互网络。TGN-TRec 将带节点记忆的时序建模用于引文预测，两类实验的数据和任务见[国内外文献推荐研究对照表](survey-paper-recommendation-evidence.md)。
