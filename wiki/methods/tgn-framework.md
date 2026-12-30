---
title: "TGN 连续时间动态图通用架构剖析"
type: method
status: verified
created: 2026-11-28
updated: 2026-12-01
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_arXiv_TGN.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2020_arXiv_TGN.md
citekey: Rossi2020TGN
tags:
  - method
  - temporal-graph
  - ctdg
  - tgn
---

# TGN 连续时间动态图通用架构剖析

- **对应文献**：[Rossi et al. (2020) TGN](../sources/01_02_02-network-based-rec/rossi-2020-tgn.md)（`Rossi2020TGN`）
- **应用演进**：[TGN-TRec](tgn-trec.md) | [研究点一：文本+时序门控融合文献表示学习](../own-work/rp1-paper-representation-learning.md)

## 1. 核心架构与五大模块

TGN（Temporal Graph Networks）针对[连续时间动态图（CTDG）](../concepts/academic-paper-recommendation.md)将模型解耦为五个标准模块，核心思想是**“长期节点记忆 + 局部时间图聚合刷新 + 延迟批更新防泄漏”**：

1. **Memory（节点记忆缓存）**：为每个节点 $i$ 维护压缩历史交互状态的向量 $\mathbf{s}_i(t)$，新节点初始化为零向量 $\mathbf{0}$（或领域语义初始特征）。
2. **Message Function（消息函数）**：
   - 交互事件 $e_{ij}(t)$ 触发双向消息：
     $$\mathbf{m}_i(t) = \operatorname{msg}_s(\mathbf{s}_i(t^-), \mathbf{s}_j(t^-), \Delta t, \mathbf{e}_{ij}(t)), \quad \mathbf{m}_j(t) = \operatorname{msg}_d(\mathbf{s}_j(t^-), \mathbf{s}_i(t^-), \Delta t, \mathbf{e}_{ij}(t))$$
   - 原文实验采用 `identity` 直接拼接，亦可扩展为可学习 `MLP`。
3. **Message Aggregator（消息聚合器）**：汇聚批内同一节点的多条消息 $\bar{\mathbf{m}}_i(t) = \operatorname{agg}(\mathbf{m}_i(t_1), \dots, \mathbf{m}_i(t_b))$：
   - `last`（保留最新一条）：默认配置，兼顾高精度与高速度；
   - `mean`（均值聚合）：精度略高但耗时增加 $>3\times$。
4. **Memory Updater（记忆更新器）**：采用循环网络（主配置为 **GRU**）更新状态 $\mathbf{s}_i(t) = \operatorname{mem}(\bar{\mathbf{m}}_i(t), \mathbf{s}_i(t^-))$。
5. **Embedding Module（图嵌入模块）**：核心作用是解决**记忆陈旧（memory staleness）**——通过聚合 1 跳时间邻域（默认采样 10 个最近邻）的当前记忆，刷新久未活跃节点的表示 $\mathbf{z}_i(t)$。主模型 `TGN-attn` 采用 1 层多头时间图注意力（Query 拼 $\phi(0)$，Key/Value 拼邻域表征、边特征与 Time2Vec 时间编码 $\phi(t - t_j)$）。

## 2. Raw Message Store 延迟批处理训练机制

为解决“先更新后预测导致信息泄漏”与“先预测后更新导致记忆模块无梯度”的两难矛盾，TGN 在每个时间有序 batch 执行：
1. 用 **Raw Message Store** 中上一 batch 留存的原始交互信息计算消息、聚合并生成新记忆 $\hat{\mathbf{s}}$（可微前向计算）；
2. 用 $\hat{\mathbf{s}}$ 经过 1 层时间图注意力生成 $\mathbf{z}_i(t)$，解码计算本批交互预测与 BCE 损失并反向传播（记忆与消息模块直接获得梯度且无同批信息泄漏）；
3. 将本批交互构造为新的原始消息存入 Store 供下一 batch 使用，并持久化 $\mathbf{s} \leftarrow \hat{\mathbf{s}}$。

## 3. 消融结论与关键超参经验
- **默认最优配置（`TGN-attn`）**：`batch_size = 200`、Memory 维度 `172`、Embedding/Time 编码维度 `100`、1 层图注意力（2 头）、最近邻采样 `k = 10`、`last` 聚合器、`GRU` 更新器。
- **核心规律**：1 层图注意力与 2 层性能几乎持平（记忆已压缩高阶历史），避免邻域采样指数爆炸；最近邻采样优于均匀采样；`attn` 优于 `sum`/`id`/`time`。
- **已知局限**：批内所有事件共享批初记忆状态，高频突发交互（bursty events）时批尾节点会丢失同批前序交互状态；缺乏全图级宏观记忆。
