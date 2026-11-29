---
title: "研究点二：时序图增强的引文链接预测模型（全局文献推荐）"
type: own-work
status: draft
created: 2026-11-28
updated: 2026-11-28
source:
  - raw/proposal/研究点二：时序图增强的引文链接预测模型.md
  - raw/proposal/研究现状.md
tags:
  - own-work
  - research-point-2
  - global-citation-recommendation
  - temporal-graph
---

# 研究点二：时序图增强的引文链接预测模型（全局文献推荐）

- **对应论文章节**：第 4 章
- **任务定位**：[全局文献推荐（Global Citation Recommendation）](../concepts/academic-paper-recommendation.md) —— 面向整篇论文及引文网络的时序演化建模未来潜在引用链接，对应第 5 章系统的“全局文献推荐功能”。
- **核心参照基座**：[TGN 通用架构](../methods/tgn-framework.md)（`Rossi2020TGN`）与 [TGN-TRec](../methods/tgn-trec.md)（`Shen2024TGNTRec`），横向演进对比见 [TGN 到动态引文推荐的技术演进](../syntheses/tgn-to-citation-recommendation-evolution.md)。

## 1. 现有方案核心设计（来自开题方案）

1. **连续时间动态引文图建模（CTDG）**：
   $$\mathcal{G} = \{x_i^t \mid i\in\mathcal{V}, t\in\mathcal{T}\} \cup \{e_{ij}^t \mid (i,j)\in\mathcal{E}, t\in\mathcal{T}\}$$
   其中 $x_i^t$ 为节点事件（首次创建或特征更新），$e_{ij}^t$ 为时刻 $t$ 论文 $i$ 引用论文 $j$ 的有向交互事件。
2. **记忆缓存模块（Memory + GRU）**：
   - 新节点记忆初始化为零向量；每次参与引用或被引用事件后，通过 GRU（重置门 $r_i^t$、更新门 $z_i^t$）根据聚合消息 $m_i^t$ 更新记忆状态 $s_i^t$。
3. **双向消息传递与聚合**：
   - 对有向边 $e_{ij}^t$ 计算双向消息 $m_{i\to j}^t = \operatorname{msg}_s(s_i^{t^-}, s_j^{t^-}, \Delta t)$ 与 $m_{j\to i}^t = \operatorname{msg}_d(s_j^{t^-}, s_i^{t^-}, \Delta t)$；
   - 批内多消息通过 $\operatorname{agg}(\cdot)$ 汇聚，拟对比**最近消息（last）**与**均值消息（mean）**两种非学习方案。
4. **节点嵌入与链接预测**：
   - 采用 $L$ 层时序图注意力层（Multi-Head Attention）结合时间编码 $\phi(t - t_j)$ 聚合时序邻域 $\mathcal{N}_i^t$ 生成最终嵌入 $z_i^t = h_i^{L,t}$，缓解长期无交互节点的记忆陈旧问题；
   - 通过内积计算链接预测得分：$\operatorname{Score}(e_{ij}^t) = z_i^t \cdot z_j^t$。
5. **BPR 成对排序损失与防信息泄漏更新顺序**：
   - 目标函数：$\mathcal{L}_{\mathrm{BPR}} = -\sum_{e_{ij}^t \in \mathcal{D}} \log\sigma\big(\operatorname{Score}(e_{ij}^t) - \operatorname{Score}(e_{ij}^{t^-})\big)$；
   - 严格训练顺序：使用上一批次记忆生成嵌入 → 预测分数并算损失 → 基于当前批次交互执行消息传递与聚合 → 更新记忆缓存。

## 2. 需重点打磨与待决策的问题（关键发现）

1. **与 TGN 原文及 TGN-TRec (2024) 的差异化创新点需明确**：
   - 目前方案主体骨架（CTDG + GRU 记忆 + 双向消息 + 1~L 层时序图注意力 + 防泄漏顺序）与 [TGN 原文](../sources/rossi-2020-tgn.md) 高度一致，主要差异在于采用**内积打分 + BPR 成对排序损失**替代了 MLP + BCE；
   - 同时，[TGN-TRec (SDU@AAAI 2024)](../sources/shen-2024-tgn-trec.md) 已将 TGN 应用于动态引文网络，并证明 **SciBERT 文本初始化** 比零初始化对收敛和精度起决定性作用。
   - **建议深化方向**：(a) 明确节点初始语义特征（如 BERT/SciBERT 标题摘要初始化，解决当前“零向量初始化”冷启动问题）；(b) 针对引文有向不对称性（施引论文关注研究脉络 vs. 被引论文累计影响力演化）或研究点一/二联动提出显式机制改进，避免在答辩时被质疑“仅是 TGN 套壳换 BPR 损失”。
2. **形式化细节待修订**：
   - 时间编码公式 $\phi(t)$ 维数表述冲突（$\mathbb{R}^d$ vs. $2d$ 分量），详见[符号约定表](../concepts/notation-conventions.md#3-待统一口径检查项-needs-review)。
   - 防信息泄漏训练流程需注意：**如果“用上一批记忆直接算完损失后才更新记忆”，需核实代码实现中是否采用了 TGN 的 `Raw Message Store` 延迟机制以保证记忆/消息模块本身能收到梯度**（若预测后直接无梯度更新 memory，则 $\operatorname{msg}_s/\operatorname{msg}_d$ 与 GRU 参数将无梯度回传！）。
3. **外部图片资源提醒**：开题原文中 `图4-2` 指向外链 URL（`original_image_13.png`），后续需下载至本地资产目录以免外链失效。
4. `[待补充实验数据]`：数据集统计、基线（Static GNN / TGAT / TGN / TGN-TRec 等）、主实验与消融（`last` vs `mean`、BPR vs BCE、不同注意力层数 $L$）及代码仓库尚待摄入。
