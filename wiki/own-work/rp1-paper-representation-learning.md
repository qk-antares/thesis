---
title: "研究点一：时序网络增强的文献表示学习方法"
type: own-work
status: verified
created: 2026-11-30
updated: 2026-12-28
source:
  - raw/proposal/研究点二：时序图增强的引文链接预测模型.md
  - wiki/methods/tgn-framework.md
  - wiki/methods/hatten-prefetcher.md
  - wiki/sources/network-based-rec/qiu-2021-scr-ntr.md
  - wiki/sources/network-based-rec/shen-2024-tgn-trec.md
tags:
  - own-work
  - research-point-1
  - representation-learning
  - temporal-graph
---

# 研究点一：时序网络增强的文献表示学习方法

- **对应论文章节**：第 3 章（参照[实验室结构指南](../style-guides/csu-cs-thesis-structure-guide.md)五节结构：`3.1 研究动机` → `3.2 问题描述与模型架构` → `3.3 核心方法` → `3.4 实验与结果分析` → `3.5 本章小结`）
- **总体定位**：从**语义表征与时序图结构融合**视角为数据库中的每篇候选文献学习高质量动态向量表示 $\mathbf{z}_n(t)$，既可直接服务于引文链接预测与文献主题分类等图表示下游任务，又作为第 4 章[研究点二（意图感知图检索增强推荐）](rp2-intent-guided-paper-recommendation.md)的底层候选表示基座，最终集成于第 5 章[个性化推荐系统](rp3-citation-recommendation-system.md)。

---

## 1. 核心设计思路与架构（2026-11-30 架构重构定稿）

### 1.1 研究动机（对比 `SCR-NTR` 与 `TGN` / `TGN-TRec`）
1. **静态表示忽略引文时序演化**：传统双模态融合（如 `SCR-NTR`）在静态网络上拼接表征，无法捕捉文献影响力随新引用事件发生而演变的连续时间规律；
2. **纯时序记忆存在语义漂移与冷启动短板**：单纯依赖循环记忆更新的时序图模型（如 `TGN`）在论文被高频连续引用后容易稀释原始文本主题语义，且将标题与摘要扁平处理，难以区分核心命题与实验细节；同时零引用新发表论文缺乏时序交互信号。

### 1.2 双分支门控融合架构

1. **分支一：层级文本语义编码分支（借鉴 `HAtten` 字段解耦设计）**
   - 采用冻结的科学预训练编码器（`SciBERT` 或 `SPECTER2`）作为 `Paragraph Encoder`，分别提取论文标题 $T_n$ 与摘要 $A_n$ 的 768 维字段向量 $\mathbf{u}_n^{(T)}, \mathbf{u}_n^{(A)}$；
   - 叠加字段类型嵌入 $\mathbf{E}_{\text{type}}$ 后经轻量 `Document Encoder`（1 层 Transformer + Multi-Head Pooling）与线性映射得到文献的**静态语义表征** $\mathbf{h}_n^{\text{text}} \in \mathbb{R}^{d_{\text{rep}}}$。
2. **分支二：连续时间动态引文图分支（基于 `TGN`）**
   - 将引文网络形式化为连续时间动态图（CTDG）：$\mathcal{G} = \{x_i^t \mid i \in \mathcal{V}, t \in \mathcal{T}\} \cup \{e_{ij}^t \mid (i,j)\in\mathcal{E}, t\in\mathcal{T}\}$；
   - 维护节点记忆缓存 $\mathbf{s}_i^t$（支持零初始化或以 $\mathbf{h}_i^{\text{text}}$ 作为语义先验起点），通过**双向消息传递**（$\operatorname{msg}_s, \operatorname{msg}_d$）、**批内消息聚合**（对比 `last` vs `mean`）、**GRU 记忆更新器**与 **$L$ 层时序图注意力层**（结合连续时间编码 $\phi(t - t_j)$ 缓解长期无引用节点的记忆陈旧问题）输出**时序图表示** $\mathbf{h}_n^{\text{temp}}(t) \in \mathbb{R}^{d_{\text{rep}}}$；
   - 训练期严格遵守防信息泄漏更新顺序（先基于历史记忆生成嵌入并计算损失，再聚合当前批次消息更新记忆，工程上参照 `Raw Message Store` 延迟更新打通梯度）。
3. **跨模态门控融合模块（Gated Fusion）**：
   - 将稳定的层级文本表示 $\mathbf{h}_n^{\text{text}}$ 与动态演化的时序网络表示 $\mathbf{h}_n^{\text{temp}}(t)$ 自适应加权融合：
     $$\mathbf{g}_n^t = \sigma\big(\mathbf{W}_g [\mathbf{h}_n^{\text{text}} \parallel \mathbf{h}_n^{\text{temp}}(t)] + \mathbf{b}_g\big), \qquad \mathbf{z}_n(t) = \mathbf{g}_n^t \odot \mathbf{h}_n^{\text{text}} + (1 - \mathbf{g}_n^t) \odot \mathbf{h}_n^{\text{temp}}(t)$$
   - **机制优势**：当新发表论文尚未积累引文交互时门控自动保留高权重文本语义（缓解冷启动）；随着引文网络演化，门控动态吸纳时序结构信息并抑制长期更新造成的原始语义遗忘。

## 2. 下游验证任务与训练目标

1. **下游任务一：时序引文链接预测（Edge-level）**：
   - 预测分数 $\operatorname{Score}(e_{ij}^t) = \mathbf{z}_i(t) \cdot \mathbf{z}_j(t)$（或双线性/MLP 解码），使用 **BPR 成对排序损失**（或 BCE）优化：
     $$\mathcal{L}_{\mathrm{BPR}} = -\sum_{e_{ij}^t \in \mathcal{D}} \log\sigma\big(\operatorname{Score}(e_{ij}^t) - \operatorname{Score}(e_{ij}^{t^-})\big)$$
2. **下游任务二：文献主题分类 / 节点分类（Node-level）**：
   - 基于融合表示 $\mathbf{z}_n(t)$ 经线性分类头预测论文所属学科主题类别（交叉熵损失），验证表示的语义判别力与跨任务通用性（具体数据集与类别体系 `[待后续实验选型确认]`）。
3. **待补充实验数据与细节**：
   - `[待统一口径]`：时间编码 $\phi(t)$ 维数表述冲突（见[符号表](../concepts/notation-conventions.md)）；
   - `[待补充实验数据]`：数据集、基线（如 `BERT/SciBERT`、`TGN`、`TGN-TRec`、`SCR-NTR`）、门控融合 vs 拼接融合消融实验结果。
