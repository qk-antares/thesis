---
title: "核心概念与全篇数学符号约定表"
type: concept
status: needs-review
created: 2026-11-28
updated: 2026-11-28
source:
  - raw/proposal/研究点二：时序图增强的引文链接预测模型.md
  - raw/literature/2020_arXiv_TGN.pdf
  - thesis/profile.md
tags:
  - concept
  - notation
---

# 核心概念与全篇数学符号约定表

> 本文件作为全篇《图结构增强的学术文献推荐方法》术语与数学符号的唯一权威基准，写作与润色时必须严格对齐。

## 1. 专业术语中英文对照表

| 中文术语 | 英文全称 | 缩写 | 首次出现及后文约定 |
| :--- | :--- | :--- | :--- |
| 信息过载 | Information Overload | — | 首次附英文 |
| 预训练语言模型 / BERT | Bidirectional Encoder Representations from Transformers | BERT | 图/文统一简称 BERT |
| 图神经网络 | Graph Neural Network | GNN | 首次“图神经网络（Graph Neural Network，简称 GNN）” |
| 图卷积网络 | Graph Convolutional Network | GCN | 首次附英文及简称 |
| 连续时间动态图 | Continuous-time Dynamic Graph | CTDG | 首次“连续时间动态图（CTDG）” |
| 离散时间动态图 | Discrete-time Dynamic Graph | DTDG | 首次“离散时间动态图（DTDG）” |
| 时序图网络 | Temporal Graph Network | TGN | 核心基础模型简称 TGN |
| 门控循环单元 | Gated Recurrent Unit | GRU | 首次附英文及简称 |
| 局部文献推荐 | Local Citation Recommendation | — | 研究点一任务名 |
| 全局文献推荐 | Global Citation Recommendation | — | 研究点二任务名 |
| 信息泄漏 | Information Leakage | — | 时序批训练防泄漏核心术语 |

## 2. 全局数学符号表（重点对齐第 4 章 / TGN）

| 符号 | 含义 | 说明与备注 |
| :--- | :--- | :--- |
| $\mathcal{G}$ | 连续时间动态引文图 | $\mathcal{G} = \{x_i^t \mid i\in\mathcal{V}, t\in\mathcal{T}\} \cup \{e_{ij}^t \mid (i,j)\in\mathcal{E}, t\in\mathcal{T}\}$ |
| $\mathcal{V}_{\mathcal{T}}, \mathcal{E}(\mathcal{T})$ | 时间范围 $\mathcal{T}$ 内的论文节点集与引用边集 | — |
| $x_i^t$ | 时刻 $t$ 的节点事件 | 新论文加入或节点特征更新 |
| $e_{ij}^t$ | 时刻 $t$ 论文 $i$ 引用论文 $j$ 的有向交互事件 | 有向边 $i \rightarrow j$ |
| $s_i^{t^-}, s_i^t$ | 节点 $i$ 在时刻 $t$ 交互前/更新后的记忆状态 | 记为向量（建议统一加粗 $\mathbf{s}_i^t$ 或统一不加粗，各章保持一致） |
| $m_{i\rightarrow j}^t, m_i^t$ | 交互消息与节点 $i$ 在批内聚合后的消息 | 双向 $\operatorname{msg}_s, \operatorname{msg}_d$ 与聚合 $\operatorname{agg}(\cdot)$ |
| $\Delta t$ | 当前时间与节点上次交互时间戳之差 | $\Delta t = t - t^-$ |
| $\mathcal{N}_i^t$ | 节点 $i$ 在时刻 $t$ 截至的时序邻居集合 | — |
| $\phi(\cdot)$ | 连续时间编码函数 | 将标量时间间隔映射为向量 |
| $h_i^{l,t}, z_i^t$ | 第 $l$ 层时序图注意力输出与最终节点时序嵌入 | $z_i^t = h_i^{L,t}$ |
| $\operatorname{Score}(e_{ij}^t)$ | 论文 $i$ 与论文 $j$ 在时刻 $t$ 的链接预测得分 | 研究点二采用内积 $z_i^t \cdot z_j^t$ |
| $\mathcal{L}_{\mathrm{BPR}}$ | 贝叶斯个性化排序（BPR）损失 | 对比真实边 $e_{ij}^t \in \mathcal{D}$ 与负采样边 $e_{ij}^{t-}$ |

## 3. 待统一口径检查项 (`needs-review`)
1. **时间编码 $\phi(t)$ 输出维度写法**：`raw/proposal/研究点二...md` 中同时写为 $\phi:\mathbb{R}^+\to\mathbb{R}^d$ 与 $\phi(t)=\frac{1}{d}[\cos(\omega_1 t),\sin(\omega_1 t),\dots,\cos(\omega_d t),\sin(\omega_d t)]$（括号内共有 $2d$ 项分量，且原版 TGAT/TGN 归一化因子常为 $\frac{1}{\sqrt{d}}$ 或输入 $d/2$ 个频率参数）。定稿第 4 章时建议统一修正为 $\phi:\mathbb{R}^+\to\mathbb{R}^{2d}$（或取 $d/2$ 组频率使总维数为 $d$），避免审稿专家质疑笔误。
2. **向量排版规范**：`研究点二` 中矩阵 $W_{ir}$ 与向量 $s_i^t, z_i^t$ 未加粗，而 `TGN` 原文与部分模板采用粗体向量 $\mathbf{s}_i, \mathbf{z}_i$ 与大写矩阵 $\mathbf{W}$。建议在定稿第 3、4 章统一一种格式。
3. **第 3 章（局部文献推荐）符号空间预留**：确定研究点一具体方法后，在此表补充局部上下文文本、引用标记位置及图结构符号，避免与 $\mathcal{G}, \mathcal{V}, s_i^t, z_i^t$ 发生冲突。
