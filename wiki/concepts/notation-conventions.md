---
title: "核心概念与全篇数学符号约定表"
type: concept
status: verified
created: 2026-11-28
updated: 2026-12-01
source:
  - raw/proposal/研究点二：时序图增强的引文链接预测模型.md
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_arXiv_TGN.pdf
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
| 局部文献推荐 | Local Citation Recommendation | — | 研究点二局部模式 |
| 全局文献推荐 | Global Citation Recommendation | — | 研究点二全局模式 |
| 信息泄漏 | Information Leakage | — | 时序批训练防泄漏核心术语 |

## 2. 全局数学符号表（第 3 章与第 4 章符号严格隔离与接口对齐）

### 2.1 第 3 章符号（研究点一：文本+时序门控融合的学术文献表示学习）

| 符号 | 含义 | 说明与备注 |
| :--- | :--- | :--- |
| $\mathcal{G} = \{x_i^t\} \cup \{e_{ij}^t\}$ | 连续时间动态引文图（CTDG） | $x_i^t$ 为节点事件，$e_{ij}^t$ 为时刻 $t$ 论文 $i$ 引用论文 $j$ 的有向边 |
| $\mathcal{V}_{\mathcal{T}}, \mathcal{E}(\mathcal{T})$ | 时间范围 $\mathcal{T}$ 内的论文节点集与引用边集 | — |
| $\mathbf{u}_n^{(T)}, \mathbf{u}_n^{(A)}$ | 冻结 `Paragraph Encoder` 提取的候选标题与摘要 768 维向量 | — |
| $\mathbf{h}_n^{\text{text}}$ | 层级文本编码分支输出的候选论文静态语义表征 | 经 `Document Encoder` 融合标题与摘要得到 |
| $\mathbf{s}_i^{t^-}, \mathbf{s}_i^t$ | 节点 $i$ 在时刻 $t$ 交互前/更新后的记忆状态 | 由 GRU 记忆模块维护 |
| $\mathbf{m}_{i\rightarrow j}^t, \mathbf{m}_i^t$ | 双向交互消息与节点 $i$ 在批内聚合后的消息 | $\operatorname{msg}_s, \operatorname{msg}_d$ 与聚合 $\operatorname{agg}(\cdot)$ |
| $\Delta t$ | 当前时间与节点上次交互时间戳之差 | $\Delta t = t - t^-$ |
| $\mathcal{N}_i^t$ | 节点 $i$ 截至时刻 $t$ 的时序邻居集合 | — |
| $\phi(\cdot)$ | 连续时间编码函数 | 将标量时间间隔映射为向量 |
| $\mathbf{h}_n^{l,t}, \mathbf{h}_n^{\text{temp}}(t)$ | 第 $l$ 层时序图注意力输出与最终时序图表示 | $\mathbf{h}_n^{\text{temp}}(t) = \mathbf{h}_n^{L,t}$ |
| $\mathbf{g}_n^t, \mathbf{z}_n(t)$ | 门控融合权重与第 3 章最终输出的融合文献表示 | $\mathbf{z}_n(t) = \mathbf{g}_n^t \odot \mathbf{h}_n^{\text{text}} + (1-\mathbf{g}_n^t)\odot \mathbf{h}_n^{\text{temp}}(t)$ |
| $\mathcal{L}_{\mathrm{BPR}}$ | 贝叶斯个性化排序（BPR）损失 | 用于引文链接预测下游任务优化 |

### 2.2 第 4 章符号（研究点二：基于 $\mathbf{z}_n(t)$ 与意图推理的文献推荐）

| 符号 | 含义 | 说明与备注 |
| :--- | :--- | :--- |
| $x = (T_x, A_x[, C_x])$ | 文献推荐查询样本 | 局部模式含局部上下文 $C_x$；全局模式仅含标题 $T_x$、摘要 $A_x$ |
| $\mathbf{u}_x^{(T)}, \mathbf{u}_x^{(A)}, \mathbf{u}_x^{(C)}$ | 查询端冻结底座提取的字段向量 | 局部 3 字段，全局 2 字段 |
| $\mathbf{h}_x, \mathbf{q}_x$ | 查询层级融合表征与召回空间投影向量 | $\mathbf{q}_x = \mathbf{W}^q \mathbf{h}_x + \mathbf{b}^q$ |
| $\mathbf{c}_n, \mathbf{p}_n$ | 基于第 3 章 $\mathbf{z}_n(t_q)$ 的候选投影与伪查询重建向量 | $\mathbf{c}_n = \mathbf{W}^c \mathbf{z}_n(t_q) + \mathbf{b}^c$，$\mathbf{p}_n = \operatorname{MLP}(\mathbf{c}_n)$ |
| $\mathbf{I}_q, \mathbf{I}_q^{(m)}, \mathbf{I}_e \in \Delta^3$ | 查询单意图、全局多意图与历史施引边软意图分布 | `Background / Method / Result Comparison`（`SciCite`） |
| $w(q, e),\ S_{\mathrm{exp}}(v)$ | 意图与语义联合驱动的图扩充边权重与扩充排序分 | $\alpha \cos(\mathbf{e}_q, \mathbf{e}_{\text{cite}}(e)) + (1-\alpha)\cos(\mathbf{I}, \mathbf{I}_e)$ |
| $V_{K_1}(x), E_{K_2}(x)$ | 阶段一召回种子集与阶段二图扩充剪枝候选集 | 默认 $K_1=50/100$，$K_2=20$（附绑定路径 $p_{\text{path}}$、施引句 $c_{\text{cite}}$） |
| $\mathcal{L}_{\mathrm{recall}},\ \mathcal{L}_{\mathrm{rank}}$ | 召回对比-重建联合损失与位置加权列表重排损失 | 式 `(4-7)` 与式 `(4-14)` |

## 3. 待统一口径检查项 (`needs-review` / 已落实修正)
1. **时间编码 $\phi(\Delta t)$ 输出维度写法（已于第 3 章定稿统一）**：针对 `raw/proposal/研究点二...md` 中 $\phi:\mathbb{R}^+\to\mathbb{R}^d$ 与括号内 $2d$ 项正余弦分量不一致的笔误，第 3 章（式 `3-9`）已统一修正为 $\phi(\Delta t)=\sqrt{2/d_{\text{time}}}[\cos(\omega_1\Delta t),\sin(\omega_1\Delta t),\dots,\cos(\omega_{d_{\text{time}}/2}\Delta t),\sin(\omega_{d_{\text{time}}/2}\Delta t)]^\top \in \mathbb{R}^{d_{\text{time}}}$（偶数维 $d_{\text{time}}$，共 $d_{\text{time}}/2$ 组频率参数）。
2. **向量粗体排版规范（第 3 章已全面落实）**：第 3 章统一对向量 $\mathbf{u}_n^{(T)}, \mathbf{u}_n^{(A)}, \mathbf{h}_n^{\text{text}}, \mathbf{s}_i^t, \mathbf{m}_i^t, \mathbf{h}_n^{\text{temp}}(t), \mathbf{g}_n^t, \mathbf{z}_n(t)$ 与矩阵 $\mathbf{W}, \mathbf{U}, \mathbf{H}_{\text{doc}}$ 使用粗体；GRU 内部更新门记为 $\mathbf{u}_i^{\mathrm{gru},t}$ 以避免与输出表示 $\mathbf{z}_n(t)$ 符号冲突。第 4 章撰写时须沿用同一排版规范。
