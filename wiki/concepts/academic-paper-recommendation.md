---
title: "学术文献推荐核心概念与任务边界"
type: concept
status: verified
created: 2026-11-28
updated: 2026-12-01
source:
  - raw/proposal/研究背景.md
  - raw/proposal/研究现状.md
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_arXiv_TGN.pdf
  - raw/literature/pdfs/01_02_02-network-based-rec/2024_SDU-AAAI_TGN-TRec.pdf
  - raw/literature/pdfs/01_02_03-llm-based-rec/2026_WWW_CiteRAG.pdf
tags:
  - concept
  - citation-recommendation
  - ctdg
---

# 学术文献推荐核心概念与任务边界

## 1. 学术文献推荐的三维信息特征
1. **文本语义特征**：集中于论文标题、摘要、关键词及引用上下文，表征研究主题与方法语义。
2. **图结构特征**：以论文为节点、引用关系为有向边的引文网络（及衍生的作者合作、主题知识图谱），揭示知识传播与高阶关联。
3. **时序演化特征**：新论文不断发表并建立新引用，使主题分布与论文学术影响力随时间动态变化。

## 2. 局部文献推荐 vs. 全局文献推荐（统一于研究点二框架）
依据 Tang & Zhang (2009) `[11]` 与 Dai et al. (2018) `[12]` 的经典划分（见[开题背景与研究现状基线](../sources/other/proposal-background-and-survey.md)）：

| 维度 | 局部文献推荐（Local Citation Recommendation） | 全局文献推荐（Global Citation Recommendation） |
| :--- | :--- | :--- |
| **本文架构定位** | **研究点二（第 4 章）** 局部查询模式 | **研究点二（第 4 章）** 全局查询模式（均消费第 3 章表示底座） |
| **查询输入形态** | 标题 + 摘要 + 特定引用占位符 `[ref]` 周围的**局部上下文文本** | **整篇论文的标题与摘要**（无单一局部引用句） |
| **意图建模特征** | 对应单个具体引用意图分布 $\mathbf{I}_q \in \Delta^3$ | 需构造**多意图向量集合 $\{\mathbf{I}_q^{(m)}\}$** 以覆盖背景、方法、对比等多元参考需求 |
| **任务目标** | 为当前句子/论断精准匹配可直接引用的支撑文献 | 为整篇论文或宏观调研输出覆盖全面且高相关性的参考文献列表 |

## 3. 连续时间动态图（CTDG）建模范式
- **离散时间动态图（DTDG）**：按固定时间窗口切分静态图快照序列 $\{\mathcal{G}_1, \mathcal{G}_2, \dots\}$，会丢失窗口内的因果时序顺序。
- **连续时间动态图（CTDG）**：将动态引文网络表示为按时间戳排序的节点事件 $x_i^t$ 与有向引用交互事件 $e_{ij}^t$ 事件流，能在任意时刻 $t$ 维护并查询节点时序嵌入，作为[研究点一（文献表示学习）](../own-work/rp1-paper-representation-learning.md)的时序图分支基础（详见 [TGN 框架](../methods/tgn-framework.md)）。
