---
title: "研究点一：图结构增强的局部文献推荐方法"
type: own-work
status: draft
created: 2026-11-28
updated: 2026-11-28
source:
  - raw/proposal/研究现状.md
tags:
  - own-work
  - research-point-1
  - local-citation-recommendation
---

# 研究点一：图结构增强的局部文献推荐方法

- **对应论文章节**：第 3 章
- **总体题目约束**：须隶属于《图结构增强的学术文献推荐方法》，从**图结构视角**（引文网络、知识图谱、图神经网络等）增强文献推荐。
- **任务定义**：[局部文献推荐（Local Citation Recommendation）](../concepts/academic-paper-recommendation.md) —— 针对撰写中论文特定引用标记（`[ ]`）周围的局部上下文文本，在候选库中精准检索与该上下文语义及知识关联匹配的参考文献（参考[开题背景与研究现状基线](../sources/proposal-background-and-survey.md)）。

## 1. 当前已确认定位
- 与第 4 章[研究点二（全局文献推荐）](rp2-temporal-citation-link-prediction.md)形成“**局部微观引用上下文推荐 → 全局宏观时序引文网络链接预测**”的双层互补结构。
- 第 5 章[原型系统](rp3-citation-recommendation-system.md)中对应“局部文献推荐功能”，支持根据局部上下文生成可交互推荐列表并查看摘要、发表时间、期刊/会议及一键导入引用列表。

## 2. 待明确与待补充项 (`[待补充]`)
- `[待补充方法设计]`：研究点一具体模型架构（如何融合局部文本上下文与引文图/知识图谱/异构图结构增强推荐）。
- `[待补充文献摄入]`：局部文献推荐代表性基线论文与相关代码仓库（放入 `raw/literature/` 与 `raw/code/` 后运行 `wiki-ingest`）。
- `[待补充实验数据]`：数据集、对比基线、评价指标及主实验/消融结果。
