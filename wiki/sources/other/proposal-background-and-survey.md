---
title: "开题资料编译：研究背景与国内外研究现状基线"
type: source
status: draft
created: 2026-11-28
updated: 2026-12-01
source:
  - raw/proposal/研究背景.md
  - raw/proposal/研究现状.md
  - raw/proposal/国内外研究现状.md
tags:
  - proposal
  - background
  - literature-review
---

# 开题资料编译：研究背景与研究现状

- **原始文档**：`raw/proposal/研究背景.md`、`raw/proposal/研究现状.md`
- **关联页面**：[学术文献推荐概念与问题边界](../../concepts/academic-paper-recommendation.md)、[毕业论文档案](../../../thesis/profile.md)

## 1. 研究背景脉络（来自 `raw/proposal/研究背景.md`）
1. **政策与产出现实依据**：
   - 2025 年 8 月《国务院关于深入实施“人工智能+”行动的意见》`[1]` 强调“人工智能+科学技术”驱动科研范式智能化转型；
   - 《中国科技论文统计与分析》`[2]` 指出 2023 年我国 SCI 收录论文总量超 74 万篇（自 2021 年起连续 3 年居世界第一）。
2. **信息过载与传统检索局限**：
   - Google Scholar / WoS / 知网属于“被动查询获取”而非“主动推荐”`[4]`，依赖浅层关键词匹配，忽视文献时序属性与引用演化路径`[5,6]`。
3. **技术驱动与文献多维特征**：
   - 预训练语言模型（BERT `[7]`）刻画标题/摘要/正文**文本语义特征**`[8]`；
   - 图神经网络（GCN `[9]`）建模引文/合作网络**结构特征**与**时序演化特征**`[10]`（以 Connected Papers 检索视图作直观示例）。

## 2. 研究现状分类依据（来自 `raw/proposal/研究现状.md`）
- 依据 Jie Tang `[11]` 与 Tao Dai `[12]` 等人的定义，学术文献推荐划分为两类：
  - **局部文献推荐（Local Citation Recommendation）**：以写作中特定引用标记（如 `[ ]`）周围的局部上下文文本为输入，在库中检索精确匹配的参考文献。
  - **全局文献推荐（Global Citation Recommendation）**：面向整篇论文的标题、摘要及已引用文献等全局信息，推荐覆盖范围更广的候选参考文献列表。
- **研究点映射的版本说明**：开题阶段的旧规划将局部推荐对应研究点一、全局推荐对应研究点二；当前规划已调整为第 3 章研究点一负责文献表示学习，第 4 章研究点二统一支持局部与全局两种推荐场景，详见[论文档案](../../../thesis/profile.md)。上述任务分类保留为原始资料的概念依据，不再作为当前章节分工。
- 概念形式化梳理见：[学术文献推荐概念与问题边界](../../concepts/academic-paper-recommendation.md)。
- **历史开题综述旧稿（`raw/proposal/国内外研究现状.md`）结构与口径冲突记录**：
  - 该旧稿按“基于文献内容 / 基于协同过滤 / 基于学术网络”三分法组织，包含引文 `[11]`–`[42]` 脉络（TF-IDF、BM25、LDA、Sentence-BERT、SVD、LightGCN、PageRank、GraphSAGE、GAT、HAN、HGT 等，完整 PDF 尚未摄入）。
  - **口径冲突提醒（`superseded`）**：旧稿第 27 行曾提出“以 GSID 生成式语义索引作为研究点一唯一召回机制”，该设想已被 2026-11-30 最终定稿的[研究点一（时序网络增强表示学习）](../../own-work/rp1-paper-representation-learning.md)与[研究点二（层次化向量召回 + 意图图扩充 + LLM 重排）](../../own-work/rp2-intent-guided-paper-recommendation.md)路线取代，后续重写第 1.2 节时需剔除该旧表述。

## 3. 开题材料中已引用的文献清单（待逐篇核验与补充摄入）
> 注：以下条目整理自开题文本参考文献 `[1]`–`[12]`；其中 `[4]` 已完成 PDF 原文摄入，其余条目的完整 PDF 原文尚待陆续投入 `raw/literature/` 进行深度编译。

- `[1]` 国务院 (2025) — 《关于深入实施“人工智能+”行动的意见》 `[政策文件]`
- `[2]` 中国科技论文统计与分析课题组 (2025) — 2023年中国科技论文统计与分析简报
- `[3]` Liu et al. (SIGIR 2024) — SelfGNN（引用作信息过载背景）
- `[4]` Shen et al. (SDU@AAAI 2024) — **已核验原文**：[TGN-TRec](../01_02_02-network-based-rec/shen-2024-tgn-trec.md)
- `[5]` 扎法 (2021, 东南大学博论) — 基于异构网络嵌入的个性化研究论文推荐 `[待摄入原文]`
- `[6]` Zhang et al. (KBS 2025) — Enhanced TGN for predicting future citations `[高度相关，建议后续摄入原文]`
- `[7]` Devlin et al. (NAACL 2019) — BERT `[基础模型]`
- `[8]` 谢翌 (2021, 山东大学博论) — 学术论文推荐关键问题研究 `[待摄入原文]`
- `[9]` Kipf & Welling (ICLR 2017) — GCN `[基础模型]`
- `[10]` Geng et al. (CIKM 2022) — Modeling dynamic heterogeneous graph and node importance for future citation prediction `[高度相关，建议后续摄入]`
- `[11]` Tang & Zhang (PAKDD 2009) — Topic-based citation recommendation（局部推荐经典定义）
- `[12]` Dai et al. (JAIHC 2018) — Explore semantic topics and author communities for citation recommendation（全局推荐定义）
