# Thesis Wiki Index

> 本文件是知识库的全局内容目录。检索知识库时请先阅读本文件定位目标页面，再按需打开具体条目。
> 页面维护规范见 [schema.md](schema.md)，操作历史见 [log.md](log.md)。

## 1. 文献与原始资料 (`sources/`)

- [Rossi et al. (2020) TGN: 用于动态图深度学习的时序图网络](sources/rossi-2020-tgn.md) — 提出基于节点记忆、Raw Message Store 延迟更新与 1 层时间图注意力的通用 CTDG 框架（`Rossi2020TGN`）。
- [Shen et al. (2024) TGN-TRec: 基于时序图神经网络的动态引文网络论文推荐](sources/shen-2024-tgn-trec.md) — 将 TGN 迁移至 31 万篇 PaperWithCode 动态引文网络，结合 SciBERT 初始化与 Graph Transformer 实现全局推荐（`Shen2024TGNTRec`）。
- [开题资料编译：研究背景与国内外研究现状基线](sources/proposal-background-and-survey.md) — 梳理开题背景、信息过载痛点、局部/全局推荐分类及 `[1]`–`[12]` 初始参考文献清单。

## 2. 方法与代码剖析 (`methods/`)

- [TGN 连续时间动态图通用架构剖析](methods/tgn-framework.md) — 详解 TGN 五大组件、防信息泄漏 Raw Message Store 机制与消融超参规律。
- [TGN-TRec 动态引文网络论文推荐模型剖析](methods/tgn-trec.md) — 详解 TGN-TRec 的 SciBERT 初始化、自学习消息模块、TransConv 卷积与已知局限。

## 3. 核心概念与术语符号 (`concepts/`)

- [学术文献推荐核心概念与任务边界](concepts/academic-paper-recommendation.md) — 界定局部文献推荐 vs 全局文献推荐，及文本/结构/时序三维特征与 CTDG 范式。
- [核心概念与全篇数学符号约定表](concepts/notation-conventions.md) — 统一全篇中英文术语与 CTDG/TGN/BPR 数学符号（含 3 项待统一口径检查项）。

## 4. 个人研究与实验账本 (`own-work/`)

- [研究点一：图结构增强的局部文献推荐方法](own-work/rp1-local-citation-recommendation.md) — 对应第 3 章，已定局部引用上下文推荐定位与图结构增强要求，具体模型方案待补充。
- [研究点二：时序图增强的引文链接预测模型（全局文献推荐）](own-work/rp2-temporal-citation-link-prediction.md) — 对应第 4 章，完整记录 CTDG+GRU+时序注意力+BPR 方案及与 TGN/TGN-TRec 的差异化优化提醒。
- [研究点三（第 5 章）：基于引文网络的学术文献个性化推荐系统](own-work/rp3-citation-recommendation-system.md) — 对应第 5 章，规划引文网络爬取可视化、局部推荐与带增量更新的全局推荐三大功能。

## 5. 跨文献综合与研究脉络 (`syntheses/`)

- [从 TGN 到动态引文推荐的技术演进与差异对比](syntheses/tgn-to-citation-recommendation-evolution.md) — 横向对比 TGN、TGN-TRec 与本文研究点二的核心机制、损失函数与创新切入点。

## 6. 学院规范与范文提炼 (`style-guides/`)

- [实验室硕士学位论文通用结构与写作范式指南](style-guides/csu-cs-thesis-structure-guide.md) — 综合 2025 届 3 篇硕士论文提炼的六章骨架、篇幅配比、摘要与章节写作模板。
- [模板卡片：专业学位硕士论文结构特征（赵婕 2025）](style-guides/tpl-zhao-2025-structure.md) — 电子信息专硕结构模板（含第 1 章三图布局、第 3/4 章三步法及第 5 章多场景展示）。
- [模板卡片：专业学位硕士论文结构特征（刘晓东 2025）](style-guides/tpl-liu-2025-structure.md) — 电子信息专硕结构模板（含 1.3 双难点引出、第 3/4 章四段实验对称结构及部署细节）。
- [模板卡片：学术学位硕士论文结构特征（暨仕佳 2025）](style-guides/tpl-ji-2025-structure.md) — 计算机科学与技术学硕结构模板（含背景数据表、方法双节拆分及可视化实验小节）。
