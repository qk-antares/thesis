---
title: "研究点二：意图感知图检索增强的学术文献推荐模型"
type: own-work
status: verified
created: 2026-11-30
updated: 2026-12-28
source:
  - raw/proposal/研究现状.md
  - wiki/own-work/rp1-paper-representation-learning.md
  - wiki/methods/symtax-pipeline.md
  - wiki/methods/litfm-graph-retriever.md
  - wiki/methods/hatten-prefetcher.md
  - wiki/methods/hipporag-ppr-memory.md
  - wiki/methods/citerag-multi-level-rag.md
tags:
  - own-work
  - research-point-2
  - local-citation-recommendation
  - global-citation-recommendation
  - graph-rag
---

# 研究点二：意图感知图检索增强的学术文献推荐模型

- **对应论文章节**：第 4 章（承接第 3 章[研究点一：文献表示学习](rp1-paper-representation-learning.md)输出的融合表示 $\mathbf{z}_n(t)$，并最终集成于第 5 章[个性化推荐系统](rp3-citation-recommendation-system.md)）
- **总体定位**：以统一的“**向量召回 → 意图感知 GraphRAG 扩充 → 证据增强大模型重排**”三阶段架构，同时解决[局部文献推荐与全局文献推荐](../concepts/academic-paper-recommendation.md)两类任务——二者仅在查询输入粒度与意图构造策略上存在差异。
- **技术脉络参照**：[局部文献推荐五大技术范式演进综合](../syntheses/local-citation-recommendation-paradigms.md)。

---

## 1. 统一查询定义（局部 vs. 全局）

给定时刻 $t_q$ 的查询 $x$ 与历史引文网络 $\mathcal{G}_{\mathrm{cite}}^{< t_q} = (\mathcal{V}_{< t_q}, \mathcal{E}_{< t_q}, \mathcal{A})$：
- **局部推荐模式**：$x_{\text{local}} = (T_x, A_x, C_x)$（包含标题、摘要以及含 `[ref]` 占位符的局部上下文句），目标是为具体引用位置精准推荐参考文献；
- **全局推荐模式**：$x_{\text{global}} = (T_x, A_x)$（仅包含待写论文标题与摘要），目标是为整篇论文推荐覆盖多类参考需求的文献列表。

---

## 2. 三阶段核心实现规格

### 2.1 阶段一：基于第 3 章表示与伪查询重建的向量召回模块
> **关键接口约定**：本阶段直接消费第 3 章生成的融合表示 $\mathbf{z}_n(t_q)$（已包含文本语义与时序引文图邻域信息），**不再重复执行 `LitFM` 原版的 1 层邻域均值聚合**，从而消除双重邻域平滑与时序口径冲突。

1. **Query 侧层级编码**：
   - 利用与第 3 章兼容的冻结 `Paragraph Encoder`（`SciBERT` / `SPECTER2`）提取查询字段向量（局部模式 3 字段 $[\mathbf{u}_x^{(T)}, \mathbf{u}_x^{(A)}, \mathbf{u}_x^{(C)}]$，全局模式 2 字段 $[\mathbf{u}_x^{(T)}, \mathbf{u}_x^{(A)}]$）；
   - 经可训的字段类型嵌入与 `Document Encoder` 融合为 $\mathbf{h}_x$，再线性投影为查询向量 $\mathbf{q}_x = \mathbf{W}^q \mathbf{h}_x + \mathbf{b}^q \in \mathbb{R}^{d_1}$。
2. **候选投影与伪查询重建（借鉴 `LitFM`）**：
   - 直接在第 3 章输出的候选表示 $\mathbf{z}_n(t_q)$ 上接任务投影与伪查询重建头：
     $$\mathbf{c}_n = \mathbf{W}^c \mathbf{z}_n(t_q) + \mathbf{b}^c \in \mathbb{R}^{d_1}, \qquad \mathbf{p}_n = \operatorname{MLP}(\mathbf{c}_n) \in \mathbb{R}^{d_1}$$
   - **训练目标**：联合 InfoNCE 对比损失与伪查询 $\ell_1$ 重建损失 $\mathcal{L}_{\text{recall}} = \mathcal{L}_{\text{nce}} + \lambda_{\text{re}} \|\mathbf{v}_{x_{\text{paper}}} - \mathbf{p}_{n^+}\|_1$（相似度为 $\cos(\mathbf{q}_x, \mathbf{c}_n + \mathbf{p}_n)$，训练期严防将查询自身真值边泄漏进第 3 章候选快照）。
   - **种子输出**：检索得分最高的 Top-$K_1$ 候选作为种子集 $V_{K_1}(x)$（如 $K_1 = 50$ 或 $100$）。

### 2.2 阶段二：意图感知的 GraphRAG 引文子图扩充模块
1. **离线引用意图与施引句索引**：
   - 采用基于 `SciCite` 3 类意图（`Background / Method / Result Comparison`）微调的轻量 `SciBERT` 分类器，离线为引文网络每条边 $e=(u,v)$ 的历史施引句 $c_{u\to v}$ 预计算软意图分布 $\mathbf{I}_e \in \Delta^3$ 与冻结施引句向量 $\mathbf{e}_{\text{cite}}(e)$。
2. **局部有向防泄露子图**：
   - 从种子集 $V_{K_1}(x)$ 出发，沿**出边（$s \to v$）**及**受时间戳约束的历史入边/同句共引（$u \to s, t_u < t_q$）**构建局部扩展子图。
3. **单意图 vs. 多意图感知扩充机制（核心创新设计）**：
   - **局部推荐（精确单意图）**：对局部上下文 $C_x$ 实时预测唯一软意图向量 $\mathbf{I}_q \in \Delta^3$ 与语义向量 $\mathbf{e}_q^{(C)}$，按公式计算边权并执行 1~2 跳意图加权扩散：
     $$w(q, e) = \alpha \cos\big(\mathbf{e}_q^{(C)}, \mathbf{e}_{\text{cite}}(e)\big) + (1 - \alpha) \cos(\mathbf{I}_q, \mathbf{I}_e)$$
   - **全局推荐（多意图分流与多元参考）**：由于全局查询仅包含标题与摘要，缺乏单一句子级引用意图，本模块**显式构造多个不同的目标意图向量 $\{\mathbf{I}_q^{(1)}, \mathbf{I}_q^{(2)}, \dots, \mathbf{I}_q^{(M)}\}$**（例如分别对应 `Background`、`Method`、`Result Comparison` 三类典型引用需求，或由标题/摘要分句编码配合不同意图向量），沿引文子图**分意图独立扩展并融合排序**，确保扩充结果同时覆盖理论背景、核心方法与对比基线等多元参考文献。
   - **剪枝与证据绑定**：融合种子初始分与图扩散分，剪枝保留 **Top-$K_2$（$K_2 = 20$）候选**，并为每篇候选保留支撑其入围的最佳历史施引句与图路径 $(p_{\text{path}}, c_{\text{cite}}, \text{intent})$。

### 2.3 阶段三：证据增强的大模型 Listwise 重排模块
- **输入构造**：将查询（局部模式含 `[ref]` 上下文与预测意图；全局模式含标题、摘要及多意图提示）与 Top-20 编号候选（`[ID]` + 标题 + 截断摘要 + 阶段二提取的图路径与匹配历史施引句证据）封装为结构化 Prompt。
- **LoRA Listwise 重排**：基于单卡 A10（24GB）算力边界选用 `Qwen2.5-7B-Instruct`（4-bit QLoRA / 8-bit LoRA 微调，输出 JSON `{"ranked_ids": [...], "reasoning": "..."}`；训练期随机打乱候选序号防位置偏置，推理期未输出 ID 按阶段二分数顺延补齐，结构上实现 **0% 标题幻觉**）。

---

## 3. 实验与消融规划
- **双场景评测**：同时在局部文献推荐与全局文献推荐上对比 `BM25`、`HAtten+SciBERT`、`SymTax`、`CiteBART`、`LitFM`、`TGN-TRec`、`CiteRAG` 等基线；
- **关键消融**：① 替换第 3 章门控融合表示 vs 纯文本/纯 TGN；② 移除伪查询 $\mathbf{p}_n$；③ 对比无扩充 / `SymTax` 频次扩充 / 无意图 `PPR` / **单意图与多意图感知扩充**；④ 移除 Prompt 中的施引句证据 & 对比 Cross-Encoder 重排。
- **数据状态**：`[待补充数据集与实验数据]`。
