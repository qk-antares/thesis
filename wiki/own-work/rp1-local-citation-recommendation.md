---
title: "研究点一：基于引文图与意图推理的局部文献推荐模型 (CiteGRAG)"
type: own-work
status: verified
created: 2026-11-28
updated: 2026-11-29
source:
  - raw/proposal/研究现状.md
  - wiki/methods/symtax-pipeline.md
  - wiki/methods/litfm-graph-retriever.md
  - wiki/methods/hatten-prefetcher.md
  - wiki/methods/hipporag-ppr-memory.md
  - wiki/methods/citerag-multi-level-rag.md
tags:
  - own-work
  - research-point-1
  - local-citation-recommendation
  - graph-rag
---

# 研究点一：基于引文图与意图推理的局部文献推荐模型（`CiteGRAG`）

- **对应论文章节**：第 3 章（采用[实验室模板指南](../style-guides/csu-cs-thesis-structure-guide.md)五节紧凑结构：`3.1 研究动机` → `3.2 问题描述与模型架构` → `3.3 核心方法（3.3.1 召回 / 3.3.2 图扩充 / 3.3.3 重排）` → `3.4 实验与结果分析` → `3.5 本章小结`）
- **总体定位**：[局部文献推荐（Local Citation Recommendation）](../concepts/academic-paper-recommendation.md)，从**静态引文网络与历史施引意图图谱**视角解决写作上下文引用推荐问题，与第 4 章[研究点二（连续时间动态图全局推荐）](rp2-temporal-citation-link-prediction.md)共同集成于第 5 章[个性化推荐系统](rp3-citation-recommendation-system.md)。

---

## 1. 已定稿核心设计决策清单（2026-11-29 对齐确认）

1. **实验基准与算力边界**：以 `LitFM-CS`（或时间防泄露切分的 `ArSyTa` 采样可控子集）为主实验基准，面向单卡 24GB–48GB GPU（如 RTX 4090 / A40 / A800）可复现训练与评测。
2. **召回端解耦设计**：冻结科学预训练编码器（`SciBERT` 或 `SPECTER2`）作为 `Paragraph Encoder`，离线预提全库候选论文的标题/摘要字段向量；在线训练仅更新轻量级 `Document Encoder`（3 字段融合）及 `LitFM` 图投影与伪查询重建层。
3. **图扩充机制**：将扩充视作有向局部 GraphRAG 检索子图扩展，同时利用种子论文的**出边（$s \to v$）**与**时间受限入边/同句共引（$u \to s, t_u < t_q$）**，以“查询-施引句语义相似度 + 软引用意图对齐分”对边赋权并执行 1~2 跳意图加权扩散/束剪枝。
4. **引用意图体系**：采用 `SciCite` 3 类意图（`Background / Method / Result Comparison`），由离线 `SciBERT` 分类器生成软概率向量 $\mathbf{I}_e \in \Delta^3$，避免硬过滤误杀。
5. **重排端范式**：阶段二剪枝至 Top-20 候选并附带“图路径 + 匹配历史施引句与意图证据”，使用 LoRA 微调 `Qwen2.5-7B-Instruct` / `Qwen3-8B` 执行 **Listwise 候选编号重排**（输出有序 ID 列表与推荐理由），从结构上杜绝小模型自由生成标题的幻觉风险。

---

## 2. 详细技术实现规格（对应第 3 章 3.2 ~ 3.3 节）

### 2.1 问题描述与输入输出定义（对应 `3.2.1`）
给定带时间戳的有向学术引文图 $\mathcal{G}_{\mathrm{cite}} = (\mathcal{V}, \mathcal{E}, \mathcal{A})$，其中每个论文节点 $n \in \mathcal{V}$ 包含标题 $T_n$、摘要 $A_n$ 与发表时间戳 $t_n$；每条有向引用边 $e = (u, v) \in \mathcal{E}$ 表示论文 $u$ 引用了论文 $v$，其边属性 $\mathcal{A}(e)$ 包含历史施引句文本 $c_{u\to v}$。

对于写作中时刻 $t_q$ 的查询样本 $x = (T_x, A_x, C_x)$（由当前论文标题 $T_x$、摘要 $A_x$ 与包含 `[ref]` 占位符的局部上下文 $C_x$ 组成），限定时间严格早于查询时刻的可见候选库与子图 $\mathcal{V}_{< t_q}, \mathcal{E}_{< t_q}$，模型目标是输出排名前 $K$ 的最相关被引用文献列表，并为推荐结果提供可追溯的历史施引句证据。

### 2.2 总体三阶段流水线（对应 `3.2.2`）
1. **阶段一（图结构召回）**：`Query` 经字段层级融合 + `LitFM` 增强余弦相似度，从全库召回 Top-$K_1$ 种子节点 $V_{K_1}(x)$（建议 $K_1 = 50$ 或 $100$）。
2. **阶段二（意图引导 GraphRAG 扩充）**：以 $V_{K_1}(x)$ 为种子，在 $\mathcal{G}_{\mathrm{cite}}$ 上沿出边与时间受限入边/共引边执行 1~2 跳意图加权扩散，剪枝保留 **Top-$K_2$（$K_2 = 20$）** 候选及每篇候选的最佳历史施引证据。
3. **阶段三（证据增强 LLM 重排）**：将 Query、Top-20 候选元数据及其图证据封装为编号 Prompt，由 LoRA 微调后的 `7B/8B` LLM 输出 Listwise 有序候选 ID 列表及简要推理依据。

---

### 2.3 模块一：层级感知的图结构召回模块（对应 `3.3.1`）

1. **离线冻结 Paragraph Encoder（零全图重算开销）**：
   - 采用冻结的 `SciBERT`（对比实验中测试 `SPECTER2`）提取各字段 768 维句向量（Mean Pooling 或 `[CLS]`）。
   - 离线为全库候选节点 $n \in \mathcal{V}$ 预计算并缓存 $\mathbf{u}_n^{(T)} = \operatorname{Enc}_{\text{frozen}}(T_n) \in \mathbb{R}^{768}$ 与 $\mathbf{u}_n^{(A)} = \operatorname{Enc}_{\text{frozen}}(A_n) \in \mathbb{R}^{768}$（34 万篇半精度约 1.0 GB 显存/存储），令候选基础表征 $\mathbf{v}_n = \mathbf{u}_n^{(T)} + \mathbf{u}_n^{(A)} \in \mathbb{R}^{768}$。
2. **可训字段级 Document Encoder（Query 侧三字段融合）**：
   - 离线/批内由同一冻结底座提取查询侧三字段向量：$\mathbf{u}_x^{(T)}, \mathbf{u}_x^{(A)}, \mathbf{u}_x^{(C)} \in \mathbb{R}^{768}$；
   - 叠加可学习的字段类型嵌入 $\mathbf{E}_{\text{type}} \in \mathbb{R}^{3 \times 768}$ 构成序列 $\mathbf{U}_x = [\mathbf{u}_x^{(T)}+\mathbf{e}_{\text{type}}^{(1)},\; \mathbf{u}_x^{(A)}+\mathbf{e}_{\text{type}}^{(2)},\; \mathbf{u}_x^{(C)}+\mathbf{e}_{\text{type}}^{(3)}] \in \mathbb{R}^{3 \times 768}$；
   - 经 1 层轻量 `Transformer Encoder` 与多头注意力池化（`Multi-Head Pooling`）聚合为融合向量 $\mathbf{h}_x \in \mathbb{R}^{768}$，再线性投影得查询表示：
     $$\mathbf{q}_x = \mathbf{W}^q \mathbf{h}_x + \mathbf{b}^q \in \mathbb{R}^{d_1}$$
3. **候选邻域消息传递与伪查询重建（复用并适配 `LitFM`）**：
   - 在时间防泄露可见邻域 $\mathcal{N}_{< t_q}(n)$ 上执行 1 层均值消息聚合（训练阶段需显式屏蔽查询论文与真实目标之间的监督边，严防信息泄露）：
     $$\mathbf{c}_n = \mathbf{W}^{c1} \mathbf{v}_n + \frac{1}{|\mathcal{N}_{< t_q}(n)|} \sum_{k \in \mathcal{N}_{< t_q}(n)} \mathbf{W}^{c2} \mathbf{v}_k + \mathbf{b}^c \in \mathbb{R}^{d_1}, \qquad \mathbf{p}_n = \operatorname{MLP}(\mathbf{c}_n) \in \mathbb{R}^{d_1}$$
   - **训练损失**：联合 InfoNCE 对比损失与伪查询 $\ell_1$ 重建损失：
     $$\mathcal{L}_{\text{recall}} = -\frac{1}{|\mathcal{B}|}\sum_{(x, n^+) \in \mathcal{B}} \log \frac{\exp(\cos(\mathbf{q}_x, \mathbf{c}_{n^+} + \mathbf{p}_{n^+}) / \tau)}{\exp(\cos(\mathbf{q}_x, \mathbf{c}_{n^+} + \mathbf{p}_{n^+}) / \tau) + \sum_{n^- \in \mathcal{N}_{\text{neg}}(x)} \exp(\cos(\mathbf{q}_x, \mathbf{c}_{n^-} + \mathbf{p}_{n^-}) / \tau)} + \lambda_{\text{re}} \|\mathbf{v}_{x_{\text{paper}}} - \mathbf{p}_{n^+}\|_1$$
     其中 $\mathbf{v}_{x_{\text{paper}}}$ 为查询所属源论文的基础特征（或投影对齐后的目标向量，令 $\mathbf{p}_{n^+}$ 维度与 $\mathbf{v}_{x_{\text{paper}}}$ 对齐或统一投影至 $d_1$ 维），负样本 $\mathcal{N}_{\text{neg}}(x)$ 结合批内负样本与周期刷新的 Top-100 难负例。
   - **在线召回输出**：$V_{K_1}(x) = \operatorname{argtop}_{n \in \mathcal{V}_{< t_q}} \cos(\mathbf{q}_x, \mathbf{c}_n + \mathbf{p}_n)$，保留归一化召回分 $r_{\text{seed}}(s)$。

---

### 2.4 模块二：引用意图引导的 GraphRAG 扩充模块（对应 `3.3.2`）

1. **离线引用意图与施引句索引**：
   - 使用在 `SciCite` 数据集（`Background`、`Method`、`Result Comparison` 三类）微调后的 `SciBERT` 意图分类器，离线为引文网络每条边 $e=(u, v)$ 的历史施引句 $c_{u\to v}$ 预计算软意图概率向量 $\mathbf{I}_e \in \Delta^3$ 及冻结施引句向量 $\mathbf{e}_{\text{cite}}(e) \in \mathbb{R}^{768}$。
2. **局部有向扩展子图构建（含严格时间门控）**：
   - 对每个种子 $s \in V_{K_1}(x)$，收集两类可解释边：
     - **出边（$s \to v$）**：种子 $s$ 正文引用的目标论文 $v$（天然满足 $t_s < t_q$）；
     - **时间受限入边与同句共引（$u \to s$，要求 $t_u < t_q$）**：历史文献 $u$ 引用 $s$ 的施引边，以及 $u$ 在同一引用上下文/句子中共引的其他文献 $v'$。
3. **意图与语义联合边打分**：
   - 在线对当前查询局部上下文 $C_x$ 预测软意图分布 $\mathbf{I}_q \in \Delta^3$ 并取编码 $\mathbf{e}_q^{(C)} \in \mathbb{R}^{768}$，每条候选边的意图引导权重为：
     $$w(q, e) = \alpha \cos\big(\mathbf{e}_q^{(C)}, \mathbf{e}_{\text{cite}}(e)\big) + (1 - \alpha) \cos(\mathbf{I}_q, \mathbf{I}_e), \quad \alpha \in [0, 1]$$
4. **1~2 跳意图加权扩散 / 束搜索剪枝**：
   - 种子节点初始分取归一化召回分 $R^{(0)}(s)$；
   - 第 1 跳沿加权出/入边传播得分：$R^{(1)}(v) = \max_{e=(u, v)} \text{（或 } \sum \text{）} \gamma_1 \cdot R^{(0)}(u) \cdot w(q, e)$（保留第 1 跳最高分 Top-$B$ 节点作为第 2 跳扩展桥接，第 2 跳衰减系数 $\gamma_2 < \gamma_1$）；
   - 将种子节点初始分与图扩散分融合：$S_{\text{exp}}(v) = \beta R^{(0)}(v) + (1 - \beta) R_{\text{graph}}(v)$，按 $S_{\text{exp}}(v)$ 截断输出 **Top-$K_2$（$K_2 = 20$）候选**，并为每篇候选绑定触发其最高得分的 **1~2 条历史施引句、关系路径与意图标签**作为证据三元组 $(p_{\text{path}}, c_{\text{cite}}, \text{intent})$。

---

### 2.5 模块三：证据增强的大模型 Listwise 重排模块（对应 `3.3.3`）

1. **结构化输入 Prompt 构造**：
   - 输入包含两块：`[Query]`（当前论文标题、摘要、含 `[ref]` 的局部上下文、预测的 Top 引用意图）+ `[Candidates 1..20]`（每篇候选包含 `[ID]`、标题、截断摘要，以及阶段二提取的**图路径与历史施引句证据**）。
2. **LoRA Listwise 编号重排与防偏置训练**：
   - 基座选用 `Qwen2.5-7B-Instruct` 或 `Qwen3-8B`（LoRA `rank=16, alpha=32`），SFT 目标为输出严格 JSON：
     `{"ranked_ids": [id_1, id_2, ..., id_k], "reasoning": "..."}`
   - **训练数据构造防位置偏置**：仅在真值文献位于 Top-20 候选池的样本上构建 SFT 监督数据，并将 `[1..20]` 候选顺序在每个训练样本中**随机打乱（Shuffle）**，监督标签中的排序列表按阶段二先验/真值置顶规则构造。
   - **推理鲁棒性兜底**：解析 JSON 后，若模型输出少于 20 个 ID 或存在重复/越界 ID，先过滤合法唯一 ID，再将未出现在 LLM 输出中的剩余候选按阶段二综合分 $S_{\text{exp}}(v)$ 顺延补齐，保证完整 Top-20 排序与 **0% 标题幻觉**。

---

## 3. 实验与消融验证规划（对应第 3 章 `3.4` 节）

1. **数据集与时间防泄露划分**：
   - 主数据集：`LitFM-CS`（抽取带局部引用上下文的 CS 子图，按发表时间切分 Train / Val / Test），可选补充 `ArSyTa` 时间切分采样集（验证跨数据集泛化）。
2. **评价指标**：
   - 召回阶段：`Recall@K` ($K \in \{10, 20, 50, 100\}$)、`MRR`；
   - 端到端及重排阶段：`Recall@5/10/20`、`NDCG@10/20`、`MRR`、位置感知准确率 `PACA@10/20`（借鉴 `CiteRAG`）、引文幻觉率（检验 0 幻觉特性）及单条查询端到端延迟（ms/s）。
3. **对比基线（覆盖四大流派）**：
   - 传统稀疏与双塔：`BM25`、`HAtten + SciBERT`；
   - 图扩充 SOTA：`SymTax`；
   - 生成式与 RAG SOTA：`CiteBART`、`LitFM-Retriever`、`CiteRAG (RRF + LLM)`。
4. **核心消融矩阵（逐一验证四大创新模块）**：
   - `w/o Hierarchical DocEncoder`（退化为扁平拼接 BERT/SciBERT）；
   - `w/o Pseudo-Query` / `w/o Graph Agg`（消融 `LitFM` 图召回组件）；
   - `w/o Intent-Guided Expansion`（对比：无扩充 vs. `SymTax` 频次扩充 vs. 无意图均权 `PPR` vs. 仅语义施引句排序 vs. 完整意图+语义扩充）；
   - `w/o Graph Evidence in Prompt` 与 `SciBERT Cross-Encoder Reranker` vs. `LoRA 7B/8B Listwise Reranker`；
   - 超参敏感度：$K_1 \in \{20, 50, 100\}$、$\alpha$（语义 vs 意图权重）、跳数（1-hop vs 2-hop）。
5. **当前数据状态**：`[待补充代码与实验数据]`（待后续实验运行后填入具体数值）。
