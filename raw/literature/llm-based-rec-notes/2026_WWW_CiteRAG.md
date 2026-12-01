# What Should I Cite? A RAG Benchmark for Academic Citation Prediction

> **中文译名**：我该引用什么？面向学术引文预测的检索增强生成（RAG）基准
> **作者与机构**：Leqi Zheng* (Tsinghua University), Jiajun Zhang* (USTC), Canzhi Chen* (BIT), Chaokun Wang† (Tsinghua University), Hongwei Li (Tsinghua University), Yuying Li (Tsinghua University), Yaoxin Mao (BIT), Shannan Yan (Tsinghua University), Zixin Song (Tsinghua University), Zhiyuan Feng (Tsinghua University), Zhaolu Kang (Peking University), Zirong Chen (Tsinghua University), Hang Zhang (Tsinghua University), Qiang Liu (CASIA), Liang Wang (CASIA), Ziyang Liu (Tsinghua University)
> **发表会议 / 年份**：WWW '26 (Proceedings of the ACM Web Conference 2026, April 13–17, 2026, Dubai, UAE)
> **研究标签**：`RAG` `Citation Prediction` `Benchmark` `Contrastive Learning` `LLM Evaluation`
> **PDF 原文备份**：[2026_WWW_CiteRAG.pdf](../llm-based-rec-pdf/2026_WWW_CiteRAG.pdf)
> **代码 / 项目主页**：https://github.com/LQgdwind/CiteRAG
> **一句话总结（TL;DR）**：针对现有引文预测基准任务过于简化、忽视文献层级结构且缺乏系统化 RAG 评测框架的痛点，本文提出了包含 554,719 篇三层级语料库与双粒度（列表级/位置级）任务的 CiteRAG 基准，并设计了对比微调多级混合检索器 CitationRetriever-8B 与微调生成器 CitationGenerator-30B，在显著提升引文预测精度的同时将幻觉率从 17.4% 降至 4.9%。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 随着 Web 学术出版物数量激增，学者在海量文献中检索相关先驱工作的难度不断上升。引文预测（Citation Prediction）旨在根据待撰写或待发表论文的内容自动推荐恰当的参考文献，不仅能帮助研究者发现相关工作、提升引用质量并促进跨学科创新，也为计算社会科学（Computational Social Science）揭示科学知识传播与演化规律提供分析工具。
- 近年来，检索增强生成（RAG）成为缓解大语言模型（LLM）在领域特定或时效性任务中产生幻觉与过时知识的主流范式，但在学术引文预测这一需兼顾全文/局部语境和文献结构化推理的场景下，尚缺乏专门且系统的 RAG 评测基准。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（任务定义过度简化）**：现有基准多将引文预测简化为固定语料库内的二分类问题或粗粒度文档级检索问题，脱离真实写作场景——学者在实际写作中往往需要针对引言、方法或实验等特定段落进行细粒度引用查询，或一次性生成完整的参考文献列表。
- **痛点 2（忽视科学文献的层级结构）**：学术论文具有天然的层次化与修辞组织结构（标题、摘要、引言、正文、结论等），现有基准（如 SciDocs、REASONS、LitSearch 等）常将其扁平化处理，或直接假设可获取全量文本知识图谱，忽略了现实中因版权与付费墙导致的全文获取受限问题及多粒度信息密度差异。
- **痛点 3（方法设计与评测体系缺失）**：已有方法大多仅对通用稠密检索器进行简单微调，难以捕捉超越表面语义相似度的复杂引文依赖关系（如共享方法学、领域引用惯例等），且随候选集扩大检索性能迅速下降；同时现有工作缺乏涵盖检索、生成、幻觉率（Hallucination）与引用多样性（Diversity）的多维度 RAG 评测框架（如 Deep Research 类 Agent 偏重探索而非标准化基准）。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：将学术引文预测形式化为两种不同粒度的 RAG 问题，从大规模候选语料库 $\mathcal{C} = \{c_1, c_2, \dots, c_n\}$ 中预测目标引用：
  1. **Task 1：列表级引文预测（List-Specific Citation Prediction，粗粒度）**：给定查询论文 $q$ 的标题 $T_q$ 与摘要 $A_q$，生成按引用相关性排序的参考文献列表：
     $$R_q = (r_1, r_2, \dots, r_k), \quad r_i \in \mathcal{C}$$
     其中映射函数 $f: (T_q, A_q) \rightarrow R_q$ 输出长度为 $k$ 的有序序列。
  2. **Task 2：位置级引文预测（Position-Specific Citation Prediction，细粒度）**：给定查询论文 $q$ 的标题 $T_q$、摘要 $A_q$ 及包含若干引用占位符 $\{[ref]_1, [ref]_2, \dots, [ref]_m\}$ 的章节文本 $S_q$，针对每个占位符 $[ref]_i$ 及其局部上下文 $\mathcal{X}_i \subset S_q$，预测最匹配的参考论文：
     $$\hat{r}_i = g(T_q, A_q, \mathcal{X}_i; \mathcal{C}), \quad \hat{r}_i \in \mathcal{C}$$
- **主要贡献**：
  1. **双粒度任务与评测数据集构建**：定义 Task 1（列表级，7,267 条样本）与 Task 2（位置级，8,541 条样本），覆盖粗粒度全局推荐与细粒度上下文局部推荐，支持端到端检索与生成评测。
  2. **大规模三层级增量语料库构建**：从 Google Scholar 采集近十年计算机科学 10 个子领域的 554,719 篇论文，构建包含 Level 1/2/3 的三层结构化语料库及支持持续更新的增量构建流水线。
  3. **多层级混合 RAG 框架**：提出融合三层检索的混合检索策略，通过对比学习微调出专用 8B 检索器 `CitationRetriever-8B`，并结合监督微调的领域生成器 `CitationGenerator`（4B / 30B）。
  4. **开源评测工具包与多维度基准实验**：涵盖闭源商业 API、开源 LLM 与微调模型，并引入位置感知准确率 PACA@k、引用多样性熵（CDE）及幻觉率（Halluc.）进行系统对比。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：纯文本与结构化元数据（ChatML 对话格式封装），无图像或图结构张量输入。外部知识库为三层结构化文献语料库 $\mathcal{D}^1, \mathcal{D}^2, \mathcal{D}^3$（共 554,719 篇论文，包含 `arxiv_id`、`title`、`abstract`、`authors`、`categories`、`primary_category`、`published`、`comments`、`journal_ref`、`citations`、`sections` 等元数据）。
- **Task 1 输入**：System Prompt（任务要求、检索器接口说明与 JSON 输出规范）+ User Prompt（查询论文标题 $T_q$、摘要 $A_q$，以及 RAG 模式下检索返回的 Top-$R$ 篇候选论文列表，每篇以 `{'title', 'abstract'}` 字典提供；ICL 模式下还附带代表性示例）。
- **Task 2 输入**：在 Task 1 基础上，User Prompt 额外提供包含精确引用占位符 `[ref]` 标记的正文章节文本 $S_q$（即局部上下文 $\mathcal{X}_i$）。
- **输入构造与预处理**：
  - **语料库三层切片**：
    - `Level 1`（$\mathcal{D}^1$）：领域分类 + 标题 + 摘要（采用 200~400 tokens 固定长度前缀切片策略，兼顾受版权/付费墙限制时的通用可得性）。
    - `Level 2`（$\mathcal{D}^2$）：Level 1 + 模式匹配抽取的引言（Introduction）部分（移除引用标记以消除泄露干扰）。
    - `Level 3`（$\mathcal{D}^3$）：去除参考文献列表后的全文 + 结论（Conclusion）部分（同样移除引用标记）。
  - **检索查询构造**：统一以查询论文的标题和摘要 $q=(T_q, A_q)$ 作为检索输入编码为稠密向量（最大序列长度 4,608），在 $\mathcal{D}^1, \mathcal{D}^2, \mathcal{D}^3$ 上并行检索。
  - **防数据泄露隔离**：所有进入 Task 1 或 Task 2 训练/测试集的论文均从外部检索语料库中永久移除。

### 2.2 整体处理流程（Overall Pipeline）
整体框架分为三个阶段：首先构建三层级外部文献语料库并构造防泄露的 Task 1 / Task 2 问答数据集；接着利用对比学习微调多级混合检索器 `CitationRetriever-8B`，对查询在三个层级并行检索并用倒数排名融合（RRF）得到候选文献；最后将原始论文信息与 Top-$R$ 检索摘要拼接为 ChatML Prompt 输入生成器（`CitationGenerator` 或基线 LLM），输出结构化引文列表与推理依据。

```mermaid
flowchart LR
    A["阶段1: 数据采集与三层语料构建<br/>Level 1(标题+摘要) / Level 2(+引言) / Level 3(全文)"] --> B["阶段1b: 任务数据过滤与防泄露切分<br/>Task 1 (7,267) / Task 2 (8,541) 从语料库移除"]
    B --> C["阶段2a: 对比学习微调检索器<br/>CitationRetriever-8B (400k 正样本对)"]
    A --> D["阶段2b: 多级并行检索<br/>R_k^1, R_k^2, R_k^3 = Retrieve(q, D^1/2/3)"]
    C --> D
    D --> E["倒数排名融合 (RRF)<br/>R_k* = S(R_k^1, R_k^2, R_k^3) 取 Top-R"]
    E --> F["阶段3: 生成器 SFT / RAG 推理<br/>ChatML Prompt (论文文本 + Top-R 摘要)"]
    F --> G["结构化 JSON 输出<br/>Task 1: 排序标题列表 + reasoning<br/>Task 2: [ref] 对应标题列表 + reasoning"]
```

1. **阶段一：多级语料库与双粒度数据集构建**
   - 根据领域文献规模采用动态采集策略（<2,000 篇按年直查、2,000~12,000 篇按月、>12,000 篇按周），从 Google Scholar 收集 CS 10 个子领域论文；清洗非标准引用与重复元数据，构建 Level 1/2/3 语料库；针对 Task 2 定位引用频率最高的 3 个章节并保留各章节高频前 3 个有效引用作为 `[ref]` 占位符（剔除单篇文献在同一章节出现超 10 次的样本以防引用偏置）。
2. **阶段二：对比微调与多层级混合检索（Multi-Level Hybrid Retrieval）**
   - 形式化定义为 $\mathcal{M} = (\text{Encode}, \text{Retrieve}, S)$。从训练语料中抽取 30,000 篇查询论文及其参考文献，跨三个粒度层级构造 400,000 个 $(q, d^+)$ 正样本对微调 `Qwen3-Embedding-8B`。
   - 推理检索时，用查询论文的标题和摘要对 $\mathcal{D}^1, \mathcal{D}^2, \mathcal{D}^3$ 并行执行 Top-$k$ 相似度搜索，得到 $\mathcal{R}_k^1, \mathcal{R}_k^2, \mathcal{R}_k^3$，再通过倒数排名融合（Reciprocal Rank Fusion, RRF）合并为最终检索排序 $\mathcal{R}_k^* = S(\mathcal{R}_k^1, \mathcal{R}_k^2, \mathcal{R}_k^3)$，选取 Top-$R$ 篇论文的标题与摘要提供给生成器。
3. **阶段三：多范式生成器适配与协同推理**
   - 对比并结合四种生成范式：（1）Few-shot ICL；（2）纯 RAG（`R=5` 或 `R=10`）；（3）纯 SFT（在 Task 1 & Task 2 的 ChatML QA 数据上微调 `Qwen3-4B` 与 `Qwen3-Coder-30B`）；（4）SFT + RAG（在训练与推理阶段均融入多级检索结果）。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **检索器**：输出查询 $q$ 与语料库各层级文档 $d$ 的余弦相似度排序分数，用于筛选 Top-$R$ 相关参考论文。
  - **生成器**：严格遵循 JSON Schema 输出预测序列与防幻觉推理过程：
    - Task 1 输出 `{"titles": ["Reference Title 1", ..., "Reference Title {list_len}"], "reasoning": "..."}`（排序后的候选参考文献标题列表及选择逻辑）。
    - Task 2 输出 `{"citations": [{"ref_index": i, "titles": ["Title 1", ..., "Title {top_k}"], "reasoning": "..."}, ...]}`（每个 `[ref]` 占位符对应的 Top-$k$ 候选引用标题及上下文匹配理由）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **检索器微调**：采用带温度缩放的 InfoNCE 对比损失：
    $$\mathcal{L} = -\log \frac{\exp(\text{sim}(q, d^+) / \tau)}{\sum_{d^- \in \mathcal{N}(q)} \exp(\text{sim}(q, d^-) / \tau) + \exp(\text{sim}(q, d^+) / \tau)}$$
    其中 $\text{sim}(\cdot,\cdot)$ 为余弦相似度，$\tau$ 为温度参数，负样本 $\mathcal{N}(q)$ 来自近似最近邻（ANN）挖掘与批内负样本（in-batch negatives）。
  - **生成器微调**：基于 Megatron-LM 在 ChatML 格式的 Task 1 与 Task 2 QA 对上进行监督微调（标准自回归交叉熵/下一词元预测损失；文中未单独列出交叉熵公式细节）。
- **推理阶段输出方式（Inference）**：
  - 开源模型通过 vLLM 部署，闭源模型调用官方 API；为保证输出确定性与聚焦性，统一设置采样温度 `temperature = 0.1`、`presence_penalty = 1.0`（GPT-o3 不支持自定义 temperature/max_tokens，Claude 系列不支持 presence_penalty）。生成器直接自回归解码出 JSON 字符串后解析出排序标题列表进行评测。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `CiteRAG Corpus` | 计算机科学 10 个子领域（AI & ML, DB & DM, Systems, Networks, Security, Theory, Programming, HCI, Computing, Others），来源 Google Scholar（近十年） | 554,719 篇论文 | 三层级文本组织（Level 1 标题+摘要；Level 2 +引言；Level 3 全文去参考文献+结论）+ 元数据（`arxiv_id`, `authors`, `categories`, `published`, `citations` 等） | 训练/测试样本已从语料中永久剔除；从中抽取 30,000 篇查询论文构造 400,000 个跨层级正样本对用于微调检索器 |
| `Task 1 (List-Specific)` | 同上 CS 多子领域（经非标准引用与元数据质量过滤） | 7,267 条实例（论文） | 输入为论文 `title` + `abstract`（+ RAG 检索到的 Top-$R$ 论文标题摘要）；标注为该论文完整的真实参考文献标题列表及 ChatML JSON 推理模板 | 训练集：5,557 篇；测试集：1,710 篇（无单独 Val 说明，文中未明确说明是否拆分验证集） |
| `Task 2 (Position-Specific)` | 同上 CS 多子领域（定位引用最多的前 3 个章节及各章最高频前 3 个有效引用） | 8,541 条实例（占位符/上下文样本） | 输入为论文 `title` + `abstract` + 含 `[ref]` 占位符的正文章节文本（+ Top-$R$ 检索结果）；标注为各 `[ref]` 位置对应的真实引用文献标题及理由 | 训练集：7,876 篇论文；测试集：665 篇论文 |

> 补充说明：所有非标准引用（如重复引用、引用格式错误）及单个参考文献在同一章节出现超过 10 次的论文均被过滤，以保障评测多样性与防止偏置；Task 1 与 Task 2 涵盖的论文均已从检索候选语料库中删除以杜绝数据泄露。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Recall@k`（检索器） | ↑ | $\frac{\|\text{Retrieved}@k \cap \text{Relevant}\|}{\|\text{Relevant}\|}$，评测 $k \in \{20, 50\}$ | 检索器召回覆盖率 |
| `MRR@k`（检索器） | ↑ | $\frac{1}{\|Q\|} \sum_{i=1}^{\|Q\|} \frac{1}{\text{rank}_i}$（排名超出 $k$ 计 0），评测 $k \in \{20, 50\}$ | 检索器首位相关排序质量 |
| `Recall@k`（Task 1） | ↑ | $\frac{\|\text{Predicted}@k \cap \text{GroundTruth}\|}{\|\text{GroundTruth}\|}$，评测 $k \in \{20, 40\}$ | 列表级预测覆盖率 |
| `NDCG@k`（Task 1） | ↑ | $\text{DCG}@k / \text{IDCG}@k$，其中 $\text{DCG}@k = \sum_{i=1}^k \frac{2^{\text{rel}_i} - 1}{\log_2(i+1)}$，评测 $k \in \{20, 40\}$ | 列表级相关性与排序质量 |
| `Hit@k`（Task 1） | ↑ | 前 $k$ 个预测结果中命中的真实参考文献**绝对数量**（absolute number of correct predictions），评测 $k \in \{20, 40\}$ | 列表级绝对命中数量 |
| `PACA@k`（Task 2，本文提出） | ↑ | 位置感知引用准确率：$\frac{1}{N} \sum_{i=1}^N \sum_{j \in \text{correct}@k} (1 - \frac{\text{rank}_j - 1}{k})$，对靠前排名赋予线性更高权重，评测 $k \in \{10, 20, 40\}$ | 位置级预测准确率与排序位置质量 |
| `CDE`（本文提出） | ↑ | 引用多样性熵：$-\sum_{i=1}^C p_i \log_2(p_i)$，$p_i$ 为预测文献在类别 $i$ 中的占比，最大值 $\log_2(C)$ | 跨研究类别的引用多样性 |
| `Halluc.`（幻觉率） | ↓ | $\frac{\|P \setminus V\|}{\|P\|} \times 100\%$，$V$ 为可在现实文献数据库中核验存在的论文集合 | 生成可靠性与防捏造引用能力 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **检索器基线**：稀疏检索 `TF-IDF`、`BM25`；通用稠密嵌入模型 `BGE-M3`、`All-MPNet-Base-V2`、`Multilingual-E5-Large`、`Qwen3-Embedding-8B`。
  - **闭源 LLM**：OpenAI (`GPT-5`, `GPT-o3`)、Anthropic (`Claude-3.5`, `Claude-3.7`, `Claude-4-Sonnet`)、Google (`Gemini-2.5-Pro`, `Gemini-2.0-Flash`)、xAI (`Grok-3`)。
  - **开源 LLM**：`Kimi-K2`、`DeepSeek-V3`、`Qwen3-Coder-480B`、`GPT-oss-120B`。
  - **本文模型及消融变体**：`CitationGenerator-4B`（微调自 `Qwen3-4B`）与 `CitationGenerator-30B`（微调自 `Qwen3-Coder-30B`），各自对比 `w/o All`、`w/o SFT (R=5/10)`、`w/o RAG` 与 `Full (R=5/10)`。
- **关键实验设置**：
  - 检索器训练（Swift 框架）：基座 `Qwen3-Embedding-8B`，`lr = 5e-5`，`batch_size = 16`，`max_seq_len = 4,608`。
  - 生成器训练（Megatron-LM 框架）：`lr = 7e-6`，`batch_size = 64`，`max_seq_len = 131,072`。
  - 硬件环境：32 张 NVIDIA A100 GPU 集群；推理服务采用 vLLM。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（生成任务，Table 2）**：
  - **RAG 普遍且显著增益**：所有模型接入 RAG 后性能全面上升，且检索深度从 `R=5` 增至 `R=10` 带来进一步提升（如 `Grok-3` 与 `Claude-3.5` 在 Task 1 Recall@20 相对提升超 80%；`Gemini-2.0-Flash` 在 Task 2 PACA 指标提升超 200%）。
  - **最佳基线 vs. 本文完整方案**：在闭源基线中，`Gemini-2.5-Pro RAG (R=10)` 表现最优（Task 1 Recall@20 = 0.076, NDCG@20 = 0.346, Hit@20 = 0.144；Task 2 PACA@20 = 0.170）。本文 `CitationGenerator-30B Full (R=10)` 达到全局最优：Task 1 Recall@20 = `0.076*`、Recall@40 = `0.122*`、NDCG@20 = `0.367*`、Hit@20 = `0.193*`；Task 2 上优势尤为悬殊，PACA@10/20/40 分别达到 `0.273*` / `0.303*` / `0.342*`（相比最优基线 `Gemini-2.5-Pro` 的 0.170 在 PACA@20 上提升 78.2%）。
- **检索器评测与多层级消融（Table 3 & Figure 3）**：
  - `CitationRetriever-8B` 达到 Recall@20 = `0.0970`、Recall@50 = `0.1386`、MRR@20 = `0.3219`、MRR@50 = `0.3232`，相比未微调基座 `Qwen3-Embedding-8B`（MRR@50 = `0.2186`）提升 **47.9%**，大幅领先 `BM25`（0.1435）与 `All-MPNet-Base-V2`（0.1703）。
  - 多层级融合（Fused）在所有嵌入模型上均稳定优于任意单层级（Level 1/2/3），其中 `CitationRetriever-8B` 融合后相比最佳单层级（0.3162）再提升 **3.7%**，验证了标题摘要、引言与全文提供的互补信号。
- **生成器消融分析（Table 2）**：
  - **SFT 是核心驱动力**：`CitationGenerator-30B w/o RAG`（Task 2 PACA@20 = `0.165`）已接近使用检索的顶级闭源模型，且在两个尺寸上 `w/o RAG` 均大幅超越 `w/o SFT`。
  - **SFT 与 RAG 互补协同**：在 SFT 基础上加入检索（`Full R=10` vs `w/o RAG`），Task 1 Recall@20 提升 `76.7%`（0.043 → 0.076），Task 2 PACA@20 提升 `83.6%`（0.165 → 0.303）。
  - **模型容量门槛**：`CitationGenerator-4B` 在所有配置下均显著弱于 30B（Full R=10 时 Task 1 NDCG@20 仅 0.129 vs 0.367），说明复杂学术引用推理需要足够的模型参数规模。
- **多样化、幻觉、检索深度权衡与噪声鲁棒性（Appendix C）**：
  - **幻觉率与多样性（Figure 5）**：RAG 将 `CitationGenerator-30B` 的幻觉率从 `17.4%` 大幅降至 `4.9%`（优于 `Claude-4-Sonnet` 的 10.6%、`Gemini-2.5-Pro` 的 11.5% 与 `GPT-5` 的 13.8%），同时引用多样性熵 CDE 从 `2.968` 升至 `3.196`。
  - **检索深度权衡（Figure 6）**：多数模型在 `R=5~15` 上升，深度过大（至 40）后因噪声增加和注意力限制而衰退，唯有 `Gemini-2.5-Pro` 随深度持续改善；综合延迟、Token 成本与精度，`R=10` 为最优配置。
  - **检索噪声鲁棒性（Table 4）**：向检索上下文注入 20%~100% 无关论文时，`CitationGenerator-30B` 在 40% 噪声下仍保留约 80% 的无噪性能（PACA@20 = 0.210 vs 0.303），在 80% 高噪声下依然优于无 RAG 基线（0.175 vs 0.165），鲁棒性显著高于闭源模型。
  - **困难案例与局限性（Figure 8）**：定性分析发现系统在**复杂嵌套从句**（模型易受主句干扰而忽略嵌套从句中的真实引用意图）和**技术细节过载**（长句包含过多概念导致近因偏置，被句末关键词误导）两类场景下仍易预测失败。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为“垂直领域/学术文献 RAG 评测基准与多粒度检索增强方法”章节的核心参考文献与实验对比框架，尤其适用于阐述“学术文本层级结构建模”与“RAG 幻觉抑制评测”。
- **可借鉴之处**：
  1. **防泄露数据构建规范**：将所有评测样本对应论文从外部检索语料库中彻底移除（Delete from Corpus），并针对局部位置引用设定“高频过滤上限（≤10 次）”，这一数据集清洗范式在构建自身实验基准时非常值得效仿。
  2. **层次化检索 + 对比微调**：不直接依赖通用 Embedding 对长文档做单层切片，而是拆分为 `标题+摘要`、`+引言`、`全文` 三级并行检索再用 RRF 融合，既兼顾版权/摘要可得性，又显著提高检索精度。
  3. **评测指标设计**：位置感知指标 `PACA@k` 与系统可靠性指标 `Halluc.`（幻觉率）+ `CDE`（多样性熵）结合，超越了传统仅看 Recall/NDCG 的单一视角，使实验分析更加立体。
- **批判性思考与可改进点**：
  1. **领域与时间分布局限**：语料仅覆盖计算机科学（CS）近十年文献，对于生物医学、物理或人文社科等引用规范截然不同的学科泛化性尚待验证。
  2. **任务假设仍较静态**：Task 1 仅依赖标题和摘要预测完整参考文献，信息量天然受限（因此 Recall@20 最高仅 0.076）；而真实写作往往伴随动态大纲、多轮迭代以及隐性时间顺序约束（不能引用未来发表的论文，文中未明确强调按发表年份严格截断候选池）。
  3. **多级检索时的查询对齐问题**：查询侧统一使用 `Title + Abstract` 去检索 Level 2/Level 3 长文本语料，在 Task 2 细粒度位置预测时若能将局部上下文 $\mathcal{X}_i$ 直接融入检索 Query 编码，有望缓解长句技术细节过载与嵌套从句导致的匹配偏差。
