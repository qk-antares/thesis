# HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models

> **中文译名**：HippoRAG：受神经生物学启发的大语言模型长期记忆框架
> **作者与机构**：Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Yu Su（The Ohio State University）；Michihiro Yasunaga（Stanford University）
> **发表会议 / 年份**：38th Conference on Neural Information Processing Systems (NeurIPS 2024)
> **研究标签**：`GraphRAG` `Long-Term Memory` `Multi-Hop QA` `Knowledge Graph` `Personalized PageRank`
> **PDF 原文备份**：[2024_NeurIPS_HippoRAG.pdf](../rag-pdf/2024_NeurIPS_HippoRAG.pdf)
> **代码 / 项目主页**：https://github.com/OSU-NLP-Group/HippoRAG
> **一句话总结（TL;DR）**：受人类长时记忆“海马体索引理论”启发，HippoRAG 联合大语言模型（OpenIE）、稠密检索编码器（同义边连接）与知识图谱上的 Personalized PageRank（PPR），实现了无需多轮 LLM 迭代即可在单步内完成跨段落多跳关联检索（Single-Step Multi-Hop Retrieval），在多跳问答检索指标上最高超越 SOTA 约 20%，且在线检索比 IRCoT 便宜 10–30 倍、快 6–13 倍。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 在持续变化的环境中不断整合新知识而不遗忘旧知识，是人类长时记忆的核心能力。当前基于大语言模型（LLM）的系统主要通过参数微调、模型编辑（Model Editing）以及检索增强生成（RAG）来补充或更新知识；其中 RAG 因使用简便且避免破坏模型通用能力，已成为 LLM 外部长时记忆的主流方案。
- 尽管如此，传统向量 RAG 仍难以胜任需要跨越多个文档/段落边界整合知识的任务（如科研文献综述、法律卷宗梳理、医疗诊断以及复杂多跳问答）。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（孤立编码无法跨段落整合）**：现有标准 RAG 将每个文本段落（Passage）独立编码为稠密向量，缺乏跨段落之间的显式关联结构，导致无法在单次检索中串联分散在不同文档里的信息。
- **痛点 2（多步迭代检索代价高且在“路径发现”问题上失效）**：为弥补单步检索的不足，IRCoT 等方法采用“多轮检索 + LLM 思维链推理”交替迭代，但在线推理需要多次串行调用 LLM，延迟高、API 费用昂贵；更重要的是，面对**路径发现型多跳问题（Path-Finding Multi-Hop Questions）**（例如“哪位斯坦福教授研究阿尔茨海默病的神经科学？”——两个线索分别出现在成千上万个候选路径中且从未在同一段落共现），多步迭代检索也往往无从下手。
- **痛点 3（全量摘要式索引难以持续增量更新）**：同期部分离线整合方案（如 RAPTOR、MemWalker、Microsoft GraphRAG）依赖自底向上聚类和全局摘要，每当新增数据时都需要重跑摘要流程，无法像人类海马体那样通过增量加边低成本地持续吸收新经验。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：如何为 LLM 构建一个**免训练、可增量更新、支持单步跨段落联想检索**的外部长时记忆系统，使其在不牺牲在线效率的前提下解决复杂多跳（含路径跟踪与路径发现）知识整合问题？
- **主要贡献**：
  1. **提出神经生物学启发的 HippoRAG 框架**：将海马体记忆索引理论（Hippocampal Memory Indexing Theory，Teyler & Discenna, 1986）中的**模式分离（Pattern Separation）**与**模式补全（Pattern Completion）**映射为具体组件——指令微调 LLM 模拟新皮层（Neocortex）、现成稠密检索编码器模拟海马旁区（PHR）、无模式开放知识图谱（Open KG）+ 个性化网页排序（PPR）模拟海马体（Hippocampus）。
  2. **引入节点特异性（Node Specificity）与同义词边机制**：提出基于局部计数 $s_i = |P_i|^{-1}$ 的节点特异性信号（作为全局 IDF 的神经生物学合理替代），并利用稠密检索器在相似度超过阈值 $\tau$ 的名词短语节点间补充同义边，缓解开放信息抽取的实体表达差异。
  3. **显著的精度与在线效率优势**：单步检索在 2WikiMultiHopQA 与 MuSiQue 上大幅超越传统及 LLM 增强检索基线；相比迭代式方法 IRCoT 在线上成本降低 10–30 倍、速度提升 6–13 倍的同时取得相当或更优的 QA 表现，且与 IRCoT 结合可带来进一步的互补增益；同时展示了解决路径发现型多跳问答的能力。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **离线索引阶段输入**：
  - 文本语料库（Passage 集合）$P = \{p_1, p_2, \dots, p_{|P|}\}$，每个元素为一段非结构化自然语言文本。
  - 一个指令微调大语言模型 $L$（默认 `GPT-3.5-turbo-1106`，消融中也使用 `Llama-3.1-8B/70B-Instruct`）和一个预训练稠密检索编码器 $M$（如 `Contriever` 或 `ColBERTv2`）。
- **在线检索阶段输入**：
  - 自然语言查询问题 $q$（如 *"Which Stanford professor works on the neuroscience of Alzheimer's?"*）。
  - 离线阶段构建好的开放知识图谱 $G = (N, E \cup E')$ 以及节点-段落共现矩阵 $\mathbf{P} \in \mathbb{R}^{|N| \times |P|}$。
- **输入构造与预处理**：
  - **两步 1-shot 提示抽取（OpenIE）**：对每个段落 $p \in P$，先用 1-shot Prompt 让 $L$ 抽取命名实体列表（Passage NER），再将该实体列表注入 OpenIE 的 1-shot Prompt（要求每条三元组尽量包含实体且消解代词），抽取由名词短语节点 $N$ 和关系边 $E$ 组成的 RDF 三元组。
  - **同义边构建**：使用编码器 $M$ 计算 $N$ 中任意两个节点表征的余弦相似度，当高于阈值 $\tau$（默认 $\tau = 0.8$）时，添加同义关系边 $E'$。
  - **节点-段落映射矩阵**：统计每个名词短语节点在各个原始段落中出现的次数，构造 $|N| \times |P|$ 稀疏计数矩阵 $\mathbf{P}$。

### 2.2 整体处理流程（Overall Pipeline）
整体流程分为**离线索引（Offline Indexing）**和**在线检索（Online Retrieval）**两个阶段：离线阶段通过 LLM OpenIE 与稠密编码器构建“人工海马体索引（Open KG + 同义边 + $\mathbf{P}$ 矩阵）”；在线阶段从查询中抽取实体并映射到图节点，经节点特异性加权后运行 Personalized PageRank（PPR）将激活概率扩散至关联子图，最终通过 $\mathbf{P}$ 矩阵聚合得到段落排序得分。

```mermaid
flowchart LR
    subgraph Offline["离线索引阶段 (Memory Encoding / Pattern Separation)"]
        P["语料段落集合 P"] -->|"1-shot NER + OpenIE (LLM L)"| KG["开放知识图谱 (N, E) 与矩阵 P"]
        KG -->|"检索编码器 M 计算余弦相似度 > τ"| Syn["补充同义词边 E' 得到 G=(N, E∪E')"]
    end

    subgraph Online["在线检索阶段 (Memory Retrieval / Pattern Completion)"]
        Q["用户查询 q"] -->|"1-shot Query NER (LLM L)"| Cq["查询命名实体 Cq"]
        Cq -->|"编码器 M 匹配最相似节点"| Rq["种子查询节点 Rq"]
        Rq -->|"乘以节点特异性 si = |Pi|^(-1)"| Init["初始个性化分布 n"]
        Init -->|"在 G 上运行 PPR (阻尼系数 0.5)"| NPrime["更新后节点概率分布 n'"]
        NPrime -->|"乘以矩阵 P 聚合至段落"| Rank["段落排序得分 p = P^T n' → Top-k 段落"]
    end

    Syn -.->|"提供图索引"| Init
```

1. **阶段一：离线索引（人工新皮层 $\rightarrow$ 海马旁区 $\rightarrow$ 海马体索引）**
   - **OpenIE 构图**：使用 LLM $L$ 逐段落抽取离散名词短语节点 $N$ 与关系边 $E$（相较于稠密向量，离散短语能实现更细粒度的模式分离），并记录出现频次矩阵 $\mathbf{P} \in \mathbb{R}^{|N| \times |P|}$。
   - **同义连接**：利用稠密检索编码器 $M$ 识别语义相近但字面不同的节点（$\text{cosine\_similarity} > \tau$），插入同义边 $E'$，解决 OpenIE 未做模式对齐导致的实体碎片化问题。
2. **阶段二：在线查询映射与节点特异性加权**
   - **Query NER 与节点对齐**：用 $L$ 从查询 $q$ 中抽取命名实体集合 $C_q = \{c_1, \dots, c_n\}$，再用编码器 $M$ 为每个 $c_i$ 在 $N$ 中匹配余弦相似度最高的图节点 $r_i = e_k$，其中 $k = \arg\max_j \text{cosine\_similarity}(M(c_i), M(e_j))$，构成查询节点集 $R_q = \{r_1, \dots, r_n\}$。
   - **节点特异性（Node Specificity）调制**：定义节点 $i$ 的特异性为 $s_i = |P_i|^{-1}$（$P_i$ 为包含节点 $i$ 的段落集合，仅依赖节点局部统计，无需全局汇总）。构建初始个性化概率向量 $\vec{n} \in \mathbb{R}^{|N|}$（$R_q$ 节点初值相等、其余为 $0$）后，逐元素乘以对应 $s_i$，抑制高频泛化概念（如“Alzheimer's”）对低频高区分度实体（如“Stanford”）的淹没。
3. **阶段三：Personalized PageRank（PPR）图扩散与段落打分**
   - **模式补全（PPR）**：以加权后的 $\vec{n}$ 作为重启分布，在图 $(N, E \cup E')$ 上运行 PPR（默认阻尼系数/重启概率为 $0.5$），将概率质量沿知识图谱的多跳路径及同义边扩散到查询节点的联合邻域中，得到更新后的节点概率分布 $\vec{n}'$。
   - **段落映射与输出**：将 $\vec{n}'$ 与节点-段落矩阵 $\mathbf{P}$ 相乘得到各段落得分 $\vec{p}$，按分数降序召回 Top-$k$ 段落；随后送入 QA Reader（默认 Top-5 段落 + 1-shot CoT Prompt）生成最终答案，或作为基础检索器嵌入 IRCoT 多步迭代框架。
   - **不确定性集成（Uncertainty Ensemble，附录 F.2 补充机制）**：当任意查询实体与图节点的最高相似度低于阈值 $\theta$（说明海马体索引未被充分激活）时，将归一化后的 HippoRAG 得分与原生稠密检索器 $M$ 的得分求平均，以兼顾实体线索与上下文语义。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - 检索模块输出：语料库 $P$ 中所有候选段落的概率排序得分向量 $\vec{p} \in \mathbb{R}^{|P|}$ 及 Top-$k$ 相关支持段落。
  - 下游 QA 任务输出：基于 Top-5 检索段落生成的自然语言答案序列（用于评测 EM / F1）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **免训练（Training-Free）**：HippoRAG 本身不包含任何梯度更新或自定义训练损失函数；LLM $L$ 与稠密检索编码器 $M$ 均直接使用现成预训练模型，仅在 MuSiQue 训练集随机抽取的 100 条样本上网格调优了两个超参数（同义阈值 $\tau = 0.8$ 与 PPR 阻尼系数 $= 0.5$）。
- **推理阶段输出方式（Inference）**：
  - 单步推理：一次 Query NER + 向量节点匹配 + 单次 `python-igraph` PPR 迭代计算即可直接输出 Top-$k$ 段落排名，再由 1-shot CoT LLM Reader 贪心解码（`temperature = 0`）得到答案。
  - 多步推理（IRCoT + HippoRAG）：将 IRCoT 默认的 BM25 检索器替换为 HippoRAG，每步检索 Top-10 段落并采用束搜索（Beam Search）保留候选段落的历史最高得分。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `MuSiQue (answerable)` | 百科多跳问答（单跳问题组合构造） | 1,000 个问题；检索库 11,656 个段落；GPT-3.5 抽图含 91,729 节点、21,714 边、107,448 三元组（及 145,990 Contriever / 191,636 ColBERTv2 同义边） | 输入为多跳自然语言问题，候选检索库由所有选中问题的支持段落与干扰段落（Distractors）混合构成；标注为标准答案字符串与全部支持段落集合 | 从验证集抽取 1,000 题评测（遵循 IRCoT 设定）；另从训练集取 100 题调参 $\tau$ 和 PPR 阻尼系数 |
| `2WikiMultiHopQA (2Wiki)` | 维基百科（以实体为中心的多跳问答） | 1,000 个问题；检索库 6,119 个段落；GPT-3.5 抽图含 42,694 节点、7,867 边、50,671 三元组（及 146,020 Contriever / 82,526 ColBERTv2 同义边） | 输入为围绕实体关系的多跳问题，检索库汇集 1,000 题的所有候选与干扰段落；标注为标准答案与多跳支持段落 | 从验证集抽取 1,000 题用于检索与 QA 评测 |
| `HotpotQA` | 维基百科多跳问答（作者指出其干扰项较弱、存在伪信号） | 1,000 个问题；检索库 9,221 个段落；GPT-3.5 抽图含 82,157 节点、17,523 边、98,709 三元组（及 159,112 Contriever / 171,856 ColBERTv2 同义边） | 输入为需要跨段落推理的问题，检索库为全部候选段落集合；标注为标准答案与支持段落 | 从验证集抽取 1,000 题用于检索与 QA 评测 |
| `Path-Finding Multi-Hop QA (自建案例集)` | 维基百科（书籍/电影/教授/药物等跨段落关联） | 3 个核心案例问题 + 正文图 1 示例，各自配对应维基百科实体与干扰段落池 | 查询中的两个约束属性从未在同一段落共现，且各自对应大量干扰实体；检验从海量候选路径中定位唯一交集实体的能力 | 定性案例分析（见正文表 7 与附录 E.1/E.2） |
| `OpenIE 内在评测子集` | 源自 MuSiQue 训练集 | 20 篇标注段落，共提取 239 条人工黄金三元组（另对比 10 篇最短 vs. 10 篇最长段落） | 输入为原始段落文本，输出为三元组集合 | 仅用于附录 D 与 F.4 的 OpenIE 质量及文档长度鲁棒性分析 |

> 补充说明：所有数据集检索设置均遵循 IRCoT [78]，将所选 1,000 个问题对应的全部支持段落与干扰段落汇总为一个统一语料库，而非仅在单题附带的 10–20 个段落中挑选，从而构成更贴近真实场景的大规模检索评测。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `R@2`, `R@5` | ↑ | Recall@2 和 Recall@5：Top-2 / Top-5 检索结果命中真实支持段落的比例 | 检索召回率（单步与多步） |
| `AR@2`, `AR@5` | ↑ | All-Recall@2 和 All-Recall@5：Top-2 / Top-5 结果**同时完整召回**问题所需**全部**支持段落的查询占比 | 完整多跳知识整合能力 |
| `EM` | ↑ | Exact Match：生成答案经标准化后与标准答案完全一致的比例 | 端到端 QA 精确度 |
| `F1` | ↑ | 生成答案与标准答案在词元（Token）层面的精确率与召回率调和平均 | 端到端 QA 综合准确性 |
| `CaRB (AUC, P, R, F1)` | ↑ | 开放信息抽取评测框架 CaRB 下的曲线下面积、精确率、召回率与 F1 | OpenIE 构图质量 |
| `API Cost ($)` & `Time (min)` | ↓ | 在线检索按每 1,000 次查询统计 API 花费与耗时；离线建索引按每 10,000 个段落统计 | 经济性与系统效率 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - 传统稀疏与稠密单步检索：`BM25`、`Contriever`、`GTR`、`ColBERTv2`。
  - LLM 增强型单步检索：`Propositionizer`（将段落改写为原子命题）、`RAPTOR`（基于 Contriever / ColBERTv2 构建递归抽象摘要树）。
  - 多步迭代检索：`IRCoT`（分别搭配 `BM25`、`Contriever`、`ColBERTv2` 作为底层检索器）。
- **关键实验设置**：
  - 默认 LLM $L$：`GPT-3.5-turbo-1106`（`temperature=0`）；消融实验对比开源模型 `Llama-3.1-8B-Instruct`、`Llama-3.1-70B-Instruct` 以及端到端抽取模型 `REBEL-large`。
  - 默认检索编码器 $M$：`Contriever` 与 `ColBERTv2`；PPR 统一采用 `python-igraph` 实现，同义阈值 $\tau=0.8$，阻尼系数 $=0.5$。
  - 多步检索最大迭代步数：HotpotQA 与 2Wiki 设为 2 步，MuSiQue 设为 4 步；QA Reader 统一使用 Top-5 检索段落 + 1-shot CoT Prompt。
  - 硬件环境：Contriever / ColBERTv2 运行在 4 张 NVIDIA RTX A6000 (48GB)；Llama-3.1 本地 vLLM 索引运行在 4 张 NVIDIA H100 (80GB)；PPR 运行在 2 颗 AMD EPYC 7513 32-Core CPU 上。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（单步检索与端到端 QA）**：
  - **单步检索（Table 2）**：`HippoRAG (ColBERTv2)` 三数据集平均 `R@2 = 57.4`、`R@5 = 72.9`，显著优于最强单步基线 `ColBERTv2`（`53.9 / 65.6`）和 `RAPTOR (ColBERTv2)`（`52.4 / 62.3`）。在以实体关系为核心的多跳数据集 `2Wiki` 上优势尤为惊人：`R@2` 从 `59.2` 跃升至 `70.7`（+11.5%），`R@5` 从 `68.2` 跃升至 `89.1`（+20.9%）；在 `MuSiQue` 上 `R@5` 也从 `49.2` 提升至 `51.9`（Contriever 版达 `52.1`）。在干扰项较弱的 `HotpotQA` 上基础版略低于 `ColBERTv2`（`R@5`: `77.7` vs `79.3`），但在加入 **Uncertainty Ensemble** 后反超至 `80.0`（Table 13）。
  - **完整多跳召回（Table 6）**：衡量全部支持段落同时命中的 `AR@5` 均值从 `ColBERTv2` 的 `37.4` 大幅提升至 `52.0`，其中 `2Wiki` 从 `37.1` 翻倍至 `75.7`（+38.6 个百分点），`MuSiQue` 从 `16.1` 提升至 `22.4`。
  - **多步结合（Table 3）**：`IRCoT + HippoRAG (ColBERTv2)` 平均 `R@2 / R@5` 达到 `62.7 / 78.2`，远超 `IRCoT + ColBERTv2`（`57.9 / 70.0`），在 `2Wiki` 上 `R@5` 高达 `93.9`（+19.5 个百分点）。
  - **端到端 QA（Table 4）**：仅使用单步 `HippoRAG (ColBERTv2)` 就取得了平均 `EM = 35.9 / F1 = 48.1`，不仅显著超过单步 `ColBERTv2`（`30.8 / 42.5`），甚至直接击败了需要多轮调用 LLM 的 `IRCoT (ColBERTv2)`（`33.3 / 44.7`），在 `2Wiki` 上 F1 提升达 +14.4 个百分点（`59.5` vs `45.1`）；结合 IRCoT 后进一步达到平均 `EM = 38.4 / F1 = 51.7`。
- **消融实验（Table 5）**：
  - **PPR 是最核心组件**：去掉 PPR 仅用查询节点（$R_q$ Nodes Only）或直接扩展 1-hop 邻居（$R_q$ Nodes & Neighbors），平均 `R@5` 从 `72.9` 暴跌至 `56.2` 与 `59.2`（直接加邻域甚至不如只用查询节点，说明无权重筛选的邻域扩散会引入严重噪声）。
  - **节点特异性（Node Specificity）**：去掉后平均 `R@5` 从 `72.9` 降至 `70.9`，在 `MuSiQue` 和 `HotpotQA` 上降幅明显（均降低 1.7–4.0 个百分点）。
  - **同义词边（Synonymy Edges）**：去掉后平均 `R@5` 降至 `70.5`，对重度依赖命名实体的 `2Wiki` 影响最大（`89.1` $\rightarrow$ `85.6`）。
  - **OpenIE 模型替换**：专用抽取模型 `REBEL` 抽取的三元组数量不到 GPT-3.5 一半且缺乏通用概念关联，导致平均 `R@5` 跌至 `58.4`；而开源大模型 `Llama-3.1-70B-Instruct` 取得 `72.5`，几乎追平 GPT-3.5（`72.9`），8B 版本亦可达 `67.8`。
- **效率、成本与局限性分析（Appendix F & G）**：
  - **在线效率压倒性优势（Table 17）**：处理 1,000 次在线查询，`HippoRAG` 仅需 **\$0.1 和 3 分钟**，而 `IRCoT` 需要 **\$1–3 和 20–40 分钟**（实现 10–30 倍降本与 6–13 倍提速）。
  - **离线索引成本（Table 18）**：每 10,000 个段落用 `GPT-3.5-1106` 建图需 \$15 / 60 分钟（`0125` 版降至 \$8），可部署本地 `Llama-3.1-8B/70B` 实现零 API 费用（分别耗时 120 / 250 分钟）。
  - **错误归因与作者承认的局限（Table 11, §7, Appendix F）**：在 MuSiQue 的 100 个错误案例中，**NER 局限占比 48%**（过度偏向命名实体而丢弃了“browser”、“accessibility”等关键上下文线索）、**OpenIE 遗漏或错误占 28%**（如忽略长实体、时间区间及长文档中抽取质量退化：Table 16 中 10 篇最短段落 F1 为 `71.8`，最长段落降至 `53.9`）、**PPR 搜索误差占 24%**（忽略边上的关系语义，在相似主题文档多时易混淆）。此外，更大规模百万级语料下的图扩展性尚未得到实证检验。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - 第二章“相关工作 / GraphRAG 经典范式”中的重要分支代表（与 Microsoft GraphRAG 的“社区聚类+摘要”形成鲜明对比，代表“**基于图随机游走/PPR 的联想检索流派**”）；
  - 第三/四章实验部分中面向多跳推理任务的核心基线（Baseline）。
- **可借鉴之处**：
  1. **轻量级持续更新设计**：不依赖全局重新聚类或重写社区摘要，新增文档只需追加 OpenIE 三元组和同义边即可融入记忆网络，工程上非常适合动态知识库。
  2. **PPR 替代多轮 LLM 推理**：利用图的平稳分布计算将“多跳推理”转化为毫秒级图矩阵计算，兼具单步低延迟与多跳关联能力，且可作为模块无缝接入 Agent / IRCoT 框架。
  3. **All-Recall (`AR@k`) 评测视角**：在多跳场景下，仅仅看部分命中的 `R@k` 往往掩盖问题，只有集齐全部证据的 `AR@k` 才能真实反映跨文档整合能力，后续实验设计建议保留该指标。
- **批判性思考与可改进点（也正是后续 HippoRAG 2 等工作切入点）**：
  1. **实体偏置与上下文丢失（48% 错误来源）**：仅从 Query 抽取名词短语做图种子，丢弃了动词、修饰语与整句语义。后续可在图索引中显式纳入**段落节点（Passage Nodes）**，让图游走同时融合“实体节点”和“段落语义相似度”（事实上这也正是作者团队在 ICML 2025 的 **HippoRAG 2** 中的核心改进思路）。
  2. **忽略关系边语义**：当前 PPR 将边视为无标签/无方向差异的连接（仅靠图拓扑传播），如果能根据 Query 意图对不同关系边动态赋权，有望进一步压低 24% 的 PPR 混淆错误。
  3. **长文档 OpenIE 退化与时间信息丢失**：原文 Table 15–16 暴露了 LLM 对长段落抽取不完整、常忽略时间范围的问题，在专业长文档场景需要配合精细切分或 Schema/时序约束。
