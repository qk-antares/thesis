# From RAG to Memory: Non-Parametric Continual Learning for Large Language Models

> **中文译名**：从 RAG 到记忆：面向大语言模型的非参数持续学习（HippoRAG 2）
> **作者与机构**：Bernal Jiménez Gutiérrez¹, Yiheng Shu¹, Weijian Qi¹, Sizhe Zhou², Yu Su¹（¹The Ohio State University；²University of Illinois Urbana-Champaign）
> **发表会议 / 年份**：Proceedings of the 42nd International Conference on Machine Learning (ICML 2025), PMLR 267
> **研究标签**：`GraphRAG` `Continual Learning` `Long-Term Memory` `Multi-Hop QA` `Personalized PageRank`
> **PDF 原文备份**：[2025_ICML_HippoRAG2.pdf](../rag-pdf/2025_ICML_HippoRAG2.pdf)
> **代码 / 项目主页**：https://github.com/OSU-NLP-Group/HippoRAG
> **一句话总结（TL;DR）**：针对结构增强型 RAG（包括 HippoRAG 初代、GraphRAG、RAPTOR 等）在基础事实问答与长文本理解上大幅退化的问题，HippoRAG 2 通过在知识图谱中直接融合**段落节点（Dense-Sparse Integration）**、采用**Query-to-Triple** 深度上下文化匹配以及引入 **LLM 识别记忆（Triple Filtering）**，首次在事实记忆、语义理解与多跳联想三大记忆维度上全面超越最强稠密检索模型（NV-Embed-v2），在联想记忆任务上取得 7% 相对提升且无基础任务退化。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 持续学习（在不断吸收新知识的同时避免灾难性遗忘）是人类智能的核心能力。由于持续微调（Continual Fine-Tuning）算力开销大且存在灾难性遗忘、模型编辑（Model Editing）又高度局部化难以波及关联事实，检索增强生成（RAG）已成为当前 LLM 实现**非参数持续学习（Non-Parametric Continual Learning）**的主流途径。
- 然而，标准向量 RAG 依赖独立的文本块向量相似度匹配，难以模拟人类长时记忆系统的两大关键特性：**情景/语义整合理解（Sense-making）**（理解长篇复杂叙事或全局语境）与**联想能力（Associativity）**（跨片段的多跳知识关联）。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（“偏科”与基础能力退化）**：作者在涵盖三大记忆维度的综合评测中发现（Figure 1）：现有结构增强型 RAG 方法均存在严重的任务外退化，甚至在全维度均值上输给最强的 7B 大型稠密编码器（`NV-Embed-v2`）。例如：
  - `RAPTOR`、`GraphRAG`、`LightRAG` 将 LLM 生成的摘要或描述直接扩充进检索语料，引入了大量生成噪声，导致在简单事实 QA 与多跳 QA 上性能大幅下降；
  - 初代 `HippoRAG` 虽在实体中心的多跳 QA 上表现优异，但在长篇叙事理解（`NarrativeQA`）与普通事实问答（`NQ`）上显著劣于 `NV-Embed-v2`。
- **痛点 2（HippoRAG 初代的“概念-上下文权衡”缺陷）**：HippoRAG 1 仅在知识图谱中存放名词短语节点（概念），且查询解析仅做 `NER-to-Node` 匹配，段落仅通过后期简单分数集成参与排序。这种强实体偏置在索引和推理两端都丢失了丰富上下文信息，且难以对齐复杂查询的整体语义。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：如何改进基于开放 KG 与 PPR 的图检索架构，使非参数持续学习系统在保持强大**多跳联想能力**的同时，消除上下文丢失与噪声退化，在**事实记忆（Simple QA）**、**语义理解（Discourse Understanding）**和**多跳联想（Multi-Hop QA）**三大维度上全面超越强稠密检索 RAG？
- **主要贡献**：
  1. **稠密-稀疏融合构图（Dense-Sparse Integration）**：受大脑皮层稀疏编码与稠密编码互补机制启发，在保留 OpenIE 短语节点（稀疏概念编码）的同时，将原始文本段落直接作为**段落节点（Passage Nodes）**纳入异构开放知识图谱，并通过 `"contains"` 上下文边与短语相连，在不引入摘要噪声的前提下无缝融合概念与语境。
  2. **更深度的查询上下文化（Query-to-Triple）**：摒弃初代 `NER-to-Node` 的孤立实体抽取，直接用嵌入模型将完整查询 $q$ 匹配至图中的事实三元组（Triples），保留动作、属性与关系语境。
  3. **引入识别记忆（Recognition Memory / Triple Filtering）**：借鉴心理学“回忆（Recall）vs. 识别（Recognition）”双过程理论，在线检索阶段利用 LLM 对候选 Top-$k$ 三元组进行相关性过滤，精准筛选高质量种子节点以提升 PPR 扩散质量；若无相关三元组则平滑回退到纯稠密向量检索。
  4. **全面超越 SOTA 且支持持续语料扩展**：在 `NV-Embed-v2` 基础上实现多跳联想任务平均约 7% 提升（`MuSiQue` R@5 +5.0%，`2Wiki` R@5 +13.9%），同时在 `NQ`、`PopQA`、`NarrativeQA` 等任务上全面领先或持平，并在语料增量扩展实验中保持稳定优势。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **离线索引阶段输入**：
  - 非结构化文本段落语料库 $P = \{p_1, p_2, \dots, p_{|P|}\}$。
  - 信息抽取 LLM（默认使用开源 `Llama-3.3-70B-Instruct`，对比实验中亦使用 `GPT-4o-mini`）以及稠密嵌入模型 $M$（默认 `nvidia/NV-Embed-v2` 7B，消融中亦验证 `GTE-Qwen2-7B-Instruct` 和 `GritLM-7B`）。
- **在线检索阶段输入**：
  - 自然语言查询 $q$；
  - 离线建好的**异构开放知识图谱**（包含短语节点 Phrase Nodes、段落节点 Passage Nodes，以及关系边 Relation Edges、同义词边 Synonym Edges、上下文边 Context Edges），以及所有**三元组**与**段落**的归一化稠密向量索引。
- **输入构造与预处理**：
  - 对每个段落抽取出 OpenIE 三元组，把主语/宾语记为短语节点，谓词记为关系边；
  - 计算短语节点向量间的余弦相似度，高于阈值 $\tau = 0.8$ 时添加同义词边；
  - **新增构图步骤**：把每个原始段落本身也建为图中的一个**段落节点**，并用标签为 `"contains"` 的**上下文边（Context Edge）**将段落节点连接到由该段落抽取出的全部短语节点；同时用嵌入模型编码所有三元组和段落文本。

### 2.2 整体处理流程（Overall Pipeline）
HippoRAG 2 沿用“离线索引 + 在线检索”两阶段框架，但将图结构升级为“短语+段落”异构图，并将在线种子选择升级为“Query-to-Triple + LLM 识别过滤 + 双类型节点平衡 PPR”。

```mermaid
flowchart LR
    subgraph Offline["离线索引阶段 (Dense-Sparse Integration)"]
        P["原始段落集合 P"] -->|"OpenIE by LLM"| T["短语节点 + 关系边"]
        T -->|"Embedding 相似度 > 0.8"| Syn["添加同义词边"]
        P -->|"构建段落节点 + contains 边"| HetKG["异构开放 KG（短语节点 + 段落节点）"]
        Syn --> HetKG
    end

    subgraph Online["在线检索与问答阶段 (Deeper Contextualization & Recognition Memory)"]
        Q["用户查询 q"] -->|"Query-to-Triple (Embedding)"| CandT["候选 Top-k 三元组 T (k=5)"]
        CandT -->|"Recognition Memory (LLM 过滤)"| FiltT["过滤后三元组 T'"]
        FiltT -->|"提取至多 5 个短语种子节点"| SeedPh["短语种子权重 (三元组平均分)"]
        Q -->|"Query-to-Passage 相似度 × 0.05"| SeedPa["全部段落种子权重"]
        SeedPh -->|"合并作为 PPR 重启分布"| PPR["在异构 KG 上运行 PPR (damping=0.5)"]
        SeedPa --> PPR
        PPR -->|"直接按段落节点得分排序"| TopP["Top-5 段落 → QA LLM 生成答案"]
    end

    HetKG -.->|"提供图拓扑"| PPR
```

1. **阶段一：离线异构图索引（§3.2）**
   - 先同 HippoRAG 1 一样用 LLM 做无模式 OpenIE 抽取三元组并基于嵌入相似度添加同义词边；
   - 随后引入段落节点与 `"contains"` 上下文边，使稀疏概念（短语）与稠密语境（段落）在同一张图里互通，但**不向语料库额外添加任何 LLM 生成摘要**，从而避免噪声污染。
2. **阶段二：Query-to-Triple 与识别记忆过滤（§3.3–§3.4）**
   - **Query-to-Triple**：用嵌入模型直接计算完整查询 $q$ 与图谱中所有三元组的相似度，召回候选 Top-5 三元组 $T$；
   - **Triple Filtering（识别记忆）**：通过经过 `DSPy MIPROv2` 优化的 Prompt（含 7 个少样本示例，见附录图 4）让 LLM 从 $T$ 中筛选出真正与推理相关的三元组 $T' \subseteq T$（至多 4 条；若均无关则返回空列表）。
3. **阶段三：双节点种子初始化、PPR 传播与段落排序（§3.5 & §6.2 & 附录 G.1）**
   - **回退机制**：若 $T'$ 为空（没有可用短语种子），直接跳过图搜索，按纯稠密向量相似度返回 Top 段落。
   - **双类型种子赋权**：
     - **短语种子节点**：从 $T'$ 中提取至多 5 个短语节点，其重启权重等于它所属过滤三元组的平均检索得分；
     - **段落种子节点**：**所有段落节点**均作为种子节点（更广泛的初始激活有助于多跳链条发现），其重启权重为归一化嵌入相似度乘以平衡因子 **`0.05`**（§6.2 经验证集选出）。
   - **PPR 与读取**：使用 `python-igraph` 运行 PPR（阻尼系数 `0.5`），直接依据**段落节点**的最终 PageRank 得分排序召回 Top-5 段落，送入 QA Reader（`Llama-3.3-70B-Instruct` 或 `GPT-4o-mini`）生成最终答案。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - 检索模块输出：图谱中所有段落节点的 PageRank 概率排序分数及 Top-5 相关段落；
  - 过滤模块输出：JSON 格式的相关三元组列表 `{"fact": [...]}`；
  - 下游 QA 输出：基于 Top-5 段落生成的自然语言答案序列。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 检索网络结构与参数**无需梯度训练（Non-Parametric）**，直接使用现成 LLM、现成 7B 嵌入模型和无参 PPR（沿用初代超参数：同义阈值 $0.8$、PPR 阻尼系数 $0.5$，新增段落节点重置权重因子 $0.05$ 在 MuSiQue 与 NQ 验证集调优）。
  - **重要细节（§4.4）**：在线识别记忆模块（Triple Filter）的提示词并非纯手工编写，而是使用 **`DSPy` 的 `MIPROv2` 优化器**配合 `Llama-3.3-70B-Instruct` 对指令与少样本示例进行了离散提示词优化（Prompt Optimization）。
- **推理阶段输出方式（Inference）**：
  - 单次推理流水线：查询向量化匹配三元组/段落 $\rightarrow$ 单次 LLM Triple Filtering $\rightarrow$ 单次 PPR 图扩散 $\rightarrow$ 段落排序取 Top-5 $\rightarrow$ QA LLM 贪心解码（`temperature = 0.0`）输出最终答案。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 评估维度 | 规模（Query 数 / 段落数 / 图统计*） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `NaturalQuestions (NQ)` | 真实用户百科问答 / 事实记忆（Simple QA） | 1,000 queries；9,633 passages；图含 78,008 节点（68,375 短语 + 9,633 段落）、1,151,565 边 | 广泛主题的真实用户单跳事实问题，候选语料含支持段落与干扰段落（源自 Wang et al., 2024 整理版）；标注为标准答案与支持段落 | 随机抽取 1,000 条用于评测；另在验证集取 1,000 条调参段落重置权重因子 |
| `PopQA` | 维基百科低频实体问答 / 事实记忆（Simple QA） | 1,000 queries；8,676 passages；图含 85,215 节点（76,539 短语 + 8,676 段落）、1,088,502 边 | 高度以实体为中心、包含大量长尾低频实体的单跳问题，语料源自 2021 年 12 月 Wikipedia dump；标注为答案与支持段落 | 随机抽取 1,000 条评测 |
| `MuSiQue` | 合成多跳百科问答 / 联想记忆（Associativity） | 1,000 queries；11,656 passages；图含 96,944 节点（85,288 短语 + 11,656 段落）、1,399,367 边 | 需串联多个单跳子问题得出答案的多跳问答；检索池汇集全部支持段落与干扰段落；另在持续学习实验中切分为 4 等份（每份约 250 题） | 抽取 1,000 条评测；100 条训练集样本调优全局超参数；1,000 条验证集调权重因子 |
| `2WikiMultiHopQA (2Wiki)` | 维基百科实体关系多跳问答 / 联想记忆 | 1,000 queries；6,119 passages；图含 50,123 节点（44,004 短语 + 6,119 段落）、726,311 边 | 围绕实体关系链构造的多跳问答及混合干扰段落库 | 随机抽取 1,000 条评测 |
| `HotpotQA` | 维基百科多跳问答 / 联想记忆 | 1,000 queries；9,811 passages；图含 91,011 节点（81,200 短语 + 9,811 段落）、1,246,682 边 | 跨两篇维基段落推理的问题与候选段落库 | 随机抽取 1,000 条评测 |
| `LV-Eval (hotpotwikiqa-mixup 256k)` | 去泄漏长上下文多跳问答 / 联想记忆 | 全部 124 queries；22,849 切分段落；图含 198,044 节点（175,195 短语 + 22,849 段落）、3,364,581 边 | 通过关键词与短语替换来抑制模型参数记忆泄漏、检验纯外部知识综合能力；长文档被切分为短段落构建统一 RAG 检索库 | 评测集全部 124 条 |
| `NarrativeQA` | 长篇小说故事理解 / 语义整合（Discourse Understanding） | 293 queries（源自随机 10 篇长篇小说）；4,111 passages；图含 13,335 节点（9,224 短语 + 4,111 段落）、132,097 边 | 面向整本长篇小说的深度叙事与情节理解问答，长文本同样切分为标准 RAG 段落池 | 随机抽取 10 篇长文档及其对应的 293 条问题 |

> 补充说明：*上表图规模统计均基于 `Llama-3.3-70B-Instruct` 建图结果（附录 Table 10，同时原文也给出了 `GPT-4o-mini` 建图统计）。部分数据集的官方原始划分子集名称未全部展开写明比例，遵循前作评测协议抽样构建统一语料池。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Passage Recall@5` / `Recall@2` | ↑ | Top-5 / Top-2 检索段落命中全部支持段落的比例（注：`GraphRAG` 和 `LightRAG` 不直接产出段落级排名故未参与 Table 3 对比） | 检索准确度 |
| `F1` / `EM` | ↑ | 遵循 MuSiQue 标准的词元级 F1（主实验 Table 2）与精确匹配率 Exact Match（附录 Table 8），并用 Bootstrap 检验统计显著性（$p < 0.05$） | 端到端 QA 质量 |
| `Indexing Tokens` & `Time` | ↓ | 在 MuSiQue（11,656 段落）上离线构图的 Input/Output Token 总数与耗时（分钟） | 离线建库成本与速度 |
| `QA Time/Query` & `GPU Memory` | ↓ | 单次问答平均耗时（秒）与 QA 阶段额外显存占用（GB，不含共享模型权重） | 在线推理延迟与存储开销 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **传统检索**：`None`（无检索测参数记忆）、`BM25`、`Contriever`、`GTR (T5-base)`。
  - **7B 大型嵌入模型（BEIR SOTA）**：`Alibaba-NLP/GTE-Qwen2-7B-Instruct`、`GritLM/GritLM-7B`、`nvidia/NV-Embed-v2 (7B)`。
  - **结构增强型 RAG**：`RAPTOR`、`GraphRAG`（Local 模式，因生成短语汇总，由同一 QA Prompt 改写对齐格式）、`LightRAG`（Local 模式）、`HippoRAG`（初代，均使用相同的 `Llama-3.3-70B-Instruct` 和 `NV-Embed-v2` 重新复现以保证公平对比）。
- **关键实验设置**：
  - 默认 LLM：`Llama-3.3-70B-Instruct`（4 张 NVIDIA H100 上通过 vLLM 张量并行部署），附录 C 亦测试了闭源模型 `GPT-4o-mini`；默认嵌入模型为 `NV-Embed-v2`（§6.4 测试了切换到另外两个 7B 模型）。
  - 核心超参数：同义阈值 $\tau = 0.8$、PPR 阻尼系数 $= 0.5$、段落节点重置权重因子 $= 0.05$、候选三元组 $k=5$、短语种子上限 $= 5$、QA 读取 Top-5 段落、温度 $= 0.0$。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2 & Table 3 & Figure 1）**：
  - **全维度 QA F1 领先（Table 2, Llama-3.3-70B-Instruct）**：`HippoRAG 2` 全数据集平均 F1 达到 **59.8**，全面击败最强稠密检索模型 `NV-Embed-v2`（57.0）及所有结构化 RAG（`HippoRAG` 53.1、`GraphRAG` 49.6、`RAPTOR` 48.8、`LightRAG` 6.6）。在单跳事实问答 `NQ` 上达到 **63.3**（vs `NV-Embed-v2` 61.9，$p<0.05$），长叙事理解 `NarrativeQA` 达 **25.9**（vs 25.7，彻底修复了初代 16.3 的暴跌），多跳 `2Wiki` 达 **71.0**（+9.5%）、`MuSiQue` 达 **48.6**（+2.9%）、去泄漏长文 `LV-Eval` 达 **12.9**（+3.1%）。按三大类别均值（Figure 1）：事实记忆 `59.75` vs `58.80`，语义理解 `25.90` vs `25.70`，联想记忆 `62.96` vs `58.81`（摘要称联想记忆任务相比 SOTA 嵌入模型提升 7%）。用 `GPT-4o-mini` 同样保持第一（平均 F1 `58.1` vs `NV-Embed-v2` `55.7`，Table 8）。
  - **检索召回率大幅提升（Table 3 & Table 9）**：`HippoRAG 2` 平均 `Passage Recall@5` 达到 **78.2**（vs `NV-Embed-v2` 73.4、`HippoRAG` 复现版 63.8），`Recall@2` 达 **61.1**（vs `58.9`）。在 `MuSiQue` 和 `2Wiki` 上 `R@5` 分别超出 `NV-Embed-v2` **+5.0%**（74.7 vs 69.7）和 **+13.9%**（90.4 vs 76.5），同时在 `NQ` 上达到 **78.0**（高于 `NV-Embed-v2` 的 75.4）。
- **消融实验（Table 4 & Table 5 & §6.3–§6.4）**：
  - **Query-to-Triple 是最大提升来源（Table 4）**：在三大主力多跳集上，平均 `R@5` 从 `HippoRAG 2` 的 **87.1**，退回 `NER-to-Node` 后骤降至 **74.6**（-12.5%），换成 `Query-to-Node` 更是跌至 **59.6**（说明整个 Query 与短语节点粒度不匹配，必须匹配三元组）。
  - **段落节点整合（Passage Node）至关重要**：去掉段落节点后平均 `R@5` 降至 **81.0**，尤其 `MuSiQue` 从 74.7 暴跌至 63.7（-11.0%），HotpotQA 从 96.3 降至 88.9（-7.4%）。
  - **识别记忆过滤（Triple Filter）**：去掉后平均 `R@5` 从 87.1 降至 86.4（MuSiQue 74.7 $\rightarrow$ 73.0，HotpotQA 96.3 $\rightarrow$ 95.4）。
  - **重置权重因子（Table 5）**：段落节点重置权重设为 `0.05` 时在 MuSiQue（80.5）与 NQ（76.9）验证集上取得最佳平衡。
  - **持续语料扩展与编码器鲁棒性（Figure 3 & Table 7）**：文档规模从 25% 增至 100% 时，`HippoRAG 2` 在简单（NQ）和复杂（MuSiQue）任务上始终稳定领先 `NV-Embed-v2`；更换为 `GTE-Qwen2-7B` 或 `GritLM-7B` 后依然一致提分（MuSiQue R@5 均提升 5% 左右）。
- **效率、成本与局限性分析（Table 12 & 附录 E/F）**：
  - **资源开销（Table 12，MuSiQue 11,656 段落）**：`HippoRAG 2` 离线消耗 9.2M 输入 + 3.0M 输出 Token（与初代完全相同），远低于 `LightRAG`（68.5M / 18.3M）和 `GraphRAG`（115.5M / 36.1M，高出 12 倍以上）；建库耗时 99.5 分钟（vs `GraphRAG` 277.0 min、`LightRAG` 235.0 min）；单次查询仅 **1.2 秒**（vs `GraphRAG` 10.7s、`LightRAG` 13.3s、`NV-Embed-v2` 0.3s）。主要代价是由于额外存储全部三元组嵌入，QA 阶段额外显存占用从初代 6.0 GB 增至 **9.9 GB**（`NV-Embed-v2` 为 1.7 GB）。
  - **错误分析（附录 E & Table 11）**：在 100 个 `R@5 < 1.0` 的错误样本中（2/3/4 跳分别占 26%/41%/33%），构图阶段仅 2% 样本的 1-hop 邻域不含支持短语，主要瓶颈在于两处：(1) **识别记忆过滤误杀**：匹配不到支持短语的样本比例从过滤前的 7% 上升到过滤后的 26%，且 18% 样本被过滤成空列表回退到向量检索；(2) **PPR 图搜索瓶颈**：50% 的失败样本中至少一半链接到的短语节点本身位于支持段落内，但 PPR 仍未能将支持段落排入 Top-5。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - 第二章“相关工作 / GraphRAG 技术演进”：作为初代 HippoRAG 的直接演进形态，系统性地阐述“**为什么早期图 RAG 会在基础任务退化，以及如何通过异构图与识别记忆实现非参数持续学习统一框架**”；
  - 第三/四章核心方法对比与实验部分：目前基于 PPR 路线的最强学术 SOTA 基线。
- **可借鉴之处**：
  1. **“只用 KG 辅助检索，不扩充生成文本进语料库”的原则**：Table 2 中 `LightRAG`（6.6）与 `GraphRAG`（49.6）在精确 QA 上严重受损的反例说明，在追求精准事实问答时，直接把 LLM 生成的摘要混入检索池往往弊大于利，将原段落作为图节点做统一排序是更稳健的设计。
  2. **Query-to-Triple 解决粒度错位**：用整句 Query 匹配三元组而不是匹配孤立短语或先做脆弱的 Query NER，在 `Table 4` 中带来了 +12.5% 到 +27.5% 的巨大召回差距，非常值得在自有 GraphRAG 设计中采纳。
  3. **多维度评测基线设计**：论文不再只测多跳数据集，而是同时覆盖 `Simple QA（事实） + Multi-Hop QA（联想） + Discourse（宏观理解） + Continual Expansion（增量扩展）`，这套评测矩阵可直接作为毕业论文的实验评估范式。
- **批判性思考与可改进点**：
  1. **Triple Filter 提示词对泛化性的潜在风险与误杀率**：过滤阶段使用了 `DSPy MIPROv2` 优化提示词，但附录 E 显示它导致 7% $\rightarrow$ 26% 的支持短语流失（Table 11 第一个例子中甚至把全部相关三元组过滤空了）。未来可研究带置信度保留的软过滤，或结合轻量级重排器替代硬筛选。
  2. **显存与全段落种子开销**：为了 Query-to-Triple 和全段落种子初始化，系统需要常驻大量三元组向量（9.9 GB 显存）并对所有段落打分，在千万级文档库上需要结合倒排/HNSW 近似检索做局部候选剪枝，而非全量段落赋初值。
  3. **PPR 仍未显式建模关系方向与多跳时序约束**：50% 错误病例中种子已在正确文档却未排进 Top-5，说明无向/等权 PPR 在高连接度干扰节点处仍会分散概率质量，可结合类似 *PathRAG* 的流剪枝或关系感知游走进一步改进。
