# SciBERT: A Pretrained Language Model for Scientific Text

> **中文译名**：SciBERT：面向科学文献文本的预训练语言模型
> **作者与机构**：Iz Beltagy, Kyle Lo, Arman Cohan (Allen Institute for Artificial Intelligence, Seattle, WA, USA)
> **发表会议 / 年份**：EMNLP-IJCNLP 2019（pp. 3615–3620, 2019 年 11 月）
> **研究标签**：`Scientific NLP` `Pretrained Language Model` `Domain Adaptation` `BERT`
> **代码 / 项目主页**：https://github.com/allenai/scibert/
> **一句话总结（TL;DR）**：针对科学领域标注数据稀缺、通用预训练模型（如 BERT）词表与语料分布失配的问题，本文在 114 万篇 Semantic Scholar 科学论文全文（3.17B tokens）上从头构建领域词表 `SCIVOCAB` 并预训练 `SciBERT`，在跨生物医学、计算机科学及多领域的 5 类核心 NLP 任务上相对 `BERT-Base` 平均提升 +2.11 F1（微调）/+2.43 F1（冻结）并刷新多项 SOTA。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 近几十年科学文献数量呈指数级增长，利用自然语言处理（NLP）技术对海量学术论文进行大规模知识抽取与机器阅读变得至关重要。
- 以 ELMo、GPT、BERT 为代表的无监督预训练语言模型通过在大规模无标注语料上学习上下文词表示（contextualized token embeddings），仅需在其上叠加极简的任务特定网络即可大幅提升下游 NLP 性能，这对标注昂贵的垂直领域极具吸引力。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（科学领域标注数据稀缺）**：通用领域可通过众包获得大规模标注数据，但科学文献标注需要深厚的领域专业知识，收集成本极高、规模受限。
- **痛点 2（通用预训练语料与词表失配）**：现有公开的 BERT、ELMo 等预训练模型均在新闻、维基百科等通用语料上训练，其 WordPiece 词表（`BASEVOCAB`）与科学文献常用术语差异巨大（实验测得 `BASEVOCAB` 与科学领域词表 `SCIVOCAB` 的 token 重合率仅为 **42%**）。
- **痛点 3（已有科学领域适应模型覆盖单一且沿用通用词表）**：同期相关工作如 BioBERT（仅在 PubMed/PMC 生物医学语料上继续预训练）和 ClinicalBERT（仅在 MIMIC-III 临床文本上训练）均局限于单一医学子领域，且沿用原始 `BASEVOCAB` 而未构建领域专属词表。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：能否在多学科科学论文**全文**语料上，结合领域专属词表预训练一个与 `BERT-Base` 同规模的通用科学语言模型，并系统评估（1）端到端微调 vs. 冻结特征提取，（2）领域专属词表 `SCIVOCAB` vs. 通用词表 `BASEVOCAB` 对下游科学 NLP 任务的实际贡献？
- **主要贡献**：
  1. 发布 **SciBERT** 预训练模型及代码（含 cased/uncased 与 `BASEVOCAB`/`SCIVOCAB` 共 4 种变体），基于 114 万篇多学科论文全文预训练，成为科学文本表示的核心基础骨干。
  2. 系统性地对比实验了**端到端微调（Finetuning）**与**冻结词向量叠加任务特定结构（Frozen Embeddings）**的优劣，并定量消融了领域专属词表 `SCIVOCAB` 的增益。
  3. 在涵盖生物医学（Bio）、计算机科学（CS）及多领域（Multi）的 5 大类科学 NLP 任务（NER、PICO、CLS、REL、DEP）上全面评测，显著超越 `BERT-Base`，并在多项任务（含部分 BioBERT 评测集）上取得新 SOTA。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **预训练阶段输入**：
  - 语料来源：从 Semantic Scholar 语料库中随机采样 **114 万篇（1.14M）科学论文全文**（不仅限于摘要），其中 **18%** 为计算机科学（CS）论文，**82%** 为广义生物医学（Biomedical）论文。
  - 语料规模：平均每篇论文包含 154 个句子（2,769 个 tokens），总计 **3.17B tokens**（与原版 BERT 的 3.3B tokens 规模相当）。
  - 预处理与分词：使用针对科学文本优化的 **ScispaCy** 进行分句；使用 **SentencePiece** 在科学语料上无监督构建 30K 大小的 WordPiece 领域词表 `SCIVOCAB`（分 cased 与 uncased 两个版本，与 `BASEVOCAB` 规模一致）。序列最大长度分两阶段设置：先 128 tokens，后 512 tokens。
- **下游任务阶段输入**：
  - **文本分类（CLS）**：单句或论文标题文本，经 WordPiece 分词后加 `[CLS]` 特殊 token 输入。
  - **关系分类（REL）**：包含两个目标实体的句子，在两个实体两侧**插入特殊 token** 进行包裹标记后输入。
  - **序列标注（NER / PICO）**：待标注的科学文本句子 token 序列。
  - **依存句法分析（DEP）**：待解析的科学文献句子 token 序列（不使用词性标注 POS 特征）。
  - 大小写选择规范：遵循 BERT 原文惯例，**NER 与 DEP 使用 cased 版本**，**其余任务（CLS、REL、PICO）使用 uncased 版本**（作者补充轻量实验发现 uncased 有时甚至在 NER 上也略优于 cased）。

### 2.2 整体处理流程（Overall Pipeline）
SciBERT 采用标准的“无监督领域预训练 + 下游任务适配”两阶段范式：先在 1.14M 科学论文全文上基于与 `BERT-Base` 相同的多层双向 Transformer 架构进行预训练，随后在下游任务上支持“端到端微调”与“冻结特征提取”两种使用方式。

```mermaid
flowchart LR
    A["1.14M Semantic Scholar 论文全文<br/>(18% CS + 82% Bio, 3.17B tokens)"] --> B["ScispaCy 分句 +<br/>SentencePiece 构建 30K SCIVOCAB"]
    B --> C["SciBERT 预训练 (BERT-Base 架构)<br/>阶段1: max_len=128 (5天)<br/>阶段2: max_len=512 (2天)"]
    C --> D["下游适配模式 A: 端到端微调<br/>CLS/REL: [CLS]+Linear<br/>NER/PICO: Token+Linear+CRF<br/>DEP: Biaffine Attention"]
    C --> E["下游适配模式 B: 冻结特征提取<br/>CLS/REL: 2层BiLSTM+MLP<br/>NER/PICO: 2层BiLSTM+CRF<br/>DEP: 2层BiLSTM+Biaffine"]
```

1. **阶段一：科学词表构建与语料预处理（§2）**
   - 用 ScispaCy 对 1.14M 论文全文分句，并用 SentencePiece 训练 30K 大小的 `SCIVOCAB`（cased / uncased）。
   - 同时保留原版 `BASEVOCAB` 作为对照变体，用于量化词表领域化的独立贡献。
2. **阶段二：两阶段无监督预训练（§3.3）**
   - 模型架构与参数量与 `BERT-Base` 完全一致（多层双向 Transformer）。
   - 针对 `SCIVOCAB` 变体（cased / uncased），从零开始（from scratch）在单台 8 核 TPU v3 上训练 1 周：前 5 天限制最大序列长度 128 tokens 直至训练损失不再下降，后 2 天放开至最大长度 512 tokens 继续训练。
   - 针对 `BASEVOCAB` 变体（cased / uncased），直接从官方 `BERT-Base` 权重初始化继续预训练，总训练时长减少 2 天。
3. **阶段三：下游任务适配（§3.4 & §3.5）**
   - **端到端微调（Finetuning）**：
     - `CLS` / `REL`：将 `[CLS]` 对应的最终层向量送入线性分类层。
     - `NER` / `PICO`：将每个 token 的最终层向量送入线性分类层（Softmax）并额外叠加 **CRF（条件随机场）** 层，确保输出合法的实体边界。
     - `DEP`：采用 Dozat & Manning (2017) 架构，使用维度为 100 的依存标签与弧嵌入，直接以 BERT 输出向量替代堆叠 BiLSTM 送入双仿射注意力（Biaffine Matrix Attention）。
   - **冻结词向量（Frozen Embeddings）**：
     - 冻结 SciBERT 参数，将其作为类似 ELMo 的上下文词向量提取器。
     - `CLS` / `REL`：将句子向量序列送入 2 层 BiLSTM（隐藏层维度 200），拼接首尾隐藏状态后经 200 维隐藏层的 MLP 分类。
     - `NER` / `PICO`：同上 2 层 BiLSTM 接 CRF 层。
     - `DEP`：使用完整的 Dozat & Manning (2017) 模型（含 2 层 BiLSTM 与 100 维标签/弧嵌入）。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **预训练阶段**：（1）被随机掩码（Masked）位置的原始 token；（2）输入句子对是否为相邻的上下文句子。
  - **下游阶段**：视任务而定，分别预测实体/PICO 的序列标注标签（NER / PICO）、句子类别或引文意图标签（CLS）、实体对之间的关系类别（REL）以及依存弧与依存关系标签（DEP）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **预训练阶段**：遵循原版 BERT，联合优化**掩码语言模型（MLM）**损失与**下一句预测（NSP）**损失。
  - **下游微调与冻结阶段**：均采用 **Cross-Entropy Loss（交叉熵损失）**，使用 **Adam** 优化器（NER/PICO 结合 CRF 进行序列级解码与优化）。
- **推理阶段输出方式（Inference）**：
  - `CLS` / `REL` 通过线性层/MLP 输出各类别得分取最高类别；`NER` / `PICO` 通过 CRF 解码得到合法的实体/PICO 跨度序列；`DEP` 通过双仿射注意力预测每个词的中心词（head）及依存关系标签（label）。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `BC5CDR` (Li et al., 2016) | 生物医学（Bio） | 文中未明确说明 | 生物医学文本句子，化学物质/疾病命名实体识别（NER）跨度标注 | 沿用原数据集划分（文中未详述具体条数） |
| `JNLPBA` (Collier & Kim, 2004) | 生物医学（Bio） | 文中未明确说明 | 生物医学文本句子，生物实体（如蛋白、DNA 等）NER 跨度标注 | 沿用原数据集划分（文中未详述具体条数） |
| `NCBI-disease` (Dogan et al., 2014) | 生物医学（Bio） | 文中未明确说明 | 生物医学文本句子，疾病名称 NER 跨度标注 | 沿用原数据集划分（文中未详述具体条数） |
| `EBM-NLP` (Nye et al., 2018) | 生物医学（Bio） | 文中未明确说明 | 临床试验论文摘要，Token 级标注 PICO（研究对象 Participants、干预 Interventions、对照 Comparisons、结果 Outcomes）跨度 | 沿用原数据集划分（文中未详述具体条数） |
| `GENIA` (Kim et al., 2003) | 生物医学（Bio） | 文中未明确说明 | 生物医学文本句子，依存句法树（DEP，弧与依存关系标签）标注 | 沿用原数据集划分（文中未详述具体条数） |
| `ChemProt` (Kringelum et al., 2016) | 生物医学（Bio） | 文中未明确说明 | 生物医学句子（内含特殊 token 包裹的实体对），化学-蛋白关系分类（REL）标签 | 沿用原数据集划分（文中未详述具体条数） |
| `SciERC` (Luan et al., 2018) | 计算机科学（CS） | 文中未明确说明 | CS 论文摘要，同时包含命名实体（NER）标注与给定真值实体对的关系分类（REL）标注 | 沿用原数据集划分（文中未详述具体条数） |
| `ACL-ARC` (Jurgens et al., 2018) | 计算机科学（CS） | 文中未明确说明 | 引用其他论文的科学句子，标注引文意图（如 Comparison、Extension 等，CLS） | 沿用原数据集划分（文中未详述具体条数） |
| `Paper Field`（本文基于 MAG 构建） | 多学科（Multi，Microsoft Academic Graph） | 7 个学科，每学科约 **12K** 训练样本（总计约 84K 训练样本；验证/测试集规模文中未明确说明） | 输入为论文标题，分类映射到 7 个学科之一（地理、政治、经济、商业、社会学、医学、心理学，CLS） | 有 Train / Dev / Test（具体划分比例文中未明确说明） |
| `SciCite` (Cohan et al., 2019) | 多学科（Multi） | 文中未明确说明 | 多学科科学论文中的引文句子，标注引文意图类别（CLS） | 沿用原数据集划分（文中未详述具体条数） |

> 补充说明：对于 `SciERC` 的关系分类（REL）子任务，本文是在**给定真实实体（gold entities）**的前提下做单句关系分类，而非原论文 Luan et al. (2018) 的联合实体关系抽取，因此原文明确指出该子任务结果不可与原论文 SOTA 直接对比；`Paper Field` 为本文新建数据集，无历史 SOTA。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Span-level Macro F1` | ↑ | 用于 `NER` 任务（`BC5CDR`、`JNLPBA`、`NCBI-disease`、`SciERC`）：在实体跨度级别计算各类别 F1 后取宏平均 | 实体识别准确性 |
| `Token-level Macro F1` | ↑ | 用于 `PICO` 任务（`EBM-NLP`）：在 token 级别计算 PICO 各类别 F1 后取宏平均 | 临床信息抽取准确性 |
| `Sentence-level Macro F1` | ↑ | 用于 `CLS`（`ACL-ARC`、`Paper Field`、`SciCite`）及 `SciERC-REL`：句子级多分类宏平均 F1 | 文本/关系分类准确性 |
| `Micro F1` | ↑ | 专用于 `ChemProt`（REL）：按全部样本微平均计算的 F1 | 生物医学关系分类准确性 |
| `LAS` / `UAS` | ↑ | 用于 `DEP`（`GENIA`）：去标点后的带标签依存准确率（Labeled Attachment Score）与无标签依存准确率（Unlabeled Attachment Score）；模型超参按 `LAS` 调优，跨数据集总平均分仅计入 `LAS`（排除 `UAS`） | 句法解析准确性 |

> 统计口径补充：Table 1 中所有实验结果均为多个不同随机种子运行的平均值；显著性判定采用 **95% bootstrap 置信区间**（若差距在置信区间内则多个结果同时加粗）。

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **通用预训练基线**：官方 `BERT-Base`（cased / uncased，使用 `BASEVOCAB`），分别评估 Frozen 与 Finetune 两种模式。
  - **历史任务 SOTA**：各数据集发表时的最佳模型（含 JNLPBA 上的多数据集 BiLSTM-CRF 集成、NCBI-disease 上的 **BioBERT**、GENIA 上带 POS 特征的 Dozat & Manning 模型、ACL-ARC/SciCite 上的结构脚手架模型等）。
  - **领域预训练基线（Table 2）**：**BioBERT**（在 18B 生物医学 tokens 上基于 `BERT-Base` 继续预训练）。
- **关键实验设置**：
  - **预训练硬件与预算**：单台 **8 核 TPU v3**；`SCIVOCAB` 从头训练 1 周（5 天 len=128 + 2 天 len=512）；`BASEVOCAB` 继续训练 5 天。
  - **微调超参数（§3.4）**：Dropout = 0.1，Adam，Batch Size = 32，Epoch ∈ {2, 3, 4, 5}，学习率 ∈ {5e-6, 1e-5, 2e-5, 5e-5}，采用倾斜三角学习率调度（slanted triangular schedule，等价于线性预热 + 线性衰减）；按验证集挑选最佳组合，多数任务最优为 **2 或 4 epochs、LR = 2e-5**。
  - **冻结特征超参数（§3.5）**：Dropout = 0.5，Adam，Batch Size = 32，LR = 0.001，验证集早停（patience = 10）；2 层 BiLSTM 隐藏维度 200，MLP 隐藏维度 200。
  - **框架实现**：基于 PyTorch + AllenNLP，权重通过 `pytorch-transformers` 转换。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 1 & Table 2）**：
  - **整体表现**：跨全部数据集平均（不含 UAS），`SciBERT-Finetune` 达到 **79.27**，较 `BERT-Base-Finetune`（77.16）提升 **+2.11 F1**；`SciBERT-Frozen` 达到 **76.01**，较 `BERT-Base-Frozen`（73.58）提升 **+2.43 F1**。
  - **生物医学领域（Bio）**：`SciBERT` 相对 `BERT-Base` 提升 **+1.92 F1**（微调）/ **+3.59 F1**（冻结）；在 `BC5CDR`（**90.01** vs. 88.85）、`ChemProt`（**83.64** vs. 76.68）和 `EBM-NLP`（**72.28** vs. 66.30）上刷新 SOTA。在 Table 2 与 **BioBERT** 的直接对比中，尽管 SciBERT 的生物医学预训练语料远小于 BioBERT（18B tokens），但仍在 `BC5CDR`（90.01 vs. 88.85）和 `ChemProt`（83.64 vs. 76.68）上反超 BioBERT，在 `JNLPBA`（77.28 vs. 77.59）上接近，仅在 `NCBI-disease`（88.57 vs. 89.36）上略低。
  - **计算机科学领域（CS）**：相对 `BERT-Base` 提升最显著——**+3.55 F1**（微调）/ **+1.13 F1**（冻结）；刷新 `SciERC-NER`（**67.57** vs. 64.20）与 `ACL-ARC`（**70.98** vs. 67.9）的 SOTA；`SciERC-REL` 达到 **79.97**（vs. BERT-Base 78.71）。
  - **多学科领域（Multi）**：相对 `BERT-Base` 提升 **+0.49 F1**（微调）/ **+0.93 F1**（冻结）；在 `SciCite` 上微调（**85.49**）与冻结（**85.42**）均超越历史 SOTA（84.0）；`Paper Field` 达 **65.71**（vs. BERT-Base 65.37）。
- **消融实验（Ablation Study）**：
  - **端到端微调 vs. 冻结词向量（§5.1）**：微调全面优于“冻结 + 任务特定 BiLSTM”——`SciBERT` 平均高 **+3.25 F1**，`BERT-Base` 平均高 **+3.58 F1**。分领域看，微调在 CS（SciBERT +5.59 F1）和 Bio（+2.94 F1）上收益最大，在 Multi（+0.70 F1）上收益最小。值得注意：除 `BC5CDR` 和 `SciCite` 外，**微调后的 `BERT-Base` 甚至优于或持平于冻结的 `SciBERT`**。
  - **领域词表 `SCIVOCAB` vs. `BASEVOCAB`（§5.2）**：在微调设置下对比 `SciBERT-SCIVOCAB` 与 `SciBERT-BASEVOCAB`，使用 `SCIVOCAB` 平均带来 **+0.60 F1** 增益（Bio +0.76，CS +0.61，Multi +0.11）。作者指出：相比 SciBERT 相对 BERT-Base 的 +2.11 F1 总提升，虽然领域词表有效，但 **SciBERT 的主要收益仍来自科学语料本身的预训练**。
- **效率 / 鲁棒性 / 局限性分析（§7）**：
  - **模型规模受限**：本文仅发布了 `BERT-Base` 规模的模型，尚未训练 `BERT-Large` 对应版本。
  - **学科配比不均衡**：预训练语料中 82% 为生物医学、仅 18% 为计算机科学，缺乏人文社科及其他理工学科，作者将其列为未来研究方向（探索不同领域比例配比以构建更通用的跨学科单一模型）。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：**第二章相关工作（科学文献表示学习的预训练基座演进）**的起点文献。几乎所有后续科学文档表示与引文推荐模型——包括 `SPECTER`、`SciNCL`、`ASPIRE`、`SPECTER2` 以及免训练重排框架 `ILCiteR`——均以 `SciBERT` 作为初始化骨干编码器或冻结语义编码器。
- **可借鉴之处**：
  - **全文预训练 + 领域词表的基座设计**：使用论文全文（而非仅标题/摘要）与领域词表是科学文本建模的核心基础；而消融结论“领域语料预训练贡献（主体） > 领域词表贡献（+0.60 F1）”以及“微调 > 冻结特征（+3.25 F1）”为后续选择预训练/微调策略提供了清晰的实证依据。
  - **严格统计评测规范**：多随机种子平均 + 95% bootstrap 置信区间判定的实验汇报方式值得在毕业论文实验章节借鉴。
- **批判性思考与可改进点**：
  - **仅利用纯文本信号，缺乏文档级与引文图结构监督**：SciBERT 仅做句子级的 MLM + NSP 预训练，直接用其 `[CLS]` 做文档相似度或引文检索时表现较弱（这正是后续 SPECTER / SciNCL / ASPIRE 引入引文对比学习、以及 ILCiteR 在短查询下纯 SciBERT 落后于 BM25 的根本原因）。
  - **512 Token 长度瓶颈与学科偏斜**：最大 512 tokens 无法覆盖长论文全文，且 82% Bio / 18% CS 的语料分布决定了它在跨 20+ 学科（如 SciRepEval / MDCR 场景）上的泛化存在天花板。
