# Large-scale Evaluation of Transformer-based Article Encoders on the Task of Citation Recommendation

> **中文译名**：基于 Transformer 的论文编码器在引文推荐任务上的大规模评测（及 MDCR 多学科基准）
> **作者与机构**：Zoran Medić, Jan Šnajder (Text Analysis and Knowledge Engineering Lab, Faculty of Electrical Engineering and Computing, University of Zagreb, Croatia)
> **发表会议 / 年份**：SDP 2022 (Proceedings of the Third Workshop on Scholarly Document Processing, pp. 19–31)
> **研究标签**：`Citation Recommendation` `Large-Scale Evaluation` `BM25 vs Dense Retrieval` `MDCR Benchmark` `Scholarly Document Processing`
> **代码 / 项目主页**：[https://github.com/zoranmedic/mdcr](https://github.com/zoranmedic/mdcr)
> **一句话总结（TL;DR）**：本文指出 SciDocs 等小规模随机负例基准严重高估了神经论文编码器（SPECTER、SciNCL、ASPIRE）的真实检索能力，在 S2ORC 上开展了 200K–2M 候选池与 19 学科大规模引文推荐评测，意外发现传统词法检索 **BM25** 在大候选池与绝大多数非 CS/生医学科上反超 SOTA 神经模型，并据此构建了包含 6 类高难度负候选的多学科基准 **MDCR**（直接催生了后续 SPECTER2 的宽学科预训练）。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 基于 Transformer 的论文编码器（Transformer-based Article Encoders, TAEs），如 SciBERT、SPECTER、SciNCL 和 ASPIRE，将学术论文编码为稠密向量，可与 FAISS 等 GPU 近邻检索结合应用于全局引文推荐（Global Citation Recommendation, CR）与文献发现。
- 此前这些模型主要在 SciDocs、RELISH、TREC-COVID、CSFCUBE 等基准上评估并取得了极高分数。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：候选池过小且随机负例过于简单**：现有基准候选池极小（如 SciDocs 仅 25 个随机负例、RELISH 60 个、CSFCUBE 125 个、TREC-COVID ~300 个），与真实场景中面对数十万至数百万候选文献的检索环境相差甚远，导致性能估计过度乐观。
- **痛点 2：领域严重偏科**：RELISH 和 TREC-COVID 仅限生物医学，CSFCUBE 仅限计算机科学，SciDocs 也有超过 70% 的查询来自计算机科学，无法检验模型在人文、社科、地学等其他学科的泛化能力。
- **痛点 3：缺乏发表年份时间约束**：SciDocs 等基准未按发表年份过滤，可能导致将发表时间晚于查询论文的文献作为候选推荐。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：（1）在百万级候选池与跨 19 个学科的真实全局引文推荐场景中，主流双塔神经论文编码器（TAEs）相比传统词法检索基线 **BM25** 的真实性能如何？（2）如何构造一个规模可控、覆盖多学科且包含高难度负例的标准化基准，以更真实地评估科学论文表征？
- **主要贡献**：
  1. 在 S2ORC 上开展**数据集级（200K / 500K / 1M / 2M 候选池）**与**学科级（19 个 MAG 学科各 100K 候选池）**大规模评测，揭示**随着候选池增大，稠密神经检索衰减快于稀疏检索，传统 BM25 在 1M/2M 大池和多数分学科场景下反超 SPECTER、SciNCL 与 ASPIRE**。
  2. 构建并开源**多学科引文推荐基准 MDCR**（Multi-Domain Citation Recommendation）：覆盖 19 个 MAG 学科（3,800 查询 × 65 候选 = 247,000 对，约为 SciDocs 的 10 倍），采用 4 种策略构造 6 类不同难度的负候选，支持按学科与按负例类型进行细粒度诊断分析。

---

## 二、方法详解（Methodology）

> 注：本文为**大规模实证评测与基准构建研究**，不提出新的神经模型结构，而是以**免训练（Zero-shot / 冻结权重）**方式评测主流预训练双塔论文编码器（TAEs），并基于大规模评测结果系统构建 MDCR 基准。

### 2.1 输入是什么（Input）
- **模型输入形态**：所有参评模型均仅输入论文的**标题与摘要**。
  - **神经双塔编码器（TAEs）**：输入拼接序列 `title [SEP] abstract`；其中 `SciBERT`、`SPECTER`、`SciNCL` 取末层 `[CLS]` 向量，而 `TS-ASPIRE`（仅评估支持 ANN 检索的单匹配变体，排除计算复杂度过高的 `OT-ASPIRE`）对每个句子在各层的 token 嵌入做 Mean-Pooling（按原文 §3 表述）。排除不兼容近邻检索的 Cross-Encoder。
  - **词法基线（BM25）**：将标题与摘要转为词袋向量，通过 Pyserini（Lucene）索引与打分。
- **原始语料过滤与时间防泄露（§3）**：
  - 从 **S2ORC**（81.1M 篇论文）过滤掉缺年份、缺标题、摘要不足 30 字符或 S2ORC 内引用少于 3 篇的论文，得到约 **16M 篇预过滤语料库**。
  - **时间划分**：查询论文统一采自 **2019 年**发表的论文（并剔除 SPECTER 与 SciNCL 训练集中的查询论文；写作时 ASPIRE 训练集未公开故未去重），候选论文限制为 **2019 年及以前**发表。

### 2.2 整体处理流程（Overall Pipeline）
全文流程分为**“大规模双视角实证评测（数据集级 + 19 学科级）”**与**“基于大规模结果构造 MDCR 高难度多学科基准并诊断评测”**两个阶段。

```mermaid
flowchart LR
    A["S2ORC 81.1M 语料 -> 过滤保留 16M 论文 (查询=2019年, 候选<=2019年)"] --> B["阶段一A: 数据集级大规模评测 (3800查询 x 200K/500K/1M/2M池)"]
    A --> C["阶段一B: 学科级大规模评测 (19 MAG学科 x 200查询 x 100K学科池)"]
    B --> D["FAISS GPU 检索 (TAEs) vs Pyserini BM25 -> 评估 Top-500"]
    C --> D
    C --> E["阶段二: 4策略构造 MDCR 负候选 (每查询 5正 + 60负 = 65候选)"]
    E --> F["模型难负例30 (BM25/SPECTER/SciNCL各10) + 引文图近邻10 + 领域高被引10 + 随机10"]
    F --> G["阶段三: MDCR 全池 (247K对) 评测 + 分候选类型难度诊断"]
```

1. **阶段一：大规模检索评测（§3）**
   - **数据集级（Dataset-level）**：从 2019 年论文中随机采样 3,800 篇查询（平均每篇 29 条真实引用），分别构建 **200K、500K、1M、2M** 四档候选池（包含查询的全部真实引用 + 随机负例），每档重复采样 3 次取均值。
   - **学科级（Field-level）**：在 **19 个 MAG 学科**中每学科采 200 篇 2019 年查询（共 3,800 篇），为每个学科构建 **100K** 学科专属候选池——负例从该学科所有论文引用过的 `field-cited` 集合中采样（除 Art、History、Philosophy 总量不足 100K 外，其余均重复 3 次）。
2. **阶段二：MDCR 基准构建（§4.1，4 大策略生成 6 类负例）**
   - 沿用学科级 19 × 200 = 3,800 篇查询，每查询随机采 **5 篇真实引用正例**，再用以下 4 种策略采 **60 篇负例**（6 类各 10 篇）：
     1. **模型难负例（Model-based，30 篇）**：计算学科级各模型 Top-200 负例间的平均 Jaccard 重合度，选取重合度最低（犯错最互补）的 3 个模型——**`BM25`**、**`SPECTER`**、**`SciNCL`**，从各自 Top-200 中随机各采 10 篇负例。
     2. **引文图近邻（`Graph`，10 篇）**：对查询 $q$ 的每篇出链引用 $c_i \in OC_q$，计算引用重叠相似度 $O_{q, c_i} = \frac{|OC_q \cap (OC_{c_i} \cup IC_{c_i})|}{|OC_q|}$；按 $O_{q, c_i}$ 降序遍历 $c_i$，将其出入链邻居 $(OC_{c_i} \cup IC_{c_i}) \setminus OC_q$ 依次加入直至满 10 篇。
     3. **领域高被引（`Most cited`，10 篇）**：从查询所属 MAG 学科被引数 Top-200 论文中随机采 10 篇。
     4. **随机负例（`Random`，10 篇）**：从 16M 预过滤语料库随机采 10 篇作为简易基线。
3. **阶段三：MDCR 全池与分候选类型诊断评测（§4.3 & §4.4）**
   - 在全部 247,000 查询-候选对上按 19 学科评估，并进一步将候选池拆分为“5 正 + 某单一类型 10 负”的 6 个子集，量化各类负例难度与不同模型的错误模式差异。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：给定查询论文 $q$，输出候选池中论文的全局引文推荐排序列表（大规模评测取 Top-500，MDCR 对 65 篇候选全排序）。
- **训练目标与损失函数（免训练评测说明）**：
  - **神经论文编码器（TAEs）**：本文为**免训练（Zero-shot / 冻结权重）**评测，直接加载 HuggingFace 预训练模型，不进行任何重训或微调。
  - **词法基线（BM25）**：在按相同方式构造的独立验证集上调优词频饱和度 $k_1$ 与文档长度归一化参数 $b$（完整 BM25 评分公式见 Appendix A.1）。
- **推理阶段输出方式（Inference）**：TAEs 通过 FAISS 在向量空间中按近邻距离排序（ASPIRE 取单句最小距离）；BM25 按词袋相关性得分 $s(Q, D)$ 降序输出推荐列表。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `S2ORC 预过滤池` | 多学科（Lo et al., 2020） | 81.1M 过滤后保留约 16M 篇论文 | 含标题、摘要、发表年份、MAG 学科标签与引用关系 | 作为查询与候选池的统一采样母库 |
| `Dataset-level 大规模集` | 全学科混合（S2ORC） | 3,800 篇 2019 年查询（均含 29 正例）；4 档候选池：200K / 500K / 1M / 2M（≤2019 年） | 标题+摘要；标签为 S2ORC 中查询论文的真实引用文献 | 纯评测集（每档重复采样 3 次取均值；另建同构验证集调 BM25） |
| `Field-level 学科大规模集` | 19 个 MAG 学科（S2ORC） | 19 学科 × 200 篇 2019 年查询（3,800 篇）；每学科 100K 学科引文候选池 | 标题+摘要；负例采自该学科所有论文的出链引用集合 `field-cited` | 纯评测集（除 Art/His/Phi 外重复采样 3 次取均值） |
| `MDCR（本文新建基准）` | 19 个 MAG 学科（S2ORC） | 3,800 查询 × 65 候选 = **247,000** 查询-候选对（约 SciDocs 25K 对的 10 倍） | 每查询配 5 篇真实引用正例 + 60 篇负例（BM25 / SPECTER / SciNCL / Graph / Most cited / Random 各 10 篇） | 纯评测基准（支持全 19 学科或分学科/分候选类型评测） |

> 补充说明：为对比小规模与大规模落差，Appendix A Table 6 亦汇总了各 TAE 在 SciDocs “Cite” 任务上的历史报告成绩。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `MAP` | ↑ | Mean Average Precision（数据集级与学科级基于 Top-500 计算，MDCR 基于 65 候选全排序计算） | 整体推荐排序精度 |
| `NDCG` | ↑ | Normalized Discounted Cumulative Gain（用于数据集级 Table 1 与学科级 Appendix Table 7） | 位置加权排序质量 |
| `R@30` | ↑ | Recall@30，用于数据集级与学科级评测（因每篇查询平均有 29 篇真实引用，故设 $k=30$） | 大候选池头部召回能力 |
| `R@5` | ↑ | Recall@5，用于 MDCR 评测（因 MDCR 每篇查询固定配 5 篇正例，故设 $k=5$） | 精准头部召回能力 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **参评模型**：传统词法检索 `BM25`（Pyserini / Lucene）；神经论文编码器 `SciBERT`、`SPECTER`、`SciNCL`、`ASPIRE-BM`（TS-ASPIRE 生医版）、`ASPIRE-CS`（TS-ASPIRE CS 版，用于学科级与 MDCR）。
- **关键实验设置**：HuggingFace Transformers 提取向量 + FAISS GPU 检索；BM25 的 $b, k_1$ 在独立验证集上调优；具体 GPU 型号与运行耗时文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **数据集级大规模评测结果（Table 1）**：
  - **200K / 500K 池**：`SciNCL` 领先（200K: MAP **42.5** / NDCG **75.2** / R@30 **45.2**；500K: **33.4 / 69.3 / 37.6**），`ASPIRE-BM`（41.4 / 32.6）与 `BM25`（40.4 / 32.8）紧随其后。
  - **1M / 2M 大池全面反转**：随着候选池扩大，稠密向量检索的衰减速度明显快于稀疏词法检索（印证 Reimers & Gurevych, 2021），**`BM25` 在 1M（MAP 27.4 / NDCG 64.9）与 2M（22.5 / 60.8 / 26.9）上全面反超所有 TAEs**（仅 1M 的 R@30 上 `SciNCL` 31.9 略超 `BM25` 31.6）。
  - **相对 SciDocs 断崖式下跌**：例如 `SciBERT` 在 SciDocs Cite 上 MAP 为 48.3，在 200K–2M 池中暴跌至 **5.5 → 3.8**；`SPECTER` 也从 88.3 跌至 37.4 → 19.2，证实小规模随机负例评测严重失真。
- **学科级 19 学科评测结果（Table 2 & Appendix Table 7/8）**：
  - **`BM25` 跨学科综合第一**：19 学科平均 MAP **32.1**（NDCG **66.5** / R@30 **37.2**），显著领先 `SciNCL`（28.7 / 63.1 / 33.5）、`ASPIRE-BM`（28.2 / 62.9 / 32.4）、`ASPIRE-CS`（26.7）、`SPECTER`（26.0）与 `SciBERT`（4.8）。
  - **严重学科偏科现象**：BM25 在 19 个学科中的 **14 个**拿下 MAP 第一；神经模型仅在训练数据占比高的少数领域胜出（`SciNCL` 赢 CS 37.8、Med 52.4、Psy 34.1；`ASPIRE-BM` 赢 Bio 44.7），而在 History（32.8 vs 20.7）、Geology（32.1 vs 22.7）、Philosophy（25.0 vs 18.7）等人文/地学领域大幅落后 BM25。
- **MDCR 基准与分候选类型诊断（Table 3 & Table 4）**：
  - **MDCR 总榜（Table 3）**：`BM25` 再次以均分 **MAP 33.7 / R@5 28.5** 居首，高于 `ASPIRE-BM`（32.7 / 27.4）、`SciNCL`（32.6 / 27.3）、`ASPIRE-CS`（31.8 / 26.4）和 `SPECTER`（30.6 / 25.5）。
  - **6 类负候选难度排序（Table 4）**：`Random` 最易（均分 MAP **95.7**，神经模型均达 ~99.0）< `Most cited`（**90.8**）< `BM25`（61.8）< `SciNCL`（57.8）< `SPECTER`（57.0）< **`Graph` 最难（55.9）**。
  - **核心诊断发现**：
    1. `SciNCL` 在最难的 **`Graph`** 负例上表现最佳（MAP **58.1** / R@5 **47.3**），验证了其基于引文图嵌入采样的训练优势。
    2. **词法与神经错误高度互补**：`BM25` 负例对 BM25 自身最难（52.2）但神经模型表现很好（66–68）；反过来 `SPECTER`/`SciNCL` 负例对神经模型最难，但 `BM25` 在其上高达 **68.8 / 68.0**，说明稀疏匹配与稠密语义匹配犯的是截然不同的错误。
    3. **训练负采样质量的非对称印证**：`SciNCL` 在 `SPECTER` 难负例上领先 SPECTER 超 10 分（61.2 vs 51.1），而 `SPECTER` 在 `SciNCL` 难负例上仅领先 3.7 分（57.8 vs 54.1）。
- **局限性（§5）**：MDCR 以引用关系作为相关性代理信号，缺少专家人工标注；仅评测了双塔 Bi-Encoder 与 TS-ASPIRE，未包含 Cross-Encoder 与 OT-ASPIRE；受限于 S2ORC 仅提供发表年份，同年发表的后续论文仍可能少量混入候选池。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：串联起 **SPECTER / SciNCL / ASPIRE（2020–2022）** 与 **SPECTER2 / SciRepEval（2023）** 的关键转折文献！正是这篇 SDP 2022 实证论文用“BM25 吊打多学科神经编码器”的震撼发现，直接推动了 AI2 在 SPECTER2 中将预训练语料扩展 10 倍至 23 个学科（6.2M 三元组）并把 MDCR 纳入核心评测。
- **可借鉴之处**：
  1. **评测设计方法论**：不要只用小池随机负例（如 SciDocs 的 25 个随机负例，Random 负例上各模型早已 99.0 饱和）；构造包含**多模型难负例（低 Jaccard 互补采样）+ 图近邻难负例 + 领域高被引 + 随机基线**的分层候选池，既省算力又能精准诊断模型短板。
  2. **混合检索（Hybrid Retrieval）的强有力论据**：Table 4 清晰展示了 BM25 与神经编码器（SPECTER/SciNCL/ASPIRE）在各自难负例上的极强互补性，为毕业论文中结合“稀疏词法检索（BM25/SPLADE）+ 稠密神经检索”提供了极具说服力的实证支撑。
- **批判性思考与可改进点**：
  1. **ASPIRE 潜在数据泄露与实现细节**：作者坦承因 ASPIRE 训练集当时未公开而未对其去重（导致 ASPIRE 在 MDCR 上可能偏乐观）；且作者对 ASPIRE 采用了“各层 token 平均池化”，与原论文仅用末层做句内 Mean-Pooling 略有出入。
  2. **仅以引用作为代理标签的“假负例”问题**：MDCR 的 `Graph` 负例和 `SPECTER/SciNCL` Top-200 负例中，必然包含大量与查询论文高度相关但作者因篇幅或不知情未引用的文献，未来引入专家标注或 LLM-as-a-Judge 细粒度相关性标注可进一步提升基准信度。
