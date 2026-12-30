# SPECTER: Document-level Representation Learning using Citation-informed Transformers

> **中文译名**：SPECTER：基于引文信息 Transformer 的文档级表征学习
> **作者与机构**：Arman Cohan* (Allen Institute for AI), Sergey Feldman* (Allen Institute for AI), Iz Beltagy (Allen Institute for AI), Doug Downey (Allen Institute for AI), Daniel S. Weld (Allen Institute for AI; University of Washington)（*共同一作）
> **发表会议 / 年份**：ACL 2020 (Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pp. 2270–2282)
> **研究标签**：`Document Representation` `Citation-Informed Pretraining` `Transformer` `SciBERT` `SCIDOCS`
> **代码 / 项目主页**：模型与训练数据 [https://github.com/allenai/specter](https://github.com/allenai/specter) ｜ 评测基准 SCIDOCS [https://github.com/allenai/scidocs](https://github.com/allenai/scidocs)
> **一句话总结（TL;DR）**：本文提出面向科学文献的通用文档级表征模型 SPECTER，以 SciBERT 为底座、利用引文图作为跨文档弱监督信号并通过三元组间隔损失继续预训练，推理时仅需标题与摘要且免任务微调即可在新建的 7 任务综合基准 SCIDOCS 上取得 80.0 平均分（较最强基线 SGC 提升 3.1 分，线上推荐 A/B 测试点击率提升 46.5%）。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 以 BERT、SciBERT 为代表的预训练神经语言模型（LMs）在词级与句子级 NLP 任务上取得巨大成功，但将其扩展到**整篇科学文献的文档级表征（document-level embeddings）**仍探索不足。
- 另一方面，此前利用引文图等跨文档关系学习文档表征的工作（如 CANE、Citeomatic、图神经网络等）尚未有效结合现代预训练 Transformer 语言模型。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：开箱即用的预训练语言模型缺乏跨文档关联信号**：即便是专门在科学文献上预训练的 SciBERT，其掩码语言建模（MLM）目标仅关注文档内部（intra-document）局部上下文，忽略跨文档相关性（inter-document relatedness），因此直接输出的文档向量在主题分类、引文预测和推荐等文档级任务上表现很差。
- **痛点 2：图表示学习方法无法处理未被引用的新论文**：基于图卷积的模型（如 SGC）在训练与推理时都依赖引文图结构，面对刚发表、尚未获得引用的新论文无法直接生成有效嵌入。
- **痛点 3：现有科学文档表征评测基准过小且缺乏区分度**：既有基准任务单一、数据规模小，英文文档 AUC 已超 99%，难以衡量方法进步；此外，学术推荐研究长期缺乏公开的真实用户点击日志数据集。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：如何将引文图蕴含的跨文档关联信号融入预训练 Transformer 语言模型，学习**任务无关（task-independent）**、可在下游以**特征化（feature-based，无需任务微调）**方式即插即用的论文向量表征 $\mathbf{v}$，同时保证推理阶段完全不依赖引文信息？
- **主要贡献**：
  1. 提出 **SPECTER**（Scientific Paper Embeddings using Citation-informed TransformERs）：以 SciBERT 初始化，利用引文关系构造三元组间隔损失进行继续预训练；推理时仅需单篇论文的标题和摘要即可输出通用嵌入，天然支持未被引用的新论文。
  2. 构建并开源综合评测套件 **SCIDOCS**，覆盖文档分类、引文预测、用户行为预测与论文推荐 4 大类共 7 项任务（包含数万条匿名真实用户会话与点击信号），同时开源 SPECTER 训练语料（146K 查询论文 / 684K 三元组）、代码与预训练模型。
  3. 在 SCIDOCS 上全面超越文本、预训练 LM、引文嵌入与图卷积基线（平均分 80.0，领先次优 SGC 3.1 分），甚至超越在各下游任务及多任务上直接微调的 SciBERT；在线推荐 A/B 测试中将点击率提升 46.5%。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - 单篇论文 $\mathcal{P}$ 的输入仅为文本模态的**标题（`title`）与摘要（`abstract`）**，通过 WordPiece 分词后以 `[SEP]` 拼接，并在序列开头添加 `[CLS]` token：
    $$\text{input} = [\texttt{[CLS]},\ \text{WordPieces}(\text{title}),\ \texttt{[SEP]},\ \text{WordPieces}(\text{abstract})]$$
  - 作者在 §6 消融中实验了额外拼接作者（`authors`）和期刊/会议（`venue`），发现反而损害整体表现，且分别编码标题与摘要再融合不如直接拼接编码（Footnote 5），故最终仅采用“标题 + `[SEP]` + 摘要”单序列输入。
- **输入构造与预处理（训练三元组采样）**：
  - 预训练语料取自 Semantic Scholar 语料库子集：约 **146K** 篇查询论文（约 26.7M tokens）及其出链引用用于训练，另取 **32K** 篇论文用于验证。
  - 每篇查询论文 $\mathcal{P}^Q$ 最多构造 **5 个三元组** $\langle \mathcal{P}^Q, \mathcal{P}^+, \mathcal{P}^- \rangle$，最终形成约 **684K** 训练三元组与 **145K** 验证三元组：
    - **正样本 $\mathcal{P}^+$**：从 $\mathcal{P}^Q$ 直接引用的论文中采样。
    - **负样本 $\mathcal{P}^-$**（每篇查询论文配置 **2 个难负样本 + 3 个简单负样本**）：
      1. **简单负样本（Easy Negatives，3 个）**：从语料库中随机采样的未被 $\mathcal{P}^Q$ 引用的论文。
      2. **难负样本（Hard Negatives，2 个）**：引文的引文（citations of citations），即满足 $\mathcal{P}^1 \xrightarrow{\text{cite}} \mathcal{P}^2$ 且 $\mathcal{P}^2 \xrightarrow{\text{cite}} \mathcal{P}^3$，但 $\mathcal{P}^1 \not\xrightarrow{\text{cite}} \mathcal{P}^3$ 的论文 $\mathcal{P}^3$（语义有一定相关但相关度低于直接引用）。

### 2.2 整体处理流程（Overall Pipeline）
SPECTER 采用参数共享的 Siamese Transformer 架构。训练阶段将三元组 $(\mathcal{P}^Q, \mathcal{P}^+, \mathcal{P}^-)$ 的标题与摘要分别送入由 SciBERT 初始化的同一 Transformer，提取最终层 `[CLS]` 向量作为文档嵌入，并用 L2 距离三元组间隔损失优化全部参数；推理阶段仅需对单篇论文前向编码一次，输出冻结的通用文档向量直接用于各类下游任务。

```mermaid
flowchart LR
    A["输入三元组: 查询论文 PQ / 正样本 P+ / 负样本 P- (标题 + [SEP] + 摘要)"] --> B["共享 Transformer 编码器 (SciBERT 初始化)"]
    B --> C["提取最终层 [CLS] 向量: vQ, v+, v-"]
    C --> D["计算 L2 欧氏距离: d(PQ, P+) 与 d(PQ, P-)"]
    D --> E["训练目标: Triplet Margin Loss (m=1) 端到端更新全部参数"]
    F["推理输入: 单篇新论文 P (仅标题+摘要, 无需引文)"] --> G["SPECTER 前向编码输出冻结向量 v"]
    G --> H["下游即插即用: 线性SVM分类 / L2距离排序 / 推荐排序特征"]
```

1. **阶段一：Transformer 文档编码（Eq. 1）**
   - 将 `[CLS] + title + [SEP] + abstract` 输入多层 Transformer（基于 SciBERT 权重初始化，12 层结构，输出维度 768）。
   - 取最后一层 `[CLS]` token 对应的隐藏状态（pooled output）作为整篇论文的稠密向量表示（作者在 Appendix A Footnote 17 指出，取全部 token 均值效果略逊于 `[CLS]`）：
     $$\mathbf{v} = \text{Transformer}(\text{input})_{\texttt{[CLS]}}$$
2. **阶段二：引文感知三元组继续预训练（Eq. 2）**
   - 在训练批次中对三元组 $(\mathcal{P}^Q, \mathcal{P}^+, \mathcal{P}^-)$ 分别编码得到 $\mathbf{v}_Q, \mathbf{v}_+, \mathbf{v}_-$，以 L2 范数距离衡量文档间不相似度，通过三元组间隔损失拉近引用论文对、推远非引用论文对（特别是引文的引文难负样本）。
3. **阶段三：免微调的下游特征化推理**
   - 推理时仅输入目标论文的标题与摘要即可得到固定向量 $\mathbf{v}$，不对 SPECTER 做任何下游任务微调，直接以冻结特征方式接入分类、检索排序或推荐系统。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：输出单篇论文的稠密向量表征 $\mathbf{v} \in \mathbb{R}^{768}$，使具有引用关系的论文在欧氏空间中彼此接近，无引用关系的论文保持间隔。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 在 SciBERT 预训练基础上继续全参数预训练，采用**三元组间隔损失（Triplet Margin Loss，Eq. 2）**：
    $$\mathcal{L} = \max\Big\{\big(d(\mathcal{P}^Q, \mathcal{P}^+) - d(\mathcal{P}^Q, \mathcal{P}^-) + m\big),\ 0\Big\}$$
  - 距离函数采用 L2 范数距离：$d(\mathcal{P}^A, \mathcal{P}^B) = \|\mathbf{v}_A - \mathbf{v}_B\|_2$（Footnote 6 指出实验过归一化余弦距离等，表现均不如 L2 距离）；间隔超参数 $m = 1$。
- **推理阶段输出方式（Inference）**：
  - **文档分类（MAG / MeSH）**：将冻结的 $\mathbf{v}$ 作为唯一输入特征训练线性 SVM（验证集调超参 $C$）。
  - **引文预测与用户行为预测（Cite / Co-Cite / Co-View / Co-Read）**：**零额外可训练参数**，直接按查询与候选论文原始嵌入的 L2 距离升序排序。
  - **论文推荐（Recommendation）**：将 L2 归一化后的余弦距离与另外 9 个手工特征（标题/作者相似度、引用与参考文献重叠、发表日期等，共 10 个特征）共同输入前馈排序神经网络。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `SPECTER 预训练语料` | 多学科（Semantic Scholar 子集） | 约 146K 查询论文（~26.7M tokens）+ 32K 验证论文 $\rightarrow$ 684K 训练 / 145K 验证三元组 | 论文标题、摘要及出链引用；每篇查询论文构造最多 5 个三元组（1 正样本 + 2 引文的引文难负样本 + 3 随机负样本） | 独立划分 Train（146K 查询 / 684K 三元组）与 Val（32K 查询 / 145K 三元组） |
| `SCIDOCS: MeSH` | 生物医学（MeSH 词表） | 23K 篇医学论文 | 输入为论文标题与摘要；标签为 11 个顶层疾病类别之一（最大类 Neoplasms 占 23.3% / 5.4K，最小类 Hepatitis 占 1.7%） | 线性 SVM 监督分类，验证集调 $C$（具体 Train/Val/Test 比例文中未明确说明） |
| `SCIDOCS: MAG` | 多学科（Microsoft Academic Graph） | 25K 篇论文 | 输入为论文标题与摘要；标签为 19 个 MAG Level-1 顶层主题类别之一（各类别近似均匀分布） | 线性 SVM 监督分类，验证集调 $C$（具体 Train/Val/Test 比例文中未明确说明） |
| `SCIDOCS: Direct Citations` | 多学科（Semantic Scholar 留出集） | 约 30K 篇论文（含 1K 查询论文） | 每篇查询论文配最多 5 篇真实引用正样本与 25 篇随机未引用负样本，任务为基于原始嵌入 L2 距离排序 | 留出评测集（held-out），无额外训练参数 |
| `SCIDOCS: Co-Citations` | 多学科（Semantic Scholar 留出集） | 约 30K 篇论文（含 1K 查询论文） | 构造同 Direct Citations，正样本为与查询论文高频共引（co-cited）的最多 5 篇论文，负样本为 25 篇随机论文 | 留出评测集（held-out），无额外训练参数 |
| `SCIDOCS: Co-Views` | 多学科（大型学术搜索引擎匿名会话日志） | 约 30K 篇论文（含 1K 随机查询论文） | 每篇查询论文配最多 5 篇在同一浏览会话中高频共浏览（co-viewed）的论文与 25 篇随机论文 | 非训练/验证集留出评测，无额外训练参数 |
| `SCIDOCS: Co-Reads` | 多学科（大型学术搜索引擎匿名点击 PDF 日志） | 约 30K 篇论文（含 1K 随机查询论文） | 构造同 Co-Views，但正样本为用户点击查看 PDF（视为“阅读”）的高频共阅读论文 | 非训练/验证集留出评测，无额外训练参数 |
| `SCIDOCS: Recommendation` | 多学科（公开学术搜索引擎相似论文点击日志） | 22K 条用户点击事件 | 查询论文与候选相似论文列表及真实点击日志（结合 swap 实验计算的曝光倾向性得分 propensity scores） | 按时间划分为 Train（20K）、Val（1K）、Test（1K） |

> 补充说明：SCIDOCS 全部 7 个任务均使用冻结的文档嵌入作为特征，不针对任务微调语言模型；在 §6 的任务微调对比实验中，作者另行使用了 65K co-view、14K co-read 与 83K co-citation 查询论文对 SciBERT 进行有监督微调以作对照。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Macro F1` | ↑ | 用于 MAG 和 MeSH 分类任务，对各类别 F1 取宏平均 | 文档主题/疾病分类准确性 |
| `MAP` | ↑ | Mean Average Precision，用于 Cite、Co-Cite、Co-View、Co-Read 四个排序任务 | 排序整体精确度 |
| `nDCG` | ↑ | Normalized Discounted Cumulative Gain，用于上述四个排序任务 | 排序位置加权质量 |
| $\widehat{\text{nDCG}}$ / $\widehat{\text{P@1}}$ | ↑ | 倾向性加权（propensity-adjusted）的 nDCG 与 Precision@1：将每条测试样本得分除以被点击位置的倾向性得分，消除推荐列表位置曝光偏置 | 去偏离线推荐质量 |
| `Avg.` | ↑ | Table 1 最右列，对 SCIDOCS 全部 7 项任务共 12 个指标取算术平均 | 通用表征综合性能 |
| `Online CTR Lift` | ↑ | 生产环境在线 A/B 测试（4,113 次点击）中相对线上文本相似度基线的点击率相对提升 | 线上真实推荐效果 |
| `Homogeneity / Completeness` | ↑ | §6 对 t-SNE 2D 投影运行 DBSCAN 聚类后的同质性与完整性指标（Rosenberg & Hirschberg, 2007） | 嵌入空间主题聚类质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（共 9 个，见 Table 1 & Appendix A）**：
  - 静态/无监督文本嵌入：`Random`（25 维）、`Doc2vec`（300 维）、`Fasttext-sum`（在 3.1B 科学文献词料自训 300 维词向量加权和）、`SIF`（300 维，基于自训 Fasttext 去第一主成分）。
  - 预训练上下文语言模型：`ELMo`（768 维，3 层 LSTM 平均）、`SciBERT`（768 维，`[CLS]` 向量）、`Sent-BERT`（768 维，维基段落三元组微调版，分句编码求和归一化）。
  - 引文图/图学习模型：`Citeomatic`（75 维，NAACL 2018 引文三元组词袋嵌入）、`SGC`（300 维，以 SIF 为节点特征的简化图卷积，训练与测试均直接访问引文图）。
- **关键实验设置**：
  - 实现框架：AllenNLP；底座为 SciBERT 预训练权重，全参数继续训练 2 epochs。
  - 优化与超参：Adam 优化器，学习率 `2e-5`，Slanted Triangular 学习率调度（warmup cut fraction = 0.1），margin $m=1$。
  - 硬件与预算：单张 NVIDIA Titan V GPU（12GB 显存），物理 batch size = 4，经梯度累积达到有效 batch size = 32；每 epoch 训练耗时约 1–2 天。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 1）**：
  - **综合表现**：SPECTER 在 SCIDOCS 全部 7 项任务上的总平均分达 **80.0**，较最强基线 `SGC`（76.9）提升 **+3.1** 个绝对点，较 `Citeomatic`（76.0）提升 **+4.0**，较未引入引文目标的原生 `SciBERT`（59.6）暴涨 **+20.4** 分。
  - **文档分类（Macro F1）**：MAG 达 **82.0**（较最佳基线 Sent-BERT 80.5 提升 +1.5），MeSH 达 **86.4**（较最佳基线 Fasttext-sum 84.1 提升 +2.3）。
  - **用户行为预测**：Co-View 达 MAP **83.6**（注：正文 §5 写作 83.8，Table 1 为 83.6）/ nDCG **91.5**，Co-Read 达 MAP **84.5** / nDCG **92.4**，较次优基线 Citeomatic（MAP 81.1 / 80.5）提升显著。
  - **引文预测**：Co-Cite 全面夺冠（MAP **88.1** / nDCG **94.8**，超过 SGC 的 84.1 / 92.5 与 Citeomatic 的 84.4 / 92.8）；Direct Cite 达 MAP **88.3** / nDCG **94.9**，超越 Citeomatic（86.3 / 94.1），仅次于在推理期直接访问引文图的 SGC（91.6 / 96.2，但 SGC 无法编码未被引新论文）。
  - **论文推荐（离线与线上）**：离线 $\widehat{\text{nDCG}}$ **53.9**、$\widehat{\text{P@1}}$ **20.0** 均为最高；生产环境在线 A/B 测试（4,113 次点击）中，SPECTER 排序器将点击率较线上基线提升 **46.5%**。
- **消融实验（Table 2，完整 SPECTER Avg. = 80.0）**：
  - **移除摘要（`− abstract`）**：Avg. 骤降至 **68.1**（-11.9），说明仅靠标题远远不足以表征论文语义。
  - **加入作者（`+ author`）**：Avg. 大幅下降至 **67.3**（-12.7），作者推测原因是人名在语料中高度稀疏且 WordPiece 子词切分会把无关人名拆成共享子词，引入噪声关联。
  - **加入会议/期刊（`+ venue`）**：Avg. 微降至 **79.9**（仅分类 CLS 从 84.2 升至 84.5，且原始 publisher venue 未经归一化）。
  - **移除难负样本（`No hard negatives`）**：Avg. 降至 **78.4**（-1.6），四大类任务全线下滑，验证了“引文的引文”难负样本的有效性。
  - **改用通用领域 `BERT-Large` 初始化**：Avg. 降至 **77.5**（-2.5），说明科学领域预训练底座（SciBERT）带来明显增益。
- **对比任务微调与可视化分析**：
  - **超越任务微调（Table 3）**：无需任何任务微调的 SPECTER（Avg. **80.0**）全面超越在 co-view（76.0）、co-read（77.1）、co-citation（76.4）及三者多任务上直接微调的 SciBERT（最高 **78.0**）；且对 SPECTER 再做下游任务微调也未见额外提升（Footnote 15）。
  - **嵌入空间可视化（Figure 2）**：t-SNE 投影显示 SPECTER 的 MAG 主题聚类更紧凑且保留了跨学科邻近结构（工程/数学/计算机相近，商业/经济相近）；DBSCAN 聚类同质性与完整性分别为 **0.41 / 0.72**，明显优于原生 SciBERT 的 **0.19 / 0.63**。
- **作者指出的局限性（§7 & §8）**：仅使用标题与摘要而未利用全文（受限于全文开放获取与 Transformer 输入长度显存瓶颈）；仅使用了直接引用构建三元组，尚未结合共引、文献耦合等其他文献计量信号或出链引文输入。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为“科学文献表征学习 / 引文感知预训练语言模型”核心代表作写入第二章相关工作，并与前作 **Citeomatic（NAACL 2018）** 形成清晰的演进对照（同属 AI2 团队，从无序加权词袋 + 两阶段重排演进为 SciBERT Transformer 端到端通用文档嵌入）。
- **可借鉴之处**：
  1. **“训练用图、推理去图”的范式**：训练阶段借引文图注入全局跨文档结构知识，推理阶段仅依赖文本即可编码冷启动新论文，完美规避了 GNN 在线推理依赖图拓扑的痛点。
  2. **简洁有效的继续预训练设计**：不需要复杂的图神经网络融合层，仅用 `[CLS]` + L2 距离 Triplet Loss + “引文的引文”难负样本，就能把原生 SciBERT 的文档表征均分从 59.6 拉升到 80.0。
  3. **去偏推荐评测与多维度基准**：SCIDOCS 同时覆盖分类、引文、用户行为与去偏点击推荐（propensity-adjusted metrics），为科学文献表征评测提供了标准范式。
- **批判性思考与可改进点**：
  1. **单一通用嵌入与多任务适配瓶颈**：SPECTER 用同一个 768 维向量服务所有任务，但分类、检索、局部引文匹配等任务关注的语义粒度不同（这也是后续 **SPECTER2** 引入多任务适配器和格式特定 Adapter 的直接动因）。
  2. **长度与全文信息瓶颈**：512 token 截断使其只能看到标题和摘要，无法捕捉正文中的方法细节、实验对比与局部引用上下文（citation context）。
  3. **对比学习策略已可升级**：本文使用 2020 年早期的 Triplet Loss（L2 距离 + 固定 margin $m=1$，单卡 batch size 仅 4），在现代训练条件下替换为大 batch In-Batch Negatives + InfoNCE 对比损失及更强难负样本挖掘，通常能进一步显著提升检索与排序精度。
