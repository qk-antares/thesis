# Local Citation Recommendation with Hierarchical-Attention Text Encoder and SciBERT-based Reranking

> **中文译名**：基于层级注意力文本编码器与 SciBERT 重排器的局部引文推荐
> **作者与机构**：Nianlong Gu, Yingqiang Gao, Richard H.R. Hahnloser (Institute of Neuroinformatics, University of Zurich and ETH Zurich)
> **发表会议 / 年份**：arXiv:2112.01206v3 [cs.IR]（2022 年 3 月）
> **研究标签**：`Local Citation Recommendation` `Prefetching & Reranking` `Hierarchical Attention` `SciBERT` `Dataset`
> **PDF 原文备份**：[2022_arXiv_HAtten.pdf](../content-based-rec-pdf/2022_arXiv_HAtten.pdf)
> **代码 / 项目主页**：https://github.com/nianlonggu/Local-Citation-Recommendation
> **一句话总结（TL;DR）**：针对大规模局部引文推荐中的“速度-精度权衡”难题及以往仅用未微调 BM25/Oracle 假召回评估重排器的失真问题，本文提出两阶段检索重排系统：**阶段一**设计轻量级层级注意力双塔编码器 **HAtten**（段落编码器 + 文档编码器）利用 GPU 向量近邻搜索高速预取候选；**阶段二**利用在引用任务上三元组微调的 **SciBERT** 精排，在显著提升端到端 R@10 的同时将 `arXiv` 上的推荐总耗时降低 **90%**，并发布了含 320 万条局部上下文的大规模 `arXiv` 基准数据集。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 局部引文推荐（Local Citation Recommendation, LCR）旨在根据引用占位符周围的**局部上下文（local context）**以及引用论文自身的标题和摘要（**全局上下文 global context**），从百万级学术文献库中找出缺失的被引用论文。
- 面向百万级生产级文献库，直接用深度模型对全库论文逐一精排在时间上不可行，因此必须通过“**先快速预取（Prefetching）候选子集 $\rightarrow$ 再精细重排（Reranking）**”的两阶段“望远镜（telescope）”架构平衡速度与精度。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（图方法不可扩展、传统预取慢且弱）**：图神经网络方法（如 `BERT-GCN`）计算代价昂贵，仅能在数千篇论文的小库上运行；此前两阶段工作普遍采用未经微调的 `TF-IDF` 或 `BM25` 做预取，不仅在百万级库上检索耗时高（BM25 在 arXiv 上单次查询高达 702 ms 且难以吃满 GPU 加速），且高层召回率受限。
- **痛点 2（“理想预取 Oracle-BM25”导致评估失真）**：以往研究（如 DualEnh 等）在评测重排模型时，如果 BM25 没有召回真值文献就手动把真值加入候选集（强制候选召回率为 $1$），这种现实中不存在的“理想预取器”高估了系统性能，掩盖了预取模块的重要性。
- **痛点 3（高质量大规模最新基准匮乏）**：`ACL-200` 和 `FullTextPeerRead` 规模仅数千篇论文；`RefSeer` 截至 2014 年已过时；`unarXive` 缺乏结构化解析（摘要未分离且上下文仅取单句，信息不足）。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：在百万级学术论文数据库上，如何设计一个端到端可评测的“高召回高速预取器 + 高精度跨编码器重排器”两阶段局部引文推荐流水线，在真实无 Oracle 的情况下实现最优的**速度-精度权衡（Speed-Accuracy Tradeoff）**？
- **主要贡献**：
  1. **提出两阶段检索重排系统（HAtten + SciBERT）**：预取端设计内存高效的双层层级注意力编码器 `HAtten`（由 Paragraph Encoder 和 Document Encoder 组成），重排端微调 `SciBERT` 对少数候选做细粒度交叉交互。
  2. **揭示真实的端到端速度-精度权衡**：抛弃不真实的 Oracle 预取假设，评测完整流水线在不同重排候选数 $K_r$ 下的表现，证明高召回的 `HAtten` 可让重排器只重排 `200~500` 篇即达到 `BM25` 重排 `2000` 篇的精度，总延迟锐减 90%。
  3. **开源代码与大规模 `arXiv` 数据集**：从 `S2ORC` 抽取 `1,661,201` 篇 arXiv 论文（1991–2020），构建含 `3,205,210` 条局部上下文、附带引用与被引用论文标题摘要的新基准并公开全部代码与数据。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：两阶段均以纯文本序列为输入，但组织方式截然不同：
  - **阶段一（HAtten 预取器，双塔孪生表示架构）**：
    - **Query 端（3 个字段/段落）**：`[local context, citing title, citing abstract]`；其中 `local context` 为引用标记（替换为 `CIT`）周围 200 字符的上下文窗口；
    - **Candidate 端（2 个字段/段落）**：`[candidate title, candidate abstract]`；
    - 词级输入采用冻结的 **200 维预训练 GloVe 词向量**。
  - **阶段二（SciBERT 重排器，交叉编码架构）**：
    - 将 Query 与每个预取出的候选拼接为单一序列：`[CLS] Sentence A [SEP] Sentence B`，其中 `Sentence A = citing title + citing abstract + local context`，`Sentence B = candidate title + candidate abstract`。

### 2.2 整体处理流程（Overall Pipeline）
系统采用“**离线建库 + 在线快召回 + 交叉精排**”的两阶段架构：离线阶段利用 `HAtten` 双塔为数据库所有论文预计算固定维度文档嵌入建立索引；在线收到 Query 后，首先由 `HAtten` 编码 Query 向量并在 GPU 上做最近邻余弦相似度搜索，快速召回 Top-$K_r$ 候选论文；随后将这些候选逐一与 Query 拼接送入微调后的 `SciBERT` 重排器打分，输出最终排序列表。

```mermaid
flowchart LR
    A["阶段一: 离线建库<br/>候选论文 Title + Abstract"] --> B["HAtten 双塔编码器<br/>Paragraph Encoder → Document Encoder"]
    B --> C["预计算文档嵌入索引<br/>(全库向量矩阵)"]
    D["在线输入 Query<br/>Local Context + Title + Abstract"] --> E["HAtten Query 编码<br/>输出查询向量 e_q"]
    E --> F["GPU 暴力余弦近邻搜索<br/>(Cosine Similarity)"]
    C --> F
    F -->|"召回 Top-K_r 候选论文"| G["阶段二: 序列拼接<br/>[CLS] Query [SEP] Candidate Title+Abstract"]
    G --> H["微调 SciBERT + 线性 FFN + Sigmoid<br/>输出相关性分数 s ∈ [0,1]"]
    H --> I["按分数降序重排<br/>输出最终 Top-K 推荐列表"]
```

1. **阶段一：HAtten 层级注意力预取器（Prefetching Model）**
   - **Paragraph Encoder（段落级编码器，Fig. 2a）**：针对每个字段（段落 $p_i = [w_1, \dots, w_{n_i}]$），先经冻结 `GloVe (200d)` + `Positional Encoding` 送入单层 `Transformer Encoder Layer` 得到词元隐状态 $x_k \in \mathbb{R}^d$；随后通过带可训练权重的多头注意力池化层（`Multi-Head Pooling`）聚合为固定维度段落向量：
     $$v_k^j = \text{Linear}_v^j(x_k) \in \mathbb{R}^{d/n_{\text{head}}}, \quad a_k^j = \text{Linear}_a^j(x_k) \in \mathbb{R}, \quad \hat{a}_k^j = \frac{\exp a_k^j}{\sum_{m=1}^{n_{\text{token}}} \exp a_m^j}$$
     $$\hat{v}^j = \sum_{m=1}^{n_{\text{token}}} \hat{a}_m^j v_m^j, \quad e_p = \text{Linear}_p\big(\text{ReLU}(\text{Concat}(\hat{v}^1, \dots, \hat{v}^{n_{\text{head}}}))\big)$$
     *(注：原文公式后正文中加权求和上标印刷作 $n_{\text{par}}$，按语义实为段落内词元数 $n_{\text{token}}$。)*
   - **Document Encoder（文档级编码器，Fig. 2b）**：为区分不同字段来源，引入可学习的**段落类型嵌入矩阵（Type Embedding Matrix）**，分别对应 `title`、`abstract` 和 `local context` 三类字段，将其加到对应的段落向量 $e_{p_i}$ 上；再经一层同结构的 `Transformer Encoder Layer + Multi-Head Pooling`，最终聚合出统一的文档/查询向量 $e_d$（或 $e_q$）。
   - **近邻检索**：利用 GPU 暴力计算 $e_q$ 与全库预计算 $e_d$ 的余弦相似度，选出 Top-$K$ 候选论文。
2. **阶段二：SciBERT 重排器（Reranking Model，Fig. 3）**
   - 将 Query 与每篇预取候选拼接为 `[CLS] Sentence A [SEP] Sentence B`，经由 `SciBERT` 充分交互编码后，取 `[CLS]` 向量输入单层线性 `FFN + Sigmoid` 输出精确匹配得分 $s \in [0, 1]$。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **HAtten 预取器**：输出 Query 与候选文档嵌入的余弦相似度 $s(q, d) = \cos(v_q, v_d)$，用于全库快速召回 Top-$K_r$ 候选。
  - **SciBERT 重排器**：输出每个 Query-Candidate 对的相关性概率得分 $s(q, d) \in [0, 1]$，按得分降序得到最终推荐序列。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 两阶段均使用相同的 **Triplet Loss（三元组间隔损失，公式 3）** 进行优化（margin $m = 0.1$）：
    $$\mathcal{L} = \max\big[s(q, d_-) - s(q, d_+) + m, \; 0\big]$$
  - **HAtten 的正负样本在线挖掘策略（Section 4.3）**：
    - *难负例挖掘（Negative Mining）*：每隔 $N_{\text{iter}}=5000$ 步刷新检查点，从当前检查点预取的 Top-$K_n$（$K_n=100$）非引用候选中随机采样作为难负样本（每个 mini-batch 含 64 个 query，每个 query 配 1 个真值引用、4 个 Top-100 难负例、1 个全库随机采样负例）；
    - *正例扩展挖掘（Positive Mining）*：在预取出的高词重叠（如 Jaccard 相似度高）的非引用论文中也抽取作为正例，与全库随机采样负例配对训练，防止全库单一正例梯度稀疏。
  - **SciBERT 的三元组构造**：由于只需在预取结果内精排，直接以真实引用为正例，从 Top-$K_r$（$K_r=2000$）预取非引用候选中随机采样 62 个作为负例（每个 mini-batch 含 1 个 query、1 个正例、62 个负例）。
- **推理阶段输出方式（Inference）**：
  - 全库文档嵌入离线算好常驻显存/内存；在线查询先经 `HAtten` 算 $e_q$ 做暴力余弦最近邻检索出 Top-$K_r$ 候选，再送入 `SciBERT` 逐对打分排序输出 Top-$K$。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `ACL-200` | 计算语言学（ACL 论文，2009–2015） | 49,356 条局部上下文 / 19,776 篇论文 | 局部上下文（`CIT` 周围 200 字符，边界处可能截断单词）+ 引用论文标题/摘要；标注为对应的被引用论文（含标题/摘要） | Train: 30,390 / Val: 9,381 / Test: 9,585 |
| `FullTextPeerRead` | 人工智能（PeerRead 扩展，2007–2017） | 16,669 条局部上下文 / 4,837 篇论文 | 同上（局部上下文 + 引用/被引用论文标题与摘要） | Train: 9,363 / Val: 492 / Test: 6,814 |
| `RefSeer` | 多工程学科（–2014） | 3,773,086 条局部上下文 / 624,957 篇论文 | 同上（局部上下文 + 引用/被引用论文标题与摘要） | Train: 3,521,582 / Val: 124,911 / Test: 126,593 |
| `arXiv`（本文构建） | 多学科 arXiv（源自 S2ORC，1991–2020） | **3,205,210** 条局部上下文 / **1,661,201** 篇论文 | 从 S2ORC 筛选有标题/摘要与全文的 arXiv 论文；当被引用论文也在 arXiv 库中时，将 `[#]`/`XXX et al.` 替换为 `CIT` 并取周围 200 字符；附引用与被引用论文完整标题和摘要 | 按时间严格切分：Train: 2,988,030（1991–2019）/ Val: 112,779（2020.01–02）/ Test: 104,401（2020.03–04） |

> 补充说明：在 Section 6.3 端到端全流程评测中，由于计算资源限制，`RefSeer` 和 `arXiv` 测试集均取了 **10,000 条（10K）测试样本子集**进行评测。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Recall@K` (`R@K`) | ↑ | 真实被引用论文出现在 Top-$K$ 推荐列表中的百分比（在所有测试查询上平均；预取阶段测 $K \in \{10, 100, 200, 500, 1000, 2000\}$，重排/端到端测 $K=10$） | 召回覆盖能力与最终推荐命中率 |
| `MRR` | ↑ | 平均倒数排名，衡量真实被引用论文在推荐排序中排名倒数的均值 | 首位/靠前排序精确度 |
| `avg. prefetch time (ms)` | ↓ | 预取阶段处理单次查询检索全库所需的平均耗时（毫秒） | 召回阶段计算效率 |
| `avg. reranking time (s)` | ↓ | 重排阶段对 Top-$K_r$ 候选打分所需的平均耗时（秒） | 精排阶段计算效率 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **预取阶段基线（Table 2）**：`BM25`（Okapi BM25, $k=1.2, b=0.75$）、`Sent2vec`（600 维，维基百科预训练词平均）、`NNSelect`（可训练词权重平均）。
- **重排阶段基线（Table 3）**：`NCN`（编码器-解码器神经引文网络）、`DualCon` 与 `DualEnh`（语义+文献计量特征）、`BERT-GCN`（仅测于 FullTextPeerRead）、通用语料 `BERT Reranker`。
- **端到端流水线对比（Table 4）**：`BM25 + SciBERT_BM25` vs. `HAtten + SciBERT_HAtten`（各自在对应预取结果上微调重排器，不作弊加回漏检真值）。
- **关键实验设置**：
  - 优化器：Adam（$\beta_1=0.9, \beta_2=0.999$）；HAtten `lr=1e-4, wd=1e-5`；SciBERT `lr=1e-5, wd=1e-2`；Triplet margin `m=0.1`；
  - 硬件环境：8 张 NVIDIA GeForce RTX 2080 Ti (11GB) 训练，2 张 Quadro RTX 8000 测试。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **纯预取阶段结果（Table 2）**：
  - `HAtten` 在大规模数据集上实现**精度与速度双杀**：在 `RefSeer` 上 `R@100` 达 `0.492*`（BM25 为 `0.398`）、`R@2000` 达 `0.864*`（BM25 为 `0.697`），且单次预取耗时从 BM25 的 `216.2 ms` 降至 **`6.2 ms`**；在 `arXiv` 上 `R@100` 达 `0.527*`（BM25 为 `0.451`）、`R@2000` 达 `0.871*`（BM25 为 `0.763`），耗时从 `702.2 ms` 锐降至 **`8.0 ms`**（提速近 90 倍）。
  - 在大 $K$ 值（200~2000）下，`HAtten` 相比所有基线的召回优势均超过 `0.1`，直接抬高了下游重排器的理论精度上限。
- **Oracle-BM25 重排阶段结果（Table 3）**：
  - `SciBERT Reranker` 在所有 4 个数据集上全面大幅刷新当时 SOTA（`ACL-200` R@10=`0.779*`/MRR=`0.531*`；`FullTextPeerRead` R@10=`0.773*`/MRR=`0.536*`；`RefSeer` R@10=`0.623*`/MRR=`0.380*`；`arXiv` R@10=`0.475*`/MRR=`0.278*`），并显著优于通用 `BERT Reranker`（科学语料预训练优势显著）。
- **真实端到端两阶段评测与速度-精度权衡（Table 4 & Fig. 4）**：
  - **重排耗时线性增长**：`SciBERT` 精排耗时与候选数 $K_r$ 呈严格线性关系（arXiv 上 $K_r=100, 200, 500, 1000, 2000$ 分别耗时 `0.7 s, 1.4 s, 3.4 s, 6.7 s, 13.4 s`）。
  - **端到端全面胜出且总耗时降 90%**：`HAtten + SciBERT` 在所有数据集和所有 $K_r$ 下均显著超越 `BM25 + SciBERT`（如 `ACL-200` $K_r=2000$ 时 `0.633*` vs `0.595`；`RefSeer` `0.454*` vs `0.383`；`arXiv` `0.439*` vs `0.391`）。在 `FullTextPeerRead` 上仅需重排 `100` 篇即超越重排全库 4.8k 篇的 `BERT-GCN`；在 `arXiv` 上达到同样 `R@10=0.39` 时，`BM25` 流水线需 `0.7 s + 13.4 s = 14.1 s`，而 `HAtten` 流水线仅需预取 `200` 篇（`8 ms + 1.4 s = 1.4 s`），**端到端推荐耗时减少 90%**。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：本文是**局部引文推荐“两阶段预取-重排（Prefetching-Reranking）”范式的奠基性代表作与核心强基线**（后续 `SymTax` 直接复用本文的 `HAtten` 作为 Prefetcher，而 `CiteBART` 则以本文在 `10K` 还是全量测试集上的表现为重点对比靶点）。
- **可借鉴之处**：
  1. **戳破“Oracle 预取”幻觉的端到端评测规范**：论文明确指出并实证了“如果上游召回漏掉真值就作弊补回候选”会严重高估精排器、掩盖召回重要性；在撰写毕业论文实验分析时，应像本文 Table 4 那样**端到端评估不同候选截断数 $K_r$ 下的速度-精度权衡曲线**。
  2. **在线正负样本挖掘策略**：面对百万级候选库“只有 1 个正例”的极端稀疏问题，结合 `Top-K` 难负例定期刷新（每 5000 步）与 Jaccard 高词重叠正例扩展的设计，对自训练双塔稠密检索器极具实用价值。
  3. **轻量化双层结构设计**：用冻结 GloVe + 单层 Transformer + 多头池化来构建分字段层级编码器，使得在 166 万篇论文全库上的实时召回仅耗时 `8 ms`，工程性价比极高。
- **批判性思考与可改进点**：
  1. **静态词向量 + 浅层单层 Transformer 的语义表征上限**：`HAtten` 预取器底层仍使用冻结的 200 维 `GloVe`（无法处理多义词与未登录前沿术语）且仅用 1 层 Transformer，与后来用对比学习微调 `Qwen3-Embedding-8B`（`CiteRAG`）相比，深层学术语义捕捉能力仍有提升空间。
  2. **纯文本暴力搜索未利用引文结构与分类信息**：预取和重排阶段完全忽略了引文网络的图结构关联以及学科分类层级（这正是后来 `SymTax` 在 `HAtten` 基础上增加 `Enricher` 与 `Taxonomy` 双曲重排并显著反超的原因）。
  3. **200 字符窗口的上下文残缺问题**：沿用了固定 200 字符窗口（会在边界处生硬截断单词），这一缺陷后来在 `SymTax` 的 `ArSyTa` 数据集中通过“引用句前后各取完整一句”得到改进。
