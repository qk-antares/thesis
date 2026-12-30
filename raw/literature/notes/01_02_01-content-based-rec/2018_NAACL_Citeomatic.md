# Content-Based Citation Recommendation

> **中文译名**：基于内容的引文推荐
> **作者与机构**：Chandra Bhagavatula (Allen Institute for AI), Sergey Feldman (Data Cowboys, work done while on contract with AI2), Russell Power (Independent Researcher, work done while at AI2), Waleed Ammar (Allen Institute for AI)
> **发表会议 / 年份**：NAACL-HLT 2018 (Proceedings of NAACL-HLT 2018, pp. 238–251)
> **研究标签**：`Citation Recommendation` `Content-Based Retrieval` `Neural Reranking` `Triplet Loss` `Scholarly NLP`
> **代码 / 项目主页**：代码 [https://github.com/allenai/citeomatic](https://github.com/allenai/citeomatic) ｜ 在线系统 [http://labs.semanticscholar.org/citeomatic/](http://labs.semanticscholar.org/citeomatic/) ｜ 数据集 [http://labs.semanticscholar.org/corpus/](http://labs.semanticscholar.org/corpus/)
> **一句话总结（TL;DR）**：本文针对传统引文推荐系统强依赖元数据、难以扩展且无法处理新发表论文的痛点，提出了仅依赖标题与摘要文本的两阶段神经引文推荐框架 Citeomatic（`NNSelect` 候选召回 + `NNRank` 判别式重排），在不依赖元数据的前提下在 DBLP 与 PubMed 上实现 F1@20 相对提升超 18%、MRR 相对提升超 22%，并发布了包含约 700 万篇论文的大规模基准数据集 `OpenCorpus`。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 随着科学文献数量呈爆发式增长，研究者开展全面、高质量的文献综述变得愈发困难。
- 引文推荐（Citation Recommendation）旨在为给定查询文档（如正在撰写的论文草稿）推荐最可能应引用的已发表文献。该领域通常分为**局部引文推荐（Local）**（给定局部上下文句子及引用占位符）和**全局引文推荐（Global）**（给定整篇文档推荐参考文献），本文聚焦于**全局引文推荐**任务。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：强依赖元数据且引入自引偏置**：既有方法高度依赖查询文档的元数据，如作者、发表会议/期刊（venue）、关键词（Ren et al., 2014; Yu et al., 2012）或作者提供的种子引文列表（McNee et al., 2002; Liu et al., 2015; Jia & Saule, 2017）。然而在双盲评审（peer review）或研究早期阶段，这些元数据往往缺失；此外，本文实证发现使用作者等元数据会导致模型显著偏向**自引（self-citation）**，降低实际文献调研价值。
- **痛点 2：图模型计算复杂度高、难以扩展**：基于异构信息网络的图方法（如 ClusCite）训练复杂度与“词-作者-会议”图的边数呈立方关系（$O(|E|^3)$），在百万级语料库上几乎不可行。
- **痛点 3：直推式（Transductive）建模导致新论文冷启动困难**：许多先前算法为训练集每篇论文学习独立显式表示，或要求候选论文至少已有 1 条入链引用，导致新发表的论文无法直接纳入候选库，必须重新训练模型。
- **痛点 4：现有评测基准过度裁剪且复现性不足**：如 Beel et al. (2016) 所指出，DBLP 平均每篇仅 5 条引用，但既有评测过滤掉了少于 10 条引用的测试论文，导致测试集严重失真，且缺少完整超参数与代码以供复现。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：将全局引文推荐形式化为排序问题（Ranking Problem）——给定查询文档 $d_q$（在核心设定下仅含标题与摘要文本）与大规模已发表文献语料库 $\mathcal{D}$，如何高效地对语料库文档排序，使 $d_q$ 应当引用的真实文献排在前面，并能免重训地纳入新发表文献？
- **主要贡献**：
  1. 提出仅基于文本内容的两阶段神经引文推荐方法（`NNSelect` + `NNRank`），在查询文档元数据缺失时依然稳健，且新文献仅需前向编码即可实时入库。
  2. 在不使用任何元数据的情况下，在 DBLP 和 PubMed 上大幅刷新 SOTA（F1@20 相对提升 >18%，MRR 相对提升 >22%），并定量揭示元数据会引发自引偏置。
  3. 构建并开源包含约 700 万篇论文（实际 690 万篇）的新数据集 `OpenCorpus`，提供更贴近真实场景的大规模评测基准。
  4. 开源完整实现与超参数配置（Citeomatic），并上线可扩展的在线文献推荐门户。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - **纯内容模式（核心设定）**：输入为查询文档 $d_q$ 与候选文档 $d_i$ 的文本字段——**标题（`title`）**和**摘要（`abstract`）**，均表示为词袋集合（bag-of-words），如 $d[\text{title}] = \{\text{`content-based'}, \text{`citation'}, \text{`recommendation'}\}$。
  - **元数据增强模式（`+ metadata`，仅用于第二阶段 `NNRank`）**：额外输入文档的离散/分类元数据字段——**作者（`authors`）**、**发表会议/期刊（`venue`）**、**关键词短语（`keyphrases`）**，以及数值特征——候选文档在语料库中的对数入链被引次数 $\log(d_i[\text{in-citations}])$。
- **输入构造与预处理**：
  - **词表与长度截断**：标题/摘要共享 200,000 词表；单篇最大标题长度 50 词，最大摘要长度 500 词；每篇最多保留 8 位作者与 20 个关键词短语。
  - **训练三元组构造**：从训练语料构造三元组 $\langle d_q, d^+, d^- \rangle \in \mathcal{T}$（每篇查询文档采样 6 个三元组），其中 $d^+$ 为 $d_q$ 真实引用的正样本，$d^-$ 为三类互补的负样本：
    1. **随机负样本（Random）**：未被 $d_q$ 引用的任意论文（提供简单负样本）。
    2. **负最近邻（Negative Nearest Neighbors）**：嵌入空间中与 $d_q$ 相近但未被其引用的论文（难负样本）。具体筛选启发式（Appendix C）：计算 $d_q$ 与所有真实引用论文（标题+摘要拼接）的文本 Jaccard 相似度，取其第 5 百分位数（bottom 5th percentile）作为阈值；每轮 epoch 结束后重建 Annoy 索引，仅保留 Jaccard 相似度低于该阈值的近邻，确保选出“语义嵌入误判相近但文本实际不相似”的样本。
    3. **引文的引文（Citation-of-citation）**：被正样本 $d^+$ 引用但未被 $d_q$ 直接引用的论文（基于“若相关则作者应已直接引用”的假设）。

### 2.2 整体处理流程（Overall Pipeline）
为兼顾百万级语料库上的计算效率与排序精度，Citeomatic 采用**“阶段一快速召回（`NNSelect`）+ 阶段二特征丰富的精细重排（`NNRank`）”**两阶段架构。离线阶段一次性将全库文档投影到稠密向量空间并构建近似最近邻索引；在线推理时先检索少量候选及其出链引文，再由判别式神经网络逐对打分输出 Top-$N$ 推荐。

```mermaid
flowchart LR
    A["输入: 查询文档 dq (标题+摘要)"] --> B["阶段一 NNSelect: 文档编码器计算 edq"]
    C["语料库文档 d1..dn (离线预编码 + Annoy 索引)"] --> D["近似最近邻检索: Top-K 近邻 + 近邻的出链引用"]
    B --> D
    D --> E["候选文档池 di 与相似度 NNSelect(dq, di)"]
    E --> F["阶段二 NNRank: 字段余弦相似度 + 词交集权重 + 数值特征"]
    F --> G["3层前馈网络 (ELU -> ELU -> Sigmoid)"]
    G --> H["输出: 按引用概率 s(dq, di) 降序排列的 Top-N 推荐"]
```

1. **阶段一：候选选择（`NNSelect`）**
   - **字段编码（幅度-方向分解表示）**：受 Weight Normalization（Salimans & Kingma, 2016）启发，对词表中的每个词 $t$ 学习一个稠密方向向量 $\mathbf{w}_t^{\text{dir}}$ 和一个标量幅度 $w_t^{\text{mag}}$，将各文本字段聚合为特征向量（Eq. 1）：
     $$\mathbf{f}_{d[\text{field}]} = \sum_{t \in d[\text{field}]} w_t^{\text{mag}} \frac{\mathbf{w}_t^{\text{dir}}}{\|\mathbf{w}_t^{\text{dir}}\|_2}$$
   - **文档嵌入**：将标题与摘要特征向量分别 L2 归一化后加权求和，得到文档嵌入 $\mathbf{e}_d$：
     $$\mathbf{e}_d = \lambda^{\text{title}} \frac{\mathbf{f}_{d[\text{title}]}}{\|\mathbf{f}_{d[\text{title}]}\|_2} + \lambda^{\text{abstract}} \frac{\mathbf{f}_{d[\text{abstract}]}}{\|\mathbf{f}_{d[\text{abstract}]}\|_2}$$
     （作者尝试过 RNN/CNN 编码器，但速度显著变慢且 F1@20 与 MRR 无明显提升，因而采用加权词袋架构。）
   - **近似最近邻召回与扩展**：利用 Annoy（100 棵随机超平面二叉树，余弦距离，$O(\log n)$ 复杂度）检索 $d_q$ 的 $K$ 个最近邻，并参考 Strohman et al. (2007) 将这 $K$ 个最近邻的**出链引用（outgoing citations）**一并加入候选池；同时输出第一阶段余弦相似度 $\text{NNSelect}(d_q, d_i) = \text{cos-sim}(\mathbf{e}_{d_q}, \mathbf{e}_{d_i})$。
2. **阶段二：候选重排（`NNRank`）**
   - **多维交互特征构造**：对每个候选对 $(d_q, d_i)$ 构造拼接特征向量 $\mathbf{h}$：
     - **字段余弦相似度**：$g_{\text{field}} = \text{cos-sim}(\mathbf{f}_{d_q[\text{field}]}, \mathbf{f}_{d_i[\text{field}]})$，包含 `title`、`abstract`（纯内容模式）以及可选的 `authors`、`venue`、`keyphrases`（元数据模式）。
     - **词交集特征（Intersection Features）**：提取 $d_q$ 与 $d_i$ 在标题、摘要中共现的词集合，分别对其可学习标量权重求和：$\sum_{t \in \cap_{\text{title}}} w_t^{\cap}$ 和 $\sum_{t \in \cap_{\text{abstract}}} w_t^{\cap}$。
     - **数值特征**：第一阶段嵌入余弦相似度 $\text{cos-sim}(\mathbf{e}_{d_q}, \mathbf{e}_{d_i})$ 与候选论文对数入链被引次数 $\log(d_i[\text{in-citations}])$。
   - **判别式打分网络（Eq. 3）**：将 $\mathbf{h}$ 送入 3 层前馈神经网络（2 层带 ELU 激活的全连接层 + 1 层 Sigmoid 输出层），得到引用概率估计：
     $$s(d_q, d_i) = \text{FeedForward}(\mathbf{h})$$
   - **参数共享机制**：在 DBLP/PubMed 及 OpenCorpus 的 `NNSelect` 中采用孪生嵌入（Siamese embeddings，查询与候选共享词嵌入权重）；而在数据量更大的 OpenCorpus 上训练 `NNRank` 时，使用非孪生嵌入（non-Siamese）效果更优。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - `NNSelect`：预测文档对 $(d_q, d_i)$ 在文档嵌入空间中的余弦相似度 $s(d_q, d_i) = \text{cos-sim}(\mathbf{e}_{d_q}, \mathbf{e}_{d_i})$，使真实引用对靠近、非引用对远离。
  - `NNRank`：通过 Sigmoid 输出层预测候选文档 $d_i$ 应被查询文档 $d_q$ 引用的概率 $s(d_q, d_i) \in (0, 1)$。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 两阶段分别独立训练，均采用带可变间隔与高被引提升项的**逐样本三元组间隔损失（Triplet Loss）**（正文 Eq. 2 简化版；完整版见 Appendix B）：
    $$\text{loss} = \max\Big(\gamma \alpha(d^-) + s(d_q, d^-) + B(d^-) - s(d_q, d^+) - B(d^+),\ 0\Big)$$
  - **可变间隔 $\gamma \alpha(d^-)$**：$\gamma$ 为超参数 `margin multiplier`；$\alpha(d^-)$ 按负样本难度区分：随机负样本 $0.3$、负最近邻 $0.2$、引文的引文 $0.1$。
  - **高被引提升函数（Boosting Function）**：
    $$B(d) = \frac{\sigma\!\left(\frac{d[\text{in-citations}]}{100}\right)}{50}$$
    其中 $\sigma$ 为 Sigmoid 函数，使模型在排序时轻微偏好被引次数更高的文献。
- **推理阶段输出方式（Inference）**：
  - 语料库全部已发表论文仅需离线前向编码一次并构建 Annoy 索引（新论文直接编码即可加入候选集，无需重新训练）。
  - 推理时输入查询文档 $d_q$，经 `NNSelect` 召回 $K$ 个最近邻及其出链引用作为候选池，再经 `NNRank` 逐对预测 $s(d_q, d_i)$，按得分从高到低排序返回 Top-$N$ 推荐引文。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `DBLP` | 计算机科学（Ren et al., 2014） | 过滤后超 50K 篇论文，平均 5 条引用/篇 | 每篇含标题、摘要、发表会议/期刊（venue）、作者、自动提取的关键词短语（keyphrases），标签为语料库内被该文引用的文献列表 | 复现 Ren et al. (2014) 标准划分，过滤掉引用数少于 10 的论文（具体划分比例文中未明确说明） |
| `PubMed` | 生物医学（Ren et al., 2014） | 过滤后超 45K 篇论文，平均 17 条引用/篇 | 同 DBLP（标题、摘要、venue、作者、keyphrases 与语料库内引用列表） | 复现 Ren et al. (2014) 标准划分，过滤掉引用数少于 10 的论文（具体划分比例文中未明确说明） |
| `OpenCorpus` | 计算机科学与神经科学为主（本文新建，Semantic Scholar 团队构建） | 6.9M 篇文档（文中统称 700 万）、8.3M 独立作者、823,677 keyphrases、23,672 venues；平均入链 $7.4 \pm 38.1$，平均出链 $8.4 \pm 14.4$ | 因版权限制不含全文，含标题、摘要、年份、作者、venue、自动提取的 keyphrases（Stanford CoreNLP 名词短语+排序模型）及引用关系 | 按发表年份严格互斥划分，仅移除开发/测试集中的 0 引用论文：Train（1991–2014）5.5M 篇、Dev（2014–2015）689,000 篇、Test（2015–2016）20,000 篇 |

> 补充说明：OpenCorpus 的时间划分严格保证开发集与测试集中的任何论文发表年份均不早于训练集，且仅剔除 0 出链引用文档，避免了 DBLP/PubMed 过度裁剪（剔除 <10 引用的论文）导致的评测偏差。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `F1@20` | ↑ | 主指标。先对测试集每篇查询文档计算 Top-20 的精确率与召回率，再跨查询求平均得到语料级 `P@20` 与 `R@20`，最后计算二者的调和平均数 | 综合推荐准确性（查准与查全平衡） |
| `MRR` | ↑ | 主指标（Mean Reciprocal Rank）。每篇查询文档首个命中的真实引用排名的倒数在测试集上的平均值 | 头部排序质量（最相关引文靠前程度） |
| `P@10` / `P@20` | ↑ | 辅助指标（Table 10 / Table 4）。前 10 或前 20 条推荐中真实引用所占比例的查询级均值 | 精确率（Precision） |
| `R@20` | ↑ | 辅助指标（Table 10 / Table 4）。前 20 条推荐覆盖查询文档全部真实引用比例的查询级均值 | 召回率（Recall） |
| `Mean / Max Rank (Author Overlap)` | 偏高更佳（越低自引偏置越强） | Figure 4 指标。统计前 $k \in [1, 100]$ 条推荐中与查询文档至少共享一位作者的论文的平均排名与最大排名 | 自引偏置（Self-citation Bias） |
| `Time (ms)` | ↓ | Table 4 指标。`NNSelect` 在 OpenCorpus 1,000 篇验证文档上单次查询的平均检索耗时（毫秒） | 推理效率与可扩展性 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - `BM25`：经典信息检索基线（作者使用 Whoosh 对标题和摘要提取关键术语并调优查询实现 Okapi BM25）。
  - `L2-LR`（Yu et al., 2012）：基于异构图元路径线性特征的分类推荐方法（见 Appendix F Table 10）。
  - `ClusCite`（Ren et al., 2014）：在词-作者-会议异构网络上聚类的引文推荐方法，为 DBLP/PubMed 原 SOTA；因计算复杂度过高无法扩展到 OpenCorpus。
- **本文方法变体**：`NNSelect`（仅阶段一余弦相似度排序）、`NNSelect + NNRank`（纯内容两阶段）、`NNSelect + NNRank + metadata`（融合元数据两阶段）。
- **关键实验设置**：
  - Annoy 索引使用 100 棵树、余弦距离；DBLP/PubMed 上 $K=10$，OpenCorpus 上 $K=5$。
  - DBLP/PubMed 使用 Hyperopt 进行 75 轮超参搜索（每轮 5 epochs × 500K triplets），取前 10 组配置训练满 50 epochs；`NNSelect` 按 R@20 优化，`NNRank` 按 F1@20 优化；采用 TensorFlow `LazyAdamOptimizer`，batch size=256，报告 5 次独立试验的均值 ± 标准差。
  - OpenCorpus 采用手动调参，Keras `Nadam` 优化器，文本嵌入维度 75、元数据维度 25，总训练三元组分别为 2,500 万（`NNSelect`）与 1 亿（`NNRank`）；硬件环境文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2 & Table 10）**：
  - **DBLP**：`BM25`（F1@20 0.119 / MRR 0.425）、`ClusCite`（0.237 / 0.548） $\rightarrow$ 仅第一阶段 `NNSelect`（0.282 / 0.579）即超越 ClusCite；纯内容 `NNSelect + NNRank` 达 **0.302 / 0.672**（相比 ClusCite，F1@20 相对提升 27.4%，MRR 相对提升 22.6%）；`+ metadata` 达 **0.303 / 0.689**。
  - **PubMed**：`BM25`（0.209 / 0.574）、`ClusCite`（0.274 / 0.578） $\rightarrow$ `NNSelect`（0.309 / 0.699）；纯内容 `NNSelect + NNRank` 达 **0.325 / 0.754**（F1@20 相对提升 18.6%，MRR 相对提升 30.4%）；`+ metadata` 达 **0.329 / 0.771**。
  - **OpenCorpus**：`BM25`（0.058 / 0.218）、`ClusCite` 无法训练；`NNSelect`（0.109 / 0.221）；纯内容 `NNSelect + NNRank` 达 **0.126 / 0.330**，而 `+ metadata` 为 **0.125 / 0.330**——在大规模真实数据上，不加元数据甚至略优或持平。
- **消融实验（Table 3，PubMed，完整模型 F1@20=0.329，MRR=0.771）**：
  - **移除词交集特征（`without intersection`）**：F1@20 降至 0.296（$\Delta=0.033$），MRR 降至 0.653（$\Delta=0.118$），降幅最大，证明显式词汇重叠特征对神经重排极为关键。
  - **移除负最近邻样本（`without -ve NNs`）**：F1@20 降至 0.306（原文列 $\Delta=0.016$），MRR 降至 0.705（$\Delta=0.066$），说明在嵌入空间挖掘难负样本能有效迫使模型修正召回阶段错误。
  - **移除数值特征（`without numerical`，即 `NNSelect` 分数与入链被引数）**：F1@20 降至 0.314（原文列 $\Delta=0.008$），MRR 降至 0.735（$\Delta=0.036$），说明将人工工程特征喂给神经网络仍能带来稳定收益。
- **效率、稳健性与自引偏置分析**：
  - **检索效率与近邻数 $K$（Table 4，OpenCorpus）**：$K=5$ 时 `R@20`（0.142）与 `P@20`（0.080）同时最优，单次召回仅需 **144 ms**；$K$ 增至 50 时耗时升至 362 ms 且精度骤降（R@20=0.081，P@20=0.040）。
  - **跨期刊稳健性（Figure 3）**：在 PubMed 论文数前 10 的期刊上，`NNRank` 的 F1@20 稳定在 0.30–0.37 之间。
  - **自引偏置（Figure 4，OpenCorpus）**：在 $k=1 \dots 100$ 范围内，`NNRank + metadata` 对与查询文档共享作者的论文给出的平均排名与最大排名始终显著低于无元数据模型，验证了元数据虽能小幅推高离线指标，但会诱发不理想的自引偏好。
  - **局限性**：模型仅使用标题与摘要（受限于版权未用全文），且词袋表示忽略语序与深层语境；此外，若新论文跨出训练集所在学科领域，纯内容嵌入的泛化能力会受限。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：适合置于“相关工作（Related Work）— 全局引文推荐 / 神经检索与重排”小节，作为早期将“双塔/嵌入召回 + 神经重排”两阶段范式引入学术引文推荐的代表性基线（Semantic Scholar Citeomatic）。
- **可借鉴之处**：
  1. **评测视角**：本文专门设计了**自引偏置分析**（Author Overlap Rank）以及**按时间严格切分、不过度裁剪**的 OpenCorpus 基准，提醒我们在评估学术推荐/检索系统时不能唯离线 F1/MRR 论，还应关注防泄露（时间切分）与推荐实用性（去自引偏置）。
  2. **难负样本挖掘策略**：利用文本 Jaccard 相似度第 5 百分位数过滤“嵌入相近但文本确实无关”的 Annoy 近邻，是避免假负例（false negatives）干扰对比/三元组学习的实用技巧。
  3. **显式交互特征的价值**：消融实验表明，在稠密向量相似度之外加入词交集权重和与被引次数等显式信号能带来大幅增益，这与现代混合检索（Dense + Lexical/BM25 + Graph/Popularity）的思想一脉相承。
- **批判性思考与可改进点**：
  1. **文本表征能力局限**：受限于 2018 年时代背景，本文仅采用无序加权词袋（并因当时 RNN/CNN 过慢而放弃序列编码），无法捕捉长距离语义与细粒度学术论证关系；可自然演进为基于科学领域预训练语言模型（如 SciBERT、SPECTER、SPECTER2）或大语言模型的稠密检索与交叉编码器（Cross-Encoder）重排。
  2. **仅用标题与摘要的信息瓶颈**：真实引用决策往往取决于方法细节、实验对比或具体论点（位于正文而非摘要），结合全文结构化信息或局部引用上下文（Local + Global 联合建模）是明确的改进方向。
  3. **高被引偏置函数 $B(d)$ 的潜在副作用**：损失函数中的 $B(d)$ 与 `NNRank` 中的 $\log(d_i[\text{in-citations}])$ 显式偏好高被引论文，虽然提升了离线指标，但可能加剧“马太效应”，不利于新发表论文（冷启动、低被引）的曝光。
