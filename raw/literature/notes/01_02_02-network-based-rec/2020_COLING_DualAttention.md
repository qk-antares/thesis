# Dual Attention Model for Citation Recommendation

> **中文译名**：用于引文推荐的双注意力模型（DACR）
> **作者与机构**：Yang Zhang, Qiang Ma（京都大学信息学研究科 / Graduate School of Informatics, Kyoto University）
> **发表会议 / 年份**：COLING 2020（正文未印会议页眉，据文件命名与出版记录）
> **研究标签**：`Context-Aware Citation Recommendation` `Dual Attention` `Self-Attention` `Additive Attention` `Structural Context` `Section Header`
> **代码 / 项目主页**：文中未提供官方源码链接（基于 PyTorch 1.2.0 与 Gensim 2.3.0 实现；沿用 Han et al., 2018 的 DBLP 与 ACL Anthology 全文数据集）
> **一句话总结（TL;DR）**：针对 HyperDoc2Vec、DocCit2Vec 等局部上下文引文推荐方法简单平均词/引文向量、忽视章节语义（IMRaD）及上下文内部交互与权重差异的问题，本文提出双注意力模型 DACR，融合局部上下文词、同篇已引文献（结构上下文）与章节标题嵌入，经“多头自注意力（建模相关性）+ 加性注意力（建模重要性）”生成查询向量并点积匹配候选论文 OUT 向量，在 DBLP 与 ACL 的三种写作阶段设定下均显著超越 W2V、D2V、HD2V 与 DC2V（DBLP Case 1 Recall@10 达 48.96%）。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 在学术论文写作过程中，研究者经常需要回答“此处应引用哪篇文献？”。相比关键词检索或基于种子论文/元数据的全局引文推荐，**基于局部上下文的引文推荐（Context-Aware Citation Recommendation）**直接以正文待插引文处的段落作为查询，更贴近真实写作场景。
- 此前基于嵌入的代表工作如 `HyperDoc2Vec`（Han et al., 2018）建模了局部上下文与被引论文的链接关系，`DocCit2Vec`（Zhang & Ma, 2020）进一步引入了同一手稿中已引用的其他论文作为**结构上下文（Structural Contexts）**。

### 1.2 动机与现有方法局限（Motivation & Gap）
尽管已有基于上下文的嵌入模型取得进展，但仍忽略了学术论文的三大本质特征，导致严重信息损失：
- **痛点 1（忽视章节语义 / IMRaD 结构）**：科学论文通常遵循 IMRaD（Introduction、Method、Results/Discussion、Conclusion）结构，不同章节的引用目的截然不同（引言支撑核心概念，方法提供技术细节，结果用于实验对比），现有模型完全未利用章节标题信息。
- **痛点 2（忽视词与词、词与已引文献之间的相关性）**：HyperDoc2Vec 与 DocCit2Vec 只是简单对局部上下文词和结构上下文向量**求算术平均**，无法捕捉不同词之间、以及词与手稿内已引论文之间的强弱交互（例如 `"recommendation"` 与 `"(Han et al., 2018)"` 强相关，与 `"adopt"` 弱相关）。
- **痛点 3（忽视不同上下文元素的重要性差异）**：局部窗口内并非每个词或每篇已引文献都同等重要（如 `"context-based"`、`"citations"` 远比 `"adopt"`、`"more"` 具信息量），均匀求平均会稀释关键语义信号。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：将学术论文表示为词、章节标题与被引文档 ID 的混合序列，给定一条引文关系四元组 $\langle s, d_t, D_n, C \rangle$（其中 $s$ 为所在章节、$d_t$ 为待预测目标引文、$D_n$ 为同篇手稿中的其他已引论文即结构上下文、$C$ 为 $d_t$ 周围的局部上下文词），联合优化文档双嵌入（$\mathbf{D}^I, \mathbf{D}^O$）、词嵌入（$\mathbf{W}^I$）与章节嵌入（$\mathbf{S}^I$），最大化条件对数概率：
  $$\max_{\mathbf{D}^I, \mathbf{D}^O, \mathbf{W}^I, \mathbf{S}^I} \frac{1}{|\mathcal{C}|} \sum_{\langle s, d_t, D_n, C \rangle \in \mathcal{C}} \log P(d_t \mid s, D_n, C)$$
- **主要贡献**：
  1. **引入三类语义输入**：在局部上下文词基础上，联合融入**章节标题（Section Header）**与**结构上下文（Structural Contexts）**。
  2. **提出双注意力神经网络架构 DACR**：用**多头自注意力（Self-Attention + Add&Norm）**捕捉上下文词与已引论文之间的两两相关性，用**加性注意力（Additive Attention）**学习各元素的重要性权重并聚合为定长向量。
  3. **设计贴近真实写作阶段的三种评测场景（Case 1/2/3）**：在 DBLP 与 ACL Anthology 全文数据集上验证了 DACR 在写作初期（无已引文献）到收尾期（已有大量引文）全流程中的显著优势。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：每条训练/推理样本是一条引文关系四元组 $\langle s, d_t, D_n, C \rangle$：
  1. **局部上下文词 $C$**：目标引文 $d_t$ 前 50 词 + 后 50 词（共 $m$ 个词，经 $\mathbf{W}^I \in \mathbb{R}^{k \times |W|}$ 映射为 $\mathbf{W}^I_{\{C\}}$）；
  2. **章节标题 $s$**：该引文所在章节的标准化标题 ID（经 $\mathbf{S}^I \in \mathbb{R}^{k \times |S|}$ 映射为 $\mathbf{S}^I_s$）；
  3. **结构上下文 $D_n$**：同一篇手稿中除 $d_t$ 之外的其他已引用论文 ID 集合 $\{d_n \mid d_n \in \hat{D}, d_n \neq d_t\}$（共 $n$ 篇，经 $\mathbf{D}^I \in \mathbb{R}^{k \times |D|}$ 映射为 $\mathbf{D}^I_{\{D_n\}}$）。
- **输入构造与预处理**：
  - 使用 **ParsCit** 解析论文全文，将正文引文标记替换为数据集内的唯一文档 ID，并切分章节；
  - 使用 **ParsLabel** 将五花八门的自定义章节名统一映射为 **8 个通用章节标签**：`abstract`、`background`、`introduction`、`method`、`evaluation`、`discussions`、`conclusions` 以及无法识别时的 `unknown`；
  - **预训练初始化**：先用 **DocCit2Vec**（维度 $k=100$、窗长 50、负采样 1000、100 轮）预训练得到词向量 $\mathbf{W}^I$ 与文档 IN/OUT 向量 $\mathbf{D}^I, \mathbf{D}^O$；章节矩阵 $\mathbf{S}^I$ 直接用对应通用章节词（如 `"introduction"`、`"method"`）的预训练词向量初始化。

### 2.2 整体处理流程（Overall Pipeline）
DACR 由 **Context Encoder（上下文编码器）** 与 **Citation Encoder（引文编码器）** 两大模块串联而成：先将章节向量加到每个上下文词向量上，并与结构上下文向量按列拼接；随后经多头自注意力建模元素间相关性、经加性注意力加权汇聚为单个定长上下文向量；最后与全体候选论文的 OUT 向量矩阵做点积并经 Softmax 输出引文概率。

```mermaid
flowchart LR
    A["输入四元组: 章节 s + 局部上下文词 C (m个) + 结构上下文 D_n (n个)"] --> B["阶段1: IN Embedding + Add + Concat"]
    B --> C["统一矩阵 E = [w'_1..w'_m, d^I_1..d^I_n] (k x (m+n))"]
    C --> D["阶段2: 多头自注意力 (5头, d_h=20) + Add&Norm -> E'"]
    D --> E["阶段3: 加性注意力 (Weight = q^T tanh(VE'+V')) -> 加权汇聚 EncoderVector (k维)"]
    E --> F["阶段4: Citation Encoder 点积匹配 D^O + Softmax (Eq.6-7)"]
    F --> G["输出: 候选论文排序得分 / Top-10 引文推荐"]
```

1. **阶段一：IN 嵌入、相加与拼接层（Sec. 4.1.1）**
   - 查表得到词矩阵 $\mathbf{W}^I_{\{C\}}$、章节向量 $\mathbf{S}^I_s$ 与结构上下文矩阵 $\mathbf{D}^I_{\{D_n\}}$；
   - 将章节向量 $\mathbf{S}^I_s$ 逐列**相加（Add）**到每个局部上下文词向量上，得到融入章节语义的词矩阵 $\mathbf{W}' = [\mathbf{w}'_1, \dots, \mathbf{w}'_m]$；
   - 将 $\mathbf{W}'$ 与 $\mathbf{D}^I_{\{D_n\}}$ 按列**拼接（Concatenate）**为统一矩阵 $\mathbf{E} = [\mathbf{w}'_1, \dots, \mathbf{w}'_m, \mathbf{d}^I_1, \dots, \mathbf{d}^I_n] \in \mathbb{R}^{k \times (m+n)}$。
2. **阶段二：多头自注意力 + Add&Norm（Sec. 4.1.2, Eq. 2–3）**
   - 将 $\mathbf{E}^T$ 分别线性投影到 $h = 5$ 个子空间（每头维度 $d_h = k/h = 20$），计算 $(m+n) \times (m+n)$ 的缩放点积注意力矩阵，同时捕获“词-词”、“词-已引文献”、“已引文献-已引文献”两两相关性：
     $$\mathbf{head}_i = \text{softmax}\left(\frac{\mathbf{E}^T \mathbf{A}_i^Q \cdot (\mathbf{E}^T \mathbf{A}_i^K)^T}{\sqrt{d_h}}\right)\cdot (\mathbf{E}^T \mathbf{A}_i^V)$$
     $$\text{SelfAttention}(\mathbf{E}) = \text{Concat}(\mathbf{head}_1, \dots, \mathbf{head}_h)\mathbf{A}^O$$
   - 转置后与原始 $\mathbf{E}$ 做残差相加，再经 20% Dropout 和 LayerNorm 得到融合相关性后的矩阵 $\mathbf{E}' \in \mathbb{R}^{k \times (m+n)}$。
3. **阶段三：加性注意力层（Sec. 4.1.3, Eq. 4–5）**
   - 为识别真正有信息量的词与结构上下文，对 $\mathbf{E}'$ 的每一列计算重要性标量权重（经 20% Dropout）：
     $$\mathbf{Weight} = \mathbf{q}^T \cdot \tanh(\mathbf{V} \cdot \mathbf{E}' + \mathbf{V}') \in \mathbb{R}^{1 \times (m+n)}$$
   - 经 Softmax 归一化后对 $\mathbf{E}'$ 加权求和，压缩为固定 $k=100$ 维的查询向量：
     $$\mathbf{EncoderVector} = \mathbf{E}' \cdot \text{softmax}(\mathbf{Weight}^T) \in \mathbb{R}^{k}$$
4. **阶段四：引文编码器（Citation Encoder, Sec. 4.2, Eq. 6–7）**
   - 将 $\mathbf{EncoderVector}$ 与候选论文的 OUT 向量矩阵 $\mathbf{D}^O \in \mathbb{R}^{k \times |D|}$ 做点积并经 Softmax 归一化：
     $$\hat{\mathbf{y}} = \mathbf{EncoderVector}^T \cdot \mathbf{D}^O, \qquad \mathbf{p} = \text{softmax}(\hat{\mathbf{y}})$$

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：预测给定章节 $s$、局部上下文词 $C$ 及同篇已引论文 $D_n$ 下，候选论文库中每篇论文作为目标引文 $d_t$ 的概率分布 $\mathbf{p}$。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 采用**负采样训练策略**（每次迭代取 1 个正样本 + $n = 1000$ 个负样本），在这 $1 + n$ 个候选上计算概率向量 $\mathbf{p} = [p_{\text{positive}}, p_{\text{negative}-1}, \dots, p_{\text{negative}-n}]$，优化目标写为（Eq. 8）：
    $$\mathcal{L} = -\log(p_{\text{positive}}) + \sum_{i=1}^{n} \log(p_{\text{negative}-i})$$
  - 使用 **SGD** 优化器（学习率 $0.0001$，batch size $100$，DBLP 训练 100 轮，ACL 训练 300 轮）。
- **推理阶段输出方式（Inference）**：根据测试手稿当前所处的写作阶段（Case 1/2/3）构造输入，经训练好的 Context Encoder 前向计算出 $\mathbf{EncoderVector}$，与全部候选论文的 **OUT 向量 $\mathbf{D}^O$** 计算点积得分并降序排列，返回 **Top-10** 推荐文献。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（文档数 / 引文数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `DBLP` | 计算机科学 / 沿用 Han et al. (2018) 全文集 | 649,114 篇全文、2,874,303 条引文（篇均约 5 条引文） | 论文全文经 ParsCit 识别引文与章节、ParsLabel 映射为 8 类通用章节标签；每条样本含章节 ID、目标引文、前后各 50 词上下文及同篇其他已引文献（注：DBLP 测试集有 58,975 条引文落入 `Unknown` 章节） | Train：630,909 篇 / 2,770,712 条引文；Test（近几年且含 >1 条引文的论文）：18,205 篇 / 103,591 条引文；具体切分年份与验证集划分文中未明确说明 |
| `ACL Anthology` | 计算语言学 / 沿用 Han et al. (2018) 全文集 | 20,408 篇全文、108,729 条引文（篇均约 5 条引文） | 同 DBLP，包含完整正文、引文 ID 与 8 类标准章节标签（ACL 测试集 `Unknown` 为 0） | Train：14,654 篇 / 79,932 条引文；Test（含 >1 条引文的近期论文）：1,563 篇 / 28,797 条引文；具体切分年份与验证集划分文中未明确说明 |

> 补充说明：为模拟真实论文写作进度，测试时设计了 3 种使用场景——**Case 1（收尾阶段，留一法）**：提供全部其他已引论文作为结构上下文；**Case 2（中期/有噪声）**：随机选取部分结构上下文（跑 3 次取均值）；**Case 3（撰写初期）**：**不使用任何结构上下文**，仅输入局部上下文词与章节标题。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Recall@10` | ↑ | 目标真实引文出现在 Top-10 推荐列表中的比例 | Top-10 召回率 |
| `MAP@10` | ↑ | Top-10 推荐结果上的平均精确率均值（因留一法每次预测 1 篇目标引文，Table 2 中 MAP@10 数值与 MRR@10 一致） | Top-10 排序精确度 |
| `MRR@10` | ↑ | Top-10 中首个命中目标引文的倒数排名均值 | 首位命中排序质量 |
| `nDCG@10` | ↑ | Top-10 归一化折损累计增益，对靠前位置赋予更高权重 | 位置加权排序质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines，均不显式使用章节信息，统一维度 $k=100$、窗长 50）**：
  - `W2V`（Berger et al., 2017，CBOW，引文作特殊词，平均上下文词与结构上下文 IN 向量点积排序 OUT 向量）；
  - `D2V-nc`（移除引文的 Doc2Vec PV-DM，余弦相似度匹配 IN 向量）；
  - `D2V-cac`（Han et al., 2018，引文上下文作为内容增广的 Doc2Vec PV-DM，余弦相似度）；
  - `HD2V`（HyperDoc2Vec，Han et al., 2018，引文作链接，平均上下文词 IN 向量点积匹配 OUT 向量）；
  - `DC2V`（DocCit2Vec，Zhang & Ma, 2020，在 HD2V 基础上加入结构上下文，简单平均所有输入 IN 向量后点积匹配 OUT 向量）。
- **关键实验设置**：
  - PyTorch 1.2.0 实现，嵌入维度 $k=100$，多头自注意力 $h=5$ 头（$d_h=20$），加性注意力查询向量 $\mathbf{q}$ 维度 100，两个注意力层均加 20% Dropout；
  - 负采样数 1000，SGD 学习率 0.0001，batch size 100，DBLP 跑 100 轮、ACL 跑 300 轮；硬件环境与单轮训练耗时文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2，全部结果通过 $p < 0.01$ 显著性检验）**：
  - **DBLP**：
    - `Case 1`（完整结构上下文）：DACR 取得 Rec@10=**48.96**、MAP/MRR@10=**23.25**、nDCG@10=**33.93**，全面大幅超越最强基线 DC2V（44.23 / 21.80 / 31.34）与 HD2V（28.41 / 14.20 / 20.37）。
    - `Case 2`（部分随机结构上下文）：DACR 取得 Rec@10=**45.39**、nDCG@10=**31.98**（DC2V 为 40.31 / 28.69）。
    - `Case 3`（**完全无结构上下文**）：DACR 仍达 Rec@10=**42.32**、nDCG@10=**30.22**，高于 DC2V（40.37 / 26.84）且远超 HD2V（28.41 / 20.37），证明双注意力与章节信息在纯文本冷启动阶段同样强效。
  - **ACL Anthology**：
    - `Case 1`：DACR 取得 Rec@10=**42.43**、MAP/MRR@10=**22.92**、nDCG@10=**31.64**（高于 HD2V 37.53 / 19.64 / 27.20 与 DC2V 36.89 / 20.44 / 27.72）；
    - `Case 3`（无结构上下文）：DACR 取得 Rec@10=**38.01**、nDCG@10=**28.45**（HD2V 为 36.24 / 26.79，DC2V 为 31.14 / 23.20）。
  - **信息保留演进规律**：`W2V < HD2V < DC2V < DACR`，验证了逐步引入引文链接、结构上下文、章节语义与双注意力交互的持续收益。
- **消融实验（Figure 3，DBLP Case 1）**：
  - 完整 `DACR`：Rec@10=**48.96**、MAP/MRR=**23.25**、nDCG=**33.93**；
  - 去掉章节嵌入（`w/o Section`）：Rec@10=**48.38**、nDCG=**33.43**（小幅下降，作者指出部分原因是 ParsLabel 在 DBLP 测试集上识别误差较大，产生了 58,975 条 `Unknown` 标签）；
  - 去掉自注意力（`w/o Self-Attention`）：Rec@10 骤降至 **44.53**、nDCG 降至 **29.38**，证明建模上下文词与结构上下文间的相关性比章节标题贡献更大；
  - 去掉加性注意力（`w/o Additive Attention`）：Rec@10 跌至 **0.19**、nDCG **0.09**——作者指出去掉加性注意力层后**模型损失无法收敛**，因此加性注意力兼具“学习权重重要性”与“保障收敛”双重作用。
- **局限性与未来工作**：
  - ParsLabel 章节识别准确率有限（DBLP 测试集超半数引文被标为 `Unknown`），制约了章节特征的上限；
  - 自注意力未引入词的位置编码（Word Positions），未来计划补充位置信息并探索更高效网络以缩短训练时间。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - **第二章相关工作（局部上下文引文推荐的演进）**：把你刚精读的 **HyperDoc2Vec（ACL 2018）** 与这篇 **DACR（COLING 2020）** 并排放在一起，演进逻辑极其顺畅：
    - `HyperDoc2Vec`：提出 IN/OUT 双向量，但只对局部上下文词做**均匀平均**；
    - `DocCit2Vec`：加入同篇已引论文（结构上下文），但仍是**均匀平均**；
    - `DACR`：再加入**章节标题（IMRaD）**，并用**自注意力 + 加性注意力**替代均匀平均，把局部上下文词与结构上下文深度融合。
- **可借鉴之处**：
  1. **Case 1 / Case 2 / Case 3 三阶段写作模拟评测极具说服力**：在 `FullTextPeerRead` 或 `ACL-200` 上做局部引文推荐实验时，借鉴本文按“写作初期（无已引文献）$\to$ 中期（部分已引）$\to$ 收尾期（留一法）”分场景评估，能非常直观地体现模型在不同写作阶段的实用价值。
  2. **章节语义（Section Header）作为低成本强先验**：在现代预训练模型（如 SciBERT）输入中，无需复杂结构，只需把章节名作为提示前缀（如 `[SECTION: Method]`）拼接到局部引文上下文前，就能轻松吸收论文 IMRaD 结构的引用意图先验。
- **批判性思考与可改进点**：
  1. **底层文本编码与冷启动天花板**：DACR 依然建立在静态浅层嵌入（DocCit2Vec 预训练 100 维查表矩阵 $\mathbf{D}^I, \mathbf{D}^O, \mathbf{W}^I$）之上——不仅未加入位置编码（作者在未来工作也承认了），而且面对训练库之外新发表的候选论文（未在 $\mathbf{D}^O$ 中出现）依然存在候选冷启动问题；用预训练语言模型（SciBERT / SPECTER）或归纳式图编码器（如 HGT）替换查表矩阵是更彻底的解法。
  2. **Eq. 8 损失函数写法与无加性注意力不收敛的疑点**：原文 Eq. 8 写作 $\mathcal{L} = -\log(p_{\text{pos}}) + \sum_{i=1}^n \log(p_{\text{neg}-i})$（对 Softmax 概率直接加正号 $\log p_{\text{neg}}$，而非标准负采样的 $-\log(1 - p_{\text{neg}})$ 或纯交叉熵 $-\log p_{\text{pos}}$），且去掉加性注意力后如何将 $k \times (m+n)$ 矩阵聚合为 $k$ 维向量（直接求和/平均？）文中未交代清楚，直接导致不收敛的现象在复现时需格外留意。
  3. **结构上下文仅利用了一阶“同篇共引”**：DACR 把同篇手稿里的其他已引文献当作集合丢进自注意力，虽然隐式利用了共引（Co-citation），但没有像 HGT 那样显式利用更深层的引用网络结构与时间演化信息。
