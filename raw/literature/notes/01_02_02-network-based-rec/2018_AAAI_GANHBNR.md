# Generative Adversarial Network Based Heterogeneous Bibliographic Network Representation for Personalized Citation Recommendation

> **中文译名**：基于生成对抗网络的异质文献网络表示学习用于个性化引文推荐
> **作者与机构**：Xiaoyan Cai, Junwei Han\*, Libin Yang（西北工业大学自动化学院 / School of Automation, Northwestern Polytechnical University, China）
> **发表会议 / 年份**：AAAI 2018（The Thirty-Second AAAI Conference on Artificial Intelligence, pp. 5747–5754）
> **研究标签**：`Personalized Citation Recommendation` `Heterogeneous Bibliographic Network` `Network Representation Learning` `EBGAN` `Denoising Autoencoder`
> **代码 / 项目主页**：文中未提供源码链接（文中提供了所用数据集官网：AAN `http://clair.eecs.umich.edu/aan/index.php`、DBLP `http://arnetminer.org/citation`）
> **一句话总结（TL;DR）**：针对现有网络表示学习方法仅面向同质网络或难以非线性融合节点内容与异质结构的问题，本文提出基于能量生成对抗网络（EBGAN + DAE）的异质文献网络表示模型 GAN-HBNR，将论文与作者映射至同一连续向量空间并结合稿件文本与作者信息实现个性化全局引文推荐，在 AAN 和 DBLP 上全面超越 DeepWalk、LINE、Node2Vec、Doc2Vec 与 TriDNR，且个性化推荐相比非个性化平均提升约 3.36%。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 面对海量科研文献，全局引文推荐（Global Citation Recommendation）旨在根据给定待发表稿件（Manuscript）推荐一组相关参考文献，区别于针对文中具体引用位置上下文的局部引文推荐（Local Citation Recommendation）。
- 近年来，网络表示学习（Network Representation Learning，如 DeepWalk、LINE、Node2Vec、TriDNR 等）被引入基于图的引文推荐，将网络节点映射为低维稠密向量，进而通过向量相似度高效完成文献召回与排序。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（同质网络假设，忽视异质实体关系）**：DeepWalk、LINE、Node2Vec 等主流图嵌入方法均面向同质网络（仅含论文节点），忽略了文献网络中**作者-作者合作**、**论文-作者撰写**等关键异质关联；即便扩展到异质网络的 PTE 也仅利用拓扑结构而丢弃了文本内容。
- **痛点 2（内容与结构融合不充分且缺乏强非线性建模）**：纯结构方法忽视论文文本内容；而同时建模结构与内容的 TriDNR 既难以捕获高度非线性的网络结构，也忽略了异质节点间的跨类型关系。
- **痛点 3（缺乏个性化引文推荐）**：以往多数引文推荐工作仅依据稿件文本内容进行推荐，较少将**稿件作者身份与历史研究偏好**纳入同一表示空间来实现个性化推荐。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：给定包含论文与作者两类节点的异质文献网络 $G = \langle V, E, C \rangle$，以及一篇待推荐稿件 $q = [q_a, q_t]$（由稿件作者 $q_a$ 与稿件文本 $q_t$ 组成），将论文节点与作者节点统一映射到同一个低维连续向量空间中，进而计算稿件与历史训练论文的综合相似度得分，返回 Top-$Q$ 篇推荐参考文献。
- **主要贡献**：
  1. **构建异质文献信息网络**：统一建模论文-论文引用（$E_{PP}$）、作者-作者合作（$E_{AA}$）、论文-作者撰写（$E_{PA}$）三类关系以及论文与作者对应的文本内容集合。
  2. **提出 GAN-HBNR 深度表示模型**：结合 `Content2vec`（Doc2Vec）与基于去噪自编码器（DAE）的能量生成对抗网络（EBGAN），在统一框架下同时融合异质网络结构与节点文本内容，且对新加入节点支持 $O(1)$ 复杂度前向推理而无需重训 GAN 模块。
  3. **提出基于 GAN-HBNR 的个性化引文推荐方法**：融合稿件文本相似度与稿件作者相似度实现个性化排序，并在 AAN 与 DBLP 数据集上验证了方法相对非个性化版本及其他 5 种网络表示基线的优势。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  1. **异质文献网络 $G = \langle V, E, C \rangle$**：
     - **节点集合 $V = V_P \cup V_A$**：包含 $n$ 篇论文 $V_P = \{p_i\}_{i=1}^n$ 与 $m$ 位作者 $V_A = \{a_j\}_{j=1}^m$，共 $n+m$ 个节点（注：本文未包含期刊/会议 Venue 节点）。
     - **边集合 $E = \langle E_{PP}, E_{AA}, E_{PA} \rangle$ 与二值邻接矩阵 $\mathbf{B}$**：涵盖论文引用/被引、作者合作、论文-作者隶属三类无向二值连边（存在任意一种关系则 $e_{ij}=1$，否则为 $0$）；每个节点 $v_i$ 对应一个长度为 $n+m$ 的邻接向量 $\mathbf{e}_i$（文中亦记作 $\mathbf{b}_k$）。
     - **内容集合 $C = C_P \cup C_A$**：每篇论文 $p_i$ 的文本 $c_{p_i}$ 为其**标题 + 摘要**；每位作者 $a_j$ 的文本 $c_{a_j}$ 为该作者所撰写全部论文的文本集合。
  2. **查询稿件输入**：$q = [q_a, q_t]$，其中 $q_t$ 为测试稿件的标题与摘要，$q_a$ 为稿件作者（若为非个性化设定或作者无历史发表记录，则退化为 $q_1 = [q_t]$）。
- **输入构造与预处理**：
  - 首先在全部节点文本 $C$ 上训练 **Doc2Vec**（Content2vec 模块），为每个论文节点与作者节点提取固定维度的内容向量 $\mathbf{u}_i$。
  - 将每个节点 $v_i$ 的邻接向量 $\mathbf{e}_i$ 与内容向量 $\mathbf{u}_i$ **拼接（Merge/Concatenate）**为联合输入向量 $\mathbf{x}_i = [\mathbf{u}_i; \mathbf{e}_i]$，送入后续对抗表示学习模块。

### 2.2 整体处理流程（Overall Pipeline）
GAN-HBNR 采用两阶段流水线：先由 Content2vec 提取论文与作者的文本向量并与异质图邻接向量拼接；再通过基于去噪自编码器（DAE）的能量生成对抗网络（EBGAN）对拼接特征进行对抗重构训练，取 DAE 编码器隐层作为统一节点表示；最终在统一向量空间内通过点积同时计算“稿件文本-论文”与“稿件作者-论文作者”相似度完成个性化排序。

```mermaid
flowchart LR
    A["输入: 异质网络 G (论文/作者文本 C + 邻接矩阵 B)"] --> B["阶段1: Content2vec (Doc2Vec) 提取节点内容向量 u_i"]
    B --> C["拼接结构与内容: x_i = [u_i ; e_i]"]
    C --> D["阶段2: EBGAN + DAE 对抗表示学习"]
    subgraph D ["生成对抗文献网络模块"]
        D1["噪声 z ~ N(0,I) -> 3层生成器 G(z)"] --> D2["判别器 D (能量函数 = DAE)"]
        D3["真实向量 x_i -> 40%置零加噪 C -> x_i^c"] --> D2
        D2 --> D4["单层编码器 y_i (100维) -> 线性解码器 q_i -> MSE 能量"]
    end
    D --> E["阶段3: 导出统一节点嵌入 y_i (论文 V_PR, 作者 V_AR)"]
    E --> F["阶段4: 个性化打分 r_q = V_PR v_qt^T + V_AR v_qa^T -> Top-Q 推荐"]
```

1. **阶段一：Content2vec 模块（文本特征提取）**
   - 对所有论文节点（标题+摘要）和作者节点（名下所有论文文本）运行 Doc2Vec（Paragraph Vector），最大化词序列预测对数似然：
     $$O = \sum_{i=1}^{n+m} \log P(w_{-b}:w_b \mid v_i)$$
   - 输出每个节点的内容向量 $\mathbf{u}_i$，与该节点在异质图中的邻接向量 $\mathbf{e}_i$ 拼接得到联合输入 $\mathbf{x}_i$。
2. **阶段二：基于 EBGAN + DAE 的生成对抗文献网络模块**
   - **生成器 $G(\mathbf{z})$**：输入 100 维高斯噪声 $\mathbf{z} \sim \mathcal{N}(0, I)$，经 3 层前馈网络（前两层各 400 维，ReLU + Batch Normalization；输出层 Sigmoid）生成假样本向量 $G(\mathbf{z})$。
   - **判别器 $D(\mathbf{x})$（能量函数 = 去噪自编码器 DAE）**：
     - 训练时对输入施加破坏过程 $C$（随机将 40% 的输入元素置 0 得到 $\mathbf{x}^c$，测试时跳过破坏过程）；
     - 单层编码器（Leaky ReLU，斜率 0.03）映射到 $h_d = 100$ 维隐空间：$\mathbf{y} = f(\mathbf{W}^e \mathbf{x}^c + \mathbf{b}_e)$；
     - 线性解码器重构回原始维度：$\mathbf{q} = g(\mathbf{W}^d \mathbf{y} + \mathbf{b}_d)$；
     - 以均方重构误差（MSE）作为能量估计 $E = D(\mathbf{x})$（原文 Eq. 4 印刷作 $\frac{1}{n+m}\sum (\mathbf{x}_i - \mathbf{y}_i)^2$，结合 Figure 1 实为输入 $\mathbf{x}_i$ 与解码输出 $\mathbf{q}_i$ 之间的 MSE）。
   - 对抗训练拉低真实节点向量 $\mathbf{x}$ 的重构能量、推高生成样本 $G(\mathbf{z})$ 的重构能量，从而迫使编码器隐层 $\mathbf{y} \in \mathbb{R}^{100}$ 捕捉兼具非线性拓扑与语义特征的稳健表示。
3. **阶段三：新节点推理与个性化引文推荐**
   - 训练完成后，取所有论文和作者的编码器隐层向量 $\mathbf{y}_i$ 作为统一网络表示（新节点进入时直接前向过编码器，复杂度 $O(1)$，无需重训 GAN；若无连边则依赖内容向量）。
   - 对查询稿件 $q = [q_a, q_t]$，计算其与所有训练论文的综合相似度得分并降序排列，输出 Top-$Q$ 篇推荐论文。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **表示学习阶段**：学习每个论文节点与作者节点在同一连续空间中的低维向量表示 $\mathbf{y}_i \in \mathbb{R}^{h_d}$（$h_d = 100$）。
  - **推荐阶段**：预测查询稿件 $q$ 与全部候选训练论文的相似度得分向量 $\mathbf{r}_q = [r_{q p_1}, r_{q p_2}, \dots, r_{q p_n}]$：
    $$\mathbf{r}_q = \mathbf{V}_{PR}\mathbf{v}_{q_t}^T + \mathbf{V}_{AR}\mathbf{v}_{q_a}^T$$
    其中 $\mathbf{V}_{PR}$ 为训练论文嵌入矩阵、$\mathbf{v}_{q_t}$ 为稿件文本嵌入、$\mathbf{V}_{AR}$ 为训练论文关联作者嵌入矩阵、$\mathbf{v}_{q_a}$ 为稿件作者嵌入。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **阶段一（Content2vec）**：最大化上下文词预测目标 $O = \sum_{i=1}^{n+m} \log P(w_{-b}:w_b \mid v_i)$（Eq. 1）。
  - **阶段二（EBGAN 对抗目标，Eq. 5–6）**：给定正间隔超参数 $m$（取输入维度/词表大小的 5%），交替最小化判别器与生成器损失：
    $$L_D(\mathbf{x}, \mathbf{z}) = D(\mathbf{x}) + [m - D(G(\mathbf{z}))]^+, \qquad L_G(\mathbf{z}) = D(G(\mathbf{z}))$$
    其中 $[\cdot]^+ = \max(0, \cdot)$，均使用 Adam 优化器训练（初始学习率 $0.0001$）。（注：文中 Algorithm 1 伪代码第 6、9 行误写为了原始 GAN 的 $\log D$ 梯度形式，而正文 Eq. 5–6 与实验描述均采用 EBGAN 能量间隔损失。）
- **推理阶段输出方式（Inference）**：跳过 DAE 噪声破坏层直接前向获取测试稿件与作者向量，按 $\mathbf{r}_q$ 对全部训练论文降序排序，截取 **Top-$Q$**（如 Top-20/40/60/80/100）作为最终推荐引文列表；若查询作者无历史发表论文，则自动退化为非个性化模式 $\mathbf{r}_q = \mathbf{V}_{PR}\mathbf{v}_{q_t}^T$。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `AAN` (ACL Anthology Network) | 计算语言学 / Radev & Muthukrishnan (2009) | 12,555 篇论文（1965–2013 年）；作者数与边数文中未明确说明 | 会议与期刊论文，提取标题与摘要作为文本内容，结合论文引用、作者撰写与合著关系构建异质网络；测试稿件由标题、摘要及作者组成，其真实参考文献为正样本标签 | 按发表年份切分：Train（2013 年前）11,197 篇，Test（2013 年）1,358 篇；验证集划分方式文中未明确说明 |
| `DBLP` | 计算机科学 / ArnetMiner (Tang et al. 2008) 子集 | 36,188 篇论文；作者数与边数文中未明确说明 | 剔除缺失完整参考文献及缺失标题/摘要的样本；以标题和摘要为论文内容，结合引用与作者关系构图；测试稿件同上 | 按发表年份切分：Train（2013 年前）33,016 篇，Test（2013–2015 年）3,172 篇；验证集划分方式文中未明确说明 |

> 补充说明：两个数据集均过滤掉了缺失标题或摘要的论文；DBLP 因全集存在参考文献不全的样本，故选取了完整子集。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Recall@N` | ↑ | 原始真实参考文献出现在 Top-$N$ 推荐列表中的比例，实验中取 $N \in \{20, 40, 60, 80, 100\}$ | 召回覆盖能力 |
| `MAP` | ↑ | Mean Average Precision，在推荐列表前 40 篇（$\|R_G\|=40$）上计算各命中相关文献的精确率均值（Eq. 7），强调将相关文献排在更靠前位置 | 整体排序精确度 |
| `MRR` | ↑ | Mean Reciprocal Rank（Eq. 8），$\text{MRR}=\frac{1}{\|T_p\|}\sum_{p_i\in T_p}\frac{1}{\text{rank}(p_{\text{first}})}$，衡量首篇真实参考文献出现位置的倒数均值 | 顶部首次命中排序质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **纯图结构同质网络嵌入**：`DeepWalk`（随机游走捕捉全局结构）、`LINE`（保留一阶局部与二阶全局结构）、`Node2Vec`（可控偏置随机游走探索邻域）。
  - **纯文本表示**：`Doc2Vec`（段落向量模型）。
  - **结构+内容融合（同质论文图）**：`TriDNR`（三方深度网络表示，融合节点结构、内容与标签，但忽视异质作者关系）。
  - **自身消融变体**：非个性化 `GAN-HBNR`（$q_1 = [q_t]$，仅使用稿件文本）vs. 个性化 `GAN-HBNR`（$q_2 = [q_t, q_a]$，融合稿件文本与作者）。
- **关键实验设置**：
  - 嵌入维度 $h_d = 100$，噪声维度 $h_g = 100$；生成器 3 层 MLP（400-400-输出维度，前两层 ReLU + BN，末层 Sigmoid）；判别器 DAE 为单层 Leaky ReLU（leak=0.03）编码器 + 线性解码器，破坏比例 40%，margin $m$ 为输入词表维度的 5%。
  - 优化器：Adam，初始学习率 $0.0001$；验证过程沿用 Glover (2016)（学习率 0.01，tanh 激活）。硬件环境与训练耗时文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2，统一在非个性化 $q_1$ 设定下对比 5 种网络表示基线）**：
  - **AAN**：GAN-HBNR ($q_1$) 全面领先，MAP=**0.280**、MRR=**0.299**、Recall@20=**0.563**、Recall@100=**0.769**；显著高于最强基线 TriDNR（MAP=0.259, MRR=0.273, R@20=0.551, R@100=0.753）以及 Doc2Vec（MAP=0.246, R@20=0.540）。
  - **DBLP**：GAN-HBNR ($q_1$) 同样全面第一，MAP=**0.273**、MRR=**0.296**、Recall@20=**0.541**、Recall@100=**0.734**；优于 TriDNR（MAP=0.253, MRR=0.271, R@20=0.518, R@100=0.715）和 Doc2Vec（MAP=0.245, R@20=0.509）。
  - **基线排序规律**：`DeepWalk < LINE < Node2Vec < Doc2Vec < TriDNR < GAN-HBNR`。纯文本的 Doc2Vec 优于所有纯结构图嵌入方法，说明节点文本内容对引文推荐至关重要；而融合异质结构与内容的 GAN-HBNR 进一步超越仅建模同质论文图的 TriDNR。
- **个性化 vs. 非个性化消融分析（Table 1）**：
  - 加入作者信息的个性化版本 `GAN-HBNR (q2)` 在两个数据集的所有 7 项指标上均优于 `q1`，平均提升约 **3.36%**：
    - AAN：MAP 0.280 $\to$ **0.293**，MRR 0.299 $\to$ **0.312**，R@20 0.563 $\to$ **0.586**，R@100 0.769 $\to$ **0.787**；
    - DBLP：MAP 0.273 $\to$ **0.289**，MRR 0.296 $\to$ **0.309**，R@20 0.541 $\to$ **0.557**，R@100 0.734 $\to$ **0.758**。
  - **差异分析**：$q_1$ 与 $q_2$ 在 Top-60 推荐结果上的重合率分别为 77.96%（AAN）与 76.25%（DBLP），个性化模型能召回更多合著者的相关论文；在 Top-3 精度上，$q_2$ 在 AAN 和 DBLP 上分别比 $q_1$ 提升了约 **81.25%** 与 **80.13%**。
- **案例分析（Table 3，正文误标为 Table 4）**：以 DBLP 论文 *Sequential Summarization: A Full View of Twitter Trending Topics* 为例，Top-5 推荐命中真实引文数：`GAN-HBNR (q2)` 命中 **4/5**，`GAN-HBNR (q1)` 命中 **3/5**，`TriDNR` 仅命中 **2/5**。
- **局限性与未来工作**：
  - 异质网络目前仅包含“论文”与“作者”两类节点，**尚未引入会议/期刊（Venue）信息**（作者在 Conclusion 中将其列为未来工作）。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - **第二章相关工作（基于深度学习/网络表示学习的全局引文推荐）**：GAN-HBNR（AAAI 2018）正好处在从传统手工元路径方法（如 2014 年 ClusCite）向现代深度表征/图神经网络引文推荐过渡的节点上，可与 ClusCite、Citeomatic 串联起“手工异质图特征 $\to$ 对抗网络表示学习 $\to$ 现代神经内容/图检索”的清晰演进脉络。
- **可借鉴之处**：
  1. **将作者与论文投影到同一连续向量空间的思路**：通过聚合“作者名下全部论文文本 + 合作/撰写拓扑”赋予作者语义与结构双重表征，并在推理时直接叠加文本相似度与作者相似度（$\mathbf{V}_{PR}\mathbf{v}_{q_t}^T + \mathbf{V}_{AR}\mathbf{v}_{q_a}^T$），且对无历史发表记录的新作者自然降级为非个性化推荐，设计简洁优雅。
  2. **实验对比维度的设计**：除了主指标（MAP/MRR/Recall@N），还统计了个性化与非个性化 Top-60 重合率以及 Top-3 精确率提升，能直观论证个性化信号对头部排序的拉动作用。
- **批判性思考与可改进点**：
  1. **邻接向量拼接导致的高维稀疏与可扩展性瓶颈**：将长度为 $n+m$ 的整图二值邻接向量 $\mathbf{e}_i$ 直接拼接到输入端送入全连接 DAE，当文献规模扩大到十万/百万级（如 `ogbn-arxiv` 或完整 `DBLP`）时，输入维度与第一层参数量会爆炸式增长，远不如基于局部邻居采样的 GNN（如 GraphSAGE / HGT）可扩展。
  2. **未与真正的引文推荐强基线对比**：实验仅对比了通用网络嵌入方法（DeepWalk/LINE/Node2Vec/TriDNR）和 Doc2Vec，并未与文中引用的专用引文推荐方法（如 ClusCite、Citeomatic 或 BM25）同台评测，因此其在专用引文推荐榜单上的绝对竞争力尚难仅凭本文表格定论。
  3. **原文表述与公式存在多处细节疏漏**：例如 Eq. 4 的 MSE 误写为 $(\mathbf{x}_i - \mathbf{y}_i)^2$、Algorithm 1 伪代码写成了原始 GAN 的对数损失而非正文的 EBGAN 间隔损失、正文第 4 页公式 $\mathbf{r}_q = \mathbf{V}_{PR}\mathbf{v}_{q_t}^T + \mathbf{V}_{AR}\mathbf{v}_{q_a}^T$ 中未明确说明一篇论文有多个作者时 $\mathbf{V}_{AR}$ 如何对齐到论文维度（平均或求和）。若在毕业论文中引用或复现，需注意核对这些实现细节。
