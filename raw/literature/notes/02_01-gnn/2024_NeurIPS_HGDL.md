# HGDL: Heterogeneous Graph Label Distribution Learning

> **中文译名**：HGDL：异质图标签分布学习
> **作者与机构**：Yufei Jin†, Xingquan Zhu†\*（Florida Atlantic University）；Heng Lian⋄, Yi He⋄（William & Mary）（\*通讯作者）
> **发表会议 / 年份**：NeurIPS 2024（38th Conference on Neural Information Processing Systems）
> **研究标签**：`Heterogeneous Graph` `Label Distribution Learning` `Meta-Path` `Graph Transformer` `PAC-Bayes`
> **代码 / 项目主页**：https://github.com/Listener-Watcher/HGDL
> **一句话总结（TL;DR）**：本文首次将标签分布学习（LDL）拓展至异质图领域，提出端到端框架 HGDL，通过“先融合元路径拓扑再学嵌入”的主动式拓扑同构化与“局部拓扑-全局特征一致性感知”图 Transformer 协同建模，给出了 PAC-Bayes 泛化界保证，并在 5 个跨域异质图基准上以 KL 散度平均 15% 的优势超越现有方法。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- **标签分布学习（LDL）**：现实数据普遍存在标签歧义，传统单标签或多标签分类只能给出非黑即白的硬判定；LDL 通过学习实例到类别概率分布的映射，刻画每个类别对实例的**描述度（descriptive degrees）**，例如在城市规划中刻画单个区域内住宅、医疗、教育、宗教等多类 POI 的功能占比。
- **从 IID 数据走向异质图**：现有 LDL 研究几乎都针对图像、文本等独立同分布（IID）数据，忽视了实例间宝贵的网络拓扑结构（如区域间出租车通勤关系）。近期虽有工作（GLDL, AAAI 2024）将 LDL 推广到图数据，但仅适用于**同构图**，无法处理含多类型节点与边的异质网络。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（图异质性与“反应式”元路径聚合的局限）**：真实网络多为异质图，目标节点的标签分布同时受多种异质邻居的内容与拓扑影响。现有异质图方法（如 HAN、SeHGNN）采用**反应式（reactive）**聚合范式——先在每条元路径图上分别学习节点嵌入，再在后端融合嵌入；这不仅需要繁琐的人工筛选元路径，而且“先嵌入、后融合”割裂了两阶段优化，限制了搜索空间并削弱了语义可解释性。
- **痛点 2（图拓扑与节点特征的不一致性）**：在异质图中，内容相似的同类目标节点往往需要通过多跳中介节点才能相连，拓扑距离较远。若无法协调“局部拓扑邻域”与“全局特征空间”的一致性，LDL 模型容易退化为只看单节点特征向量，错失邻域结构中蕴含的分布规律。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题（HGDL）**：给定异质图 $G = \{V, E, X, Y\}$（节点类型映射 $\phi: V \mapsto \mathcal{T}^v$，边类型映射 $\varphi: E \mapsto \mathcal{T}^e$，$|\mathcal{T}^v| \ge 2$），针对含 $n$ 个目标节点 $V_{t_\iota} = \{v_1, \dots, v_n\}$（特征矩阵 $X \in \mathbb{R}^{n \times m}$）的目标类型 $t_\iota$，在直推式（transductive）设定下利用已标注子集 $V_{tr} \subset V_{t_\iota}$ 的真实标签分布，学习映射 $\hbar: (G, X) \mapsto Y \in [0, 1]^{n \times q}$（满足 $\sum_{j=1}^q y_{i,j} = 1$），以精准预测剩余目标节点 $V_{t_\iota} \setminus V_{tr}$ 的 $q$ 类标签分布。
- **主要贡献**：
  1. **开辟异质图标签分布学习（HGDL）新任务与基准**：首次系统定义异质图上的 LDL 问题，并基于 5 个跨域异质图（生物医药、学术引文、商业评论、城市规划）构建了含真实节点标签分布的基准数据集。
  2. **提出端到端主动式 HGDL 框架**：将异质图元路径聚合范式从“反应式”革新为“**主动式（proactive）**”（先通过节点级注意力聚合所有元路径得到最优同构拓扑，再进行嵌入学习），并设计**拓扑-特征一致性感知图 Transformer** 以交集稀疏化方式协调局部拓扑与全局特征。
  3. **理论保证与全面实验验证**：在 PAC-Bayes 框架下证明了 HGDL 的经验风险不劣于单条最优元路径（Theorem 1），推导出泛化误差界并证明特征-拓扑交集通过降低最大节点度收紧了泛化界（Theorem 2 & Theorem 12）；在 5 个真实基准上以 99/180 的显著胜率与平均 15% 的 KL 散度降幅领先对比基线。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - **异质图** $G = \{V, E, X, Y\}$：包含 $|\mathcal{T}^v| \ge 2$ 种节点类型与多类边关系，其中目标节点类型 $t_\iota$ 包含 $n$ 个目标节点 $V_{t_\iota}$。
  - **目标节点特征矩阵** $X \in \mathbb{R}^{n \times m}$：每个目标节点具有 $m$ 维内容特征（Supplement D.1 明确说明：实验仅使用目标节点的属性特征，未使用非目标节点的任何内容特征）。
  - **预定义元路径集合** $\mathbb{P} = \{\mathcal{P}_1, \dots, \mathcal{P}_k\}$：每条元路径 $\mathcal{P}_i = (t_1 t_2 \dots t_l)$ 的首尾节点类型均为目标节点类型（$t_1 = t_l = t_\iota$）。
- **输入构造与预处理**：
  - 依据每条元路径 $\mathcal{P}_i$，将异质图抽取为 $k$ 个仅包含目标节点的同构元路径图，得到二值邻接矩阵集合 $\mathcal{A} = \{A_1, \dots, A_k\}$（$A_i \in \{0, 1\}^{n \times n}$）。
  - 对每个元路径邻接矩阵执行带自环的拉普拉斯归一化：$\operatorname{LapNorm}(A_i) = D_i^{-1/2}(A_i + I)D_i^{-1/2} \in \mathbb{R}^{n \times n}$，以缓解不同元路径图的度分布不均衡。

### 2.2 整体处理流程（Overall Pipeline）
HGDL 首先通过节点级注意力将 $k$ 个同构元路径图主动融合为单一最优拓扑 $\tilde{A}$，再利用图 Transformer 计算全局特征注意力并与 $\tilde{A}$ 做逐元素哈达玛积形成一致性稀疏邻接矩阵 $\tilde{A}_2$，最后在 $\tilde{A}_2$ 上进行消息传递并结合 KL 散度与反均匀注意力正则化实现端到端标签分布学习。

```mermaid
flowchart LR
    A["输入: 异质图 G, 目标特征 X, k条元路径 P"] --> B["构建 k 个同构元路径图并做 LapNorm(A_i)"]
    B --> C["阶段1 主动拓扑同构化: 节点级注意力 Theta 融合得最优拓扑 A_tilde"]
    C --> D["局部聚合: Z = ReLU(A_tilde X W_1)"]
    A -->|"目标特征 X"| D
    D --> E["阶段2 一致性图 Transformer: A_tilde_2 = LapNorm(softmax((ZQ)(ZK)^T ⊙ A_tilde))"]
    E --> F["融合嵌入: H = LeakyReLU(A_tilde_2 Z W_2)"]
    F --> G["阶段3 分布预测: Y_hat = softmax(A_tilde_2 H W_3)"]
    G --> H["端到端联合损失: D_KL(Y || Y_hat) - gamma * D_KL(Theta || U[1,k])"]
    C -->|"注意力正则化 Omega"| H
```

1. **阶段一：主动式最优图拓扑同构化（Optimal Graph Topology Homogenization, Sec 4.1）**
   - 在嵌入学习之前，通过类 GAT 机制为每个目标节点学习其在 $k$ 条元路径上的专属注意力权重矩阵 $\Theta \in [0, 1]^{n \times k}$，并加权合成最优同构拓扑 $\tilde{A}$（式 1）：
     $$\Theta = \operatorname{softmax}\!\left(\Big\|_{A_i \in \mathcal{A}}\big\{\operatorname{LapNorm}(A_i) W_0^i\big\} W_0'\right), \quad \tilde{A} = \sum_{i=1}^k \Theta[:, i] \cdot \operatorname{LapNorm}(A_i)$$
   - 其中 $W_0^i \in \mathbb{R}^{n \times f}$ 将第 $i$ 个元路径拓扑投影至 $f$ 维语义空间，拼接后为 $\mathbb{R}^{n \times (k \cdot f)}$，$W_0' \in \mathbb{R}^{(k \cdot f) \times k}$ 汇总出注意力 logits 并经 $\operatorname{softmax}$ 归一化。$\Theta[:, i] \in [0, 1]^n$ 广播乘以 $\operatorname{LapNorm}(A_i)$，得到非对称的最优拓扑 $\tilde{A} \in \mathbb{R}^{n \times n}$。

2. **阶段二：局部拓扑与全局特征一致性感知图 Transformer（Sec 4.2）**
   - 先基于最优拓扑 $\tilde{A}$ 做一次局部图卷积得到中间表示：$Z = \operatorname{ReLU}(\tilde{A} X W_1) \in \mathbb{R}^{n \times h}$（$W_1 \in \mathbb{R}^{m \times h}$）。
   - 用可学习投影 $Q, K \in \mathbb{R}^{h \times h}$ 计算全局特征自注意力 $(ZQ)(ZK)^\top \in \mathbb{R}^{n \times n}$；与标准 Transformer 不同，本文**不除以 $\sqrt{h}$，而是直接与最优元路径拓扑 $\tilde{A}$ 做逐元素哈达玛积 $\odot$**（式 2）：
     $$\tilde{A}_2 = \operatorname{LapNorm}\!\Big(\operatorname{softmax}\big((ZQ)(ZK)^\top \odot \tilde{A}\big)\Big)$$
   - **设计直觉与理论支撑**：$\odot$ 相当于执行**特征邻居与拓扑邻居的交集稀疏化（neighbor-set intersection）**——仅在元路径拓扑和特征空间同时认可的邻居间传递消息，类似“可学习定向删边”。附录 Theorem 12 证明该操作降低传播图最大度 $\Delta(\tilde{A}) \le \Delta(A)$，结合 Theorem 2 的 PAC-Bayes 泛化界可直接收紧误差上界。
   - 随后在一致性拓扑 $\tilde{A}_2$ 上生成最终节点嵌入：$H = \operatorname{LeakyReLU}(\tilde{A}_2 Z W_2) \in \mathbb{R}^{n \times h}$（$W_2 \in \mathbb{R}^{h \times h}$）。

3. **阶段三：标签分布预测与端到端优化（Sec 4.3）**
   - 通过线性变换与 Softmax 输出目标节点的 $q$ 类标签分布：$\hat{Y} = \operatorname{softmax}(\tilde{A}_2 H W_3) \in [0, 1]^{n \times q}$（注：正文 Sec 4.3 与图 2 均写作 $\tilde{A}_2 H W_3$，附录 Algorithm 1 第 16 行写作 $\tilde{A} H W_3$）。
   - **参数规模（Sec 6.3）**：拓扑同构化阶段含 $knf + k^2 f$ 个参数（关于目标节点数 $n$ 为 $O(n)$），第二阶段特征注意力与 GCN 同为 $O(1)$，整体参数复杂度为 $O(n)$。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：预测每个目标节点 $v_i$ 在 $q$ 个类别上的概率分布 $\hat{Y}_i = \{\hat{y}_{i,j}\}_{j=1}^q \in [0, 1]^q$，满足 $\sum_{j=1}^q \hat{y}_{i,j} = 1$。
- **训练目标与损失函数（Training Objective / Loss）**：端到端联合优化全部参数 $\{W_0^i\}_{i=1}^k, W_0', W_1, W_2, W_3, K, Q$（式 3）：
  $$\ell_{\text{HGDL}} = D_{\text{KL}}(Y \| \hat{Y}) - \gamma \cdot \Omega$$
  - **分布拟合项** $D_{\text{KL}}(Y \| \hat{Y}) = \sum_{i=1}^n \sum_{j=1}^q y_{i,j} \log \frac{y_{i,j}}{\hat{y}_{i,j}}$：最小化预测分布与真实标签分布之间的 KL 散度。
  - **注意力正则项** $-\gamma \cdot \Omega = -\gamma \sum_{i=1}^n D_{\text{KL}}(\Theta[i, :] \| U[1, k])$：注意**负号**——通过最大化每个节点在 $k$ 条元路径上的注意力分布与均匀分布 $U[1, k]$ 的 KL 距离，避免归一化邻接矩阵在较大隐层维度 $f$ 下初始化并停留在平凡的均匀注意力分布（Appendix H.1 Theorem 11 给出理论解释）；$\gamma$ 为权衡系数。
- **推理阶段输出方式（Inference）**：在直推式设定下，直接输出测试目标节点 $V_{t_\iota} \setminus V_{tr}$ 经 Softmax 归一化后的概率分布向量 $\hat{Y}_i$，不进行离散化 argmax。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（节点数 / 边数 / 类别数） | 数据形态（节点类型、元路径、目标特征与标签分布构造） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| **DRUG** | 生物医药网络（REDDA [34]） | 40,786 节点 / 1,737,890 边 / 4 类节点 / 28 类标签 | 节点：Drug(894)、Disease(454)、Protein(18,877)、Gene(20,561)；目标=**Drug**；特征=RDKit 由 SMILES 提取的 191 维化学指标；元路径=`dpd, dsd, dpgpd`；标签=药物关联的 28 个 MeSH 顶层疾病类别分布 | `8 : 1 : 1` |
| **ACM** | 学术引文网络（ArnetMiner [33]） | 20,200 节点 / 104,976 边 / 5 类节点 / 14 类标签 | 节点：Author(5,810)、Paper(12,499)、Subject(73)、Conference(14)、Affiliation(1,804)；目标=**Author**（抽取 1/3 作者）；特征=论文 1,903 维词袋；元路径=`apa, afa, apspa`；标签=14 个顶会/主题分布（KDD、SIGMOD、WWW 等） | `7 : 1 : 2` |
| **DBLP** | 学术引文网络（ArnetMiner [33]） | 27,325 节点 / 148,246 边 / 4 类节点 / 4 类标签 | 节点：Author(4,057)、Paper(14,328)、Term(8,920)、Conference(20)；目标=**Author**；特征=论文 8,920 维词袋；元路径=`apcpa, aptpa`；标签=4 个领域分布（Database、Data Mining、AI、IR） | `4 : 1 : 5`（因特征极丰富且仅 4 类，刻意缩减训练集占比） |
| **YELP** | 商业评论网络（Open-access Yelp） | 8,052,542 节点 / 7,905,197 边 / 4 类节点 / 9 类标签 | 节点：User(3,001)、Business(150,346)、Review(6,990,280)、Tip(908,915)；目标=**User**；特征=用户评论 19 维词袋；元路径=`urbru, utbtu`；标签=用户点评商铺在 9 档评分 `{1, 1.5, ..., 5}` 上的归一化分布 | `8 : 1 : 1` |
| **URBAN** | 城市功能区网络（波尔图 OSM + 出租车轨迹 [1]） | 1,434 节点 / 42,857 边 / 4 类节点 / 10 类标签 | 将波尔图划为 30×80 网格，统计 22,208 个 POI 并经 Louvain 分为 4 类节点（Nature Residence 622、Comprehensive Service 449、Green Leisure 202、Transit Junction 161），出租车同目的地建边；目标=**Nature Residence**；特征=155 维（具体构造文中未详述）；元路径=`rsr, rlr, rtr`；标签=10 类城市功能 POI 分布 | `5 : 3 : 2` |

> 补充说明：所有 5 个数据集均由作者基于已有异质图或公开城市数据加工出**真实节点标签分布**（因此前不存在带真实标签分布的异质图基准）；且在实验中仅使用目标节点的内容特征。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义（真实分布 $y$ 与预测分布 $\hat{y}$） | 评估维度 |
| :--- | :---: | :--- | :--- |
| **Cosine Distance (COD)** | ↓ | $\operatorname{COD}(y, \hat{y}) = 1 - \frac{y \cdot \hat{y}}{\|y\|\|\hat{y}\|}$（注：原文式 4 分子误印为 $y \cdot v$） | 分布方向夹角差异 |
| **Canberra Distance (CAD)** | ↓ | $\operatorname{CAD}(y, \hat{y}) = \sum_i \frac{|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$ | 相对逐分量绝对误差 |
| **Chebyshev Distance (CHD)** | ↓ | $\operatorname{CHD}(y, \hat{y}) = \max_i |y_i - \hat{y}_i|$ | 最大单类概率误差 |
| **Clark Distance (CLD)** | ↓ | $\operatorname{CLD}(y, \hat{y}) = \sqrt{\sum_i \frac{(y_i - \hat{y}_i)^2}{(y_i + \hat{y}_i)^2}}$ | 相对逐分量平方误差 |
| **Intersection Score (IND)** | ↑ | $\operatorname{IND}(y, \hat{y}) = \sum_i \min(y_i, \hat{y}_i)$ | 两分布重叠面积 / 相似度 |
| **KL Divergence (KL)** | ↓ | $\operatorname{KL}(y, \hat{y}) = \sum_i y_i \log \frac{y_i}{\hat{y}_i}$ | 信息论分布散度（与训练损失一致） |

> 统计口径：所有结果取 5 次重复实验均值 $\pm$ 标准差，并采用 90% 置信度的配对 $t$ 检验统计 Win/Tie/Lose 次数。

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines，均适配 KL 散度损失）**：
  - **主表异质图基线**：`GCN_KL`（单条最优元路径上的 vanilla GCN）、`HAN_KL`（经典反应式元路径注意力融合）、`SeHGNN_KL`（基于 Transformer 的反应式语义融合）。
  - **附录扩展基线（Table 13，DRUG & DBLP）**：`HINormer`（近期异质图 Transformer）与 `GLDL`（同构图 LDL 方法）。
  - **消融变体**：`HGDL_¬TH`（移除拓扑同构化，报告最优单路径）、`HGDL_¬transformer`（用 GCN 替代一致性图 Transformer）、`HGDL_ED`（用随机 Edge Dropout 替代一致性图 Transformer，主表 drop rate = `0.1`）。
- **关键实验设置**：
  - 5 次重复实验；基线默认学习率固定为 `0.005`（若无法收敛或需加速则调整）；启用早停（early stopping + patience）；HGDL 额外调优 LeakyReLU 负斜率与正则权重 $\gamma \in \{0, 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 0.1\}$。
  - 硬件环境：Checklist 仅说明可在单 GPU 机器上运行，具体 GPU 型号与显存文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2）**：
  - **整体显著领先**：在 5 个数据集 × 6 项指标 × 6 个对比模型的全部 **180 项**对比中，HGDL 显著赢得 **99 项**；在 COD、CHD、IND、KL 四项指标上平均赢得 20/30 项（在 DRUG、ACM、DBLP、URBAN 四个数据集上胜率达 **83%**）。
  - **KL 散度全线第一**：HGDL 在所有 5 个数据集的 KL 散度上均取得最优，平均较次优模型降低 **15%**（如 DRUG `0.392` vs `0.462`、ACM `0.753` vs `0.765`、DBLP `0.057` vs `0.070`、URBAN `1.340` vs `1.375`）。
  - **特殊现象分析**：(1) 在 YELP 上各模型表现相近，作者认为是因为 YELP 节点特征仅 19 维（全基准最低），特征信息匮乏限制了提升空间；(2) 在 CLD 指标上增益较小，作者通过 Fig. 4 证明小概率区间内 CLD 与 KL 散度存在单调权衡冲突区，因此以 KL 为目标训练时 CLD 未必同步最优。
  - **附录额外对比（Table 13）**：在 DRUG 与 DBLP 上，HGDL 全面优于 `HINormer`，且在绝大多数指标上优于或持平同构图 LDL 基线 `GLDL`。
- **消融实验（Ablation Study）**：
  - **三大变体均显著退化**：移除拓扑同构化（`HGDL_¬TH`）、用 GCN 替换图 Transformer（`HGDL_¬transformer`）或用随机删边替换（`HGDL_ED`）在 DRUG、ACM、DBLP、URBAN 上均劣于完整 HGDL。
  - **定向一致性交集 vs. 随机删边（Fig. 5）**：在 DRUG 和 ACM 上扫描不同删边率后发现，`HGDL_ED` 相比不删边的 `HGDL_¬transformer` 毫无 KL 改进，且高删边率下损失急剧恶化——说明 HGDL 生效的关键在于“**选对边**（特征与拓扑双一致）”，而非单纯稀疏化。
  - **单路径 vs. 主动融合（Fig. 3）**：HGDL 在全部 5 个数据集上均超过最优单条元路径（验证 Theorem 1），且各元路径信息量相近时（如 ACM）融合增益最明显。
- **效率与局限性分析**：
  - **运行效率（Table 14）**：100 epoch 训练耗时与 `GCN_KL` 处于同一量级，显著快于反应式异质图模型（例如 ACM 上 HGDL 仅需 `8.81s`，而 `HAN_KL` 需 `75s`、`SeHGNN_KL` 需 `75.25s`）。
  - **局限性**：(1) 拓扑同构化参数量与目标节点数呈线性关系 $O(n)$，在百万级目标节点（超大规模图）上可能面临显存与可扩展性挑战（本文最大目标节点数仅为 ACM 的 5,810）；(2) 仅依赖预定义元路径与目标节点特征，未利用非目标节点的属性信息；(3) 在 CAD/CLD 指标与低维特征图（YELP）上增益有限。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为第二章相关工作中“**异质图表示学习（主动式 vs. 反应式元路径融合）**”的代表性前沿文献（与 `HGT`、`HAN`、`SeHGNN` 形成对比），其“特征-拓扑一致性稀疏化”思想也可为第三章异质引文网络编码器设计提供启发。
- **可借鉴之处**：
  1. **主动式（Proactive）元路径融合的效率与效果优势**：在 `DBLP`/`ACM` 等学术异质图上，传统反应式模型（如 HAN、SeHGNN）需为每条元路径分别做嵌入计算，耗时近十倍；HGDL 先学拓扑权重再做单次图卷积，在学术图 `ACM` 上速度提升超 8 倍且精度更高，非常适合引文推荐中多关系（如 Paper-Author-Paper、Paper-Venue-Paper、Paper-Cite-Paper）的高效融合。
  2. **“特征注意力 $\odot$ 拓扑邻接矩阵”的一致性过滤机制**：在学术引文网络中，同一会议或同一作者关联的论文可能跨度极大（拓扑连通但语义无关），通过 `(ZQ)(ZK)^T ⊙ A` 对拓扑邻居做语义一致性过滤，既能抑制异质图中的噪声连边，又有明确的降度与收紧泛化界的理论解释。
  3. **多维分布评估视角**：如果引文推荐任务扩展到“预测论文跨学科主题分布”或“多候选引文的相关性软分布”，本文的 KL 散度 + 负 KL 注意力防坍缩正则化，以及 6 项分布指标对比框架非常值得直接复用。
- **批判性思考与可改进点**：
  1. **直推式与 $O(n)$ 参数矩阵限制归纳泛化**：$W_0^i \in \mathbb{R}^{n \times f}$ 直接绑定目标节点数 $n$，且 $(ZQ)(ZK)^\top$ 构成 $n \times n$ 稠密矩阵，这导致 HGDL 只能做直推式学习且难以直接扩展到像 `ogbn-arxiv`（16.9 万论文）或全量 `DBLP` 这样目标节点数达十万/百万级的引文推荐图（文中 `YELP` 虽有 805 万总节点，但目标节点 `User` 仅有 3,001 个）。
  2. **丢弃了非目标节点特征**：学术图中论文、作者、会议、关键词往往各有丰富文本或元数据特征，HGDL 仅使用目标节点特征，在异质信息丰富的引文场景下存在信息浪费。
  3. **元路径仍需人工预定义**：虽然实现了自动加权融合，但候选元路径集合 $\mathbb{P}$ 仍依赖人工预先指定，且未与无元路径的端到端异质图模型（如 HGT）在主表中直接对比。
