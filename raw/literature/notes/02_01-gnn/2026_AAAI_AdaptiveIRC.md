# Adaptive Initial Residual Connections for GNNs with Theoretical Guarantees

> **中文译名**：带理论保证的图神经网络自适应初始残差连接 **作者与机构**：Mohammad Shirzadi, Ali Safarpoor Dehkordi, Ahad N. Zehmakan（School of Computing, Australian National University, Canberra, Australia） **发表会议 / 年份**：AAAI 2026（The Fortieth AAAI Conference on Artificial Intelligence, pp. 25392–25400；完整证明版见 arXiv:2511.06598） **研究标签**：`GNN` `Oversmoothing` `Initial Residual Connections` `Heterophilic Graphs` `Theoretical Guarantee` **代码 / 项目主页**：https://github.com/aSafarpoor/AdaptiveIRC **一句话总结（TL;DR）**：针对深层 GNN 过平滑与现有静态残差难以适配异配图的问题，本文提出节点级自适应初始残差连接（Adaptive IRC）及其免学习的 PageRank 启发式变体，首次在带非线性激活函数的设置下严格证明了嵌入 Dirichlet 能量存在正下界，并在 9 个同配/异配基准图上展现出优异的节点分类精度与深层稳定性。

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景

* **消息传递范式**：神经消息传递（Neural Message Passing）是现代图表示学习的核心机制，GCN、GraphSAGE、GAT 等主流 GNN 通过迭代聚合邻域信息与特征变换学习节点嵌入，广泛应用于交通预测、流行病分析、经济预测和社交网络分析等领域。

* **过平滑与残差连接**：随着网络层数加深，反复的邻域平均（拉普拉斯平滑）会导致连通图中的节点嵌入趋于一致、丧失判别力，即过平滑（Oversmoothing）**问题（甚至在浅层网络中也可能出现）。将初始节点特征加入每层聚合结果的**初始残差连接（Initial Residual Connections, IRC）是缓解过平滑的主流手段之一（如 APPNP、GCNII）。

### 1.2 动机与现有方法局限（Motivation & Gap）

* **痛点 1（静态 IRC 缺乏节点级适配能力）**：现有 IRC 方法（如 GCNII、Scholkemper et al. 2025）通常将残差强度设为所有节点共享的固定标量超参数（Static IRC），无法针对不同节点动态权衡“邻域信息”与“自身初始特征”，这在相邻节点常属不同类别的异配图（Heterophilic Graphs）上表现尤为受限。

* **痛点 2（现有自适应 IRC 复杂度高且缺乏理论保证）**：先前的动态自适应 IRC（如 DRGCN, Zhang et al. 2023）为每一层学习独立的节点残差权重，参数复杂度较高，且仅在实验上观察到缓解过平滑的效果，缺乏严格的数学证明。

* **痛点 3（现有理论分析未覆盖非线性激活函数，且单一秩指标不足）**：此前针对静态 IRC 的理论证明（Scholkemper et al. 2025）仅适用于**无非线性激活函数**的纯线性情形；此外，仅靠嵌入矩阵的数值秩（rank）不足以诊断过平滑（微小差异可能维持满秩，但有效秩已坍缩），需要结合连续量化的 **Dirichlet 能量（Dirichlet Energy）** 进行更可靠的刻画。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）

* **核心研究问题**：设计一种低复杂度的节点级自适应初始残差消息传递框架 $\mathbf{H}^{(\ell+1)} = \sigma\big(\boldsymbol{\Lambda}\mathcal{A}\mathbf{H}^{(\ell)}\mathbf{W}^{(\ell)} + (\mathbf{I} - \boldsymbol{\Lambda})\mathbf{H}^{(0)}\mathbf{\Theta}^{(\ell)}\big)$，在理论上回答其是否能同时保证嵌入矩阵秩不变性与带非线性激活函数下的非零 Dirichlet 能量下界，并在实验中验证其对同配/异配图及深层架构的有效性与高效性。

* **主要贡献**：

  1. **严格的理论保证**：证明了简化线性 Adaptive IRC 收敛至解析稳态且全程严格保持初始特征矩阵的秩（Theorem 1）；进一步证明了在包含非线性激活函数（如 Leaky ReLU）与逐层权重矩阵的完整设置下，节点嵌入的 Dirichlet 能量始终存在严格大于 $0$ 的下界（Theorem 2）。作为特例（$\boldsymbol{\Lambda} = \beta\mathbf{I}$），该结果也首次为**带激活函数的静态 IRC** 提供了防过平滑理论保证。

  2. **显著提升的 GNN 性能与深度稳定性**：在 9 个同配与异配节点分类基准上，Adaptive IRC 整体优于经典及 SOTA GNN，尤其在异配图上相比静态残差模型 GCNII 最高提升达 $28.8\%$，且网络深度增至 16 层时仍保持稳定高准确率。

  3. **免学习的 PageRank 启发式变体**：基于小规模合成图上发现的“节点中心性与最优残差强度正相关”规律，提出基于 PageRank 分数直接启发式分配残差强度的非学习变体，无需优化残差参数即可大幅降低训练开销，且平均分类性能与可学习版本相当甚至更优。

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）

* **输入数据类型与形态**：

  * **无向加权图** $G = (V, E, \mathbf{A})$：节点集合 $V = \{1, 2, \dots, n\}$（$\vert{}V\vert{} = n$），边集合 $E$，边权矩阵 $\mathbf{A} \in \mathbb{R}^{n \times n}$（若边 $(i, j)$ 存在则 $[\mathbf{A}]_{ij} = a_{ij}$，否则为 $0$），节点 $i$ 的一跳邻域记为 $N_i = \{j \in V \mid (i, j) \in E\}$。

  * **初始节点特征矩阵** $\mathbf{X} \in \mathbb{R}^{n \times d}$（输入层记为 $\mathbf{H}^{(0)} \in \mathbb{R}^{n \times d_0}$）：每个节点 $i$ 对应一个 $1 \times d$ 的特征向量 $\mathbf{x}_i$。

* **输入构造与预处理**：

  * 计算对角度矩阵 $\mathbf{D} \in \mathbb{R}^{n \times n}$，其中 $[\mathbf{D}]_{ii} := d_i = \sum_{j \in V} a_{ij}$。

  * 构造对称**归一化邻接矩阵** $\mathcal{A} := \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$（最大特征值为 $1$，谱范数 $\Vert{}\mathcal{A}\Vert{}_2 = 1$）与**归一化拉普拉斯矩阵** $\mathcal{L} = \mathbf{D}^{-1/2}(\mathbf{D} - \mathbf{A})\mathbf{D}^{-1/2} = \mathbf{I} - \mathcal{A}$（特征值位于 $[0, 2]$）。

  * 对于 PageRank 启发式变体，预处理阶段还需在图 $G$ 上计算全部节点的 PageRank 中心性得分。

### 2.2 整体处理流程（Overall Pipeline）

Adaptive IRC 首先通过可学习特征映射或 PageRank 启发式规则为每个节点确定跨层共享的个性化残差强度对角矩阵 $\boldsymbol{\Lambda}$，随后在每一层消息传递中，按 $\boldsymbol{\Lambda}$ 与 $\mathbf{I} - \boldsymbol{\Lambda}$ 对“邻域聚合变换”和“初始特征残差投影”进行节点级加权融合，并施加非线性激活函数，最终输出具备高判别力的深层节点嵌入。

```
flowchart LR
    A["输入: 图 G=(V,E,A) 与初始特征 H^(0)"] --> B["图预处理: 计算归一化邻接矩阵 A_norm"]
    A --> C{"残差强度矩阵 Lambda 生成"}
    C -->|"Learnable 变体"| C1["共享线性层 + Sigmoid: diag(sigma(H^(0) W_att))"]
    C -->|"PageRank 变体"| C2["计算全图 PageRank: Top-k% 赋 lambda_max, 其余赋 lambda_min"]
    B --> D["第 l 层 Adaptive IRC 消息传递"]
    C1 --> D
    C2 --> D
    A -->|"初始特征跳连 H^(0) Theta^(l)"| D
    D -->|"迭代 L 层"| E["最终节点嵌入 H^(L) 与节点分类预测"]

```

1. **阶段一：个性化残差强度矩阵** $\boldsymbol{\Lambda}$ **生成（跨层共享）**

   * 定义对角矩阵 $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \lambda_2, \dots, \lambda_n)$，其中 $\lambda_i \in (0, 1)$ 控制节点 $i$ 分配给邻域聚合的权重（$1 - \lambda_i$ 为保留自身初始特征的权重），记 $\lambda_{\min} = \min_i \lambda_i, \lambda_{\max} = \max_i \lambda_i$。该设计受 **Friedkin-Johnsen 观点动力学模型**启发，且所有层共享同一 $\boldsymbol{\Lambda}$ 以降低参数量。

   * **变体 A — 可学习自适应 IRC（Learnable Adaptive IRC）**：为保证对未见节点（unseen nodes）的泛化能力，不直接为每个节点学习孤立标量，而是由初始特征经共享线性层和 Sigmoid 生成：
     

     $$
     \boldsymbol{\Lambda} = \operatorname{diag}\Big(\sigma\big(\mathbf{H}^{(0)}\mathbf{W}_{\text{att}}\big)\Big), \quad \mathbf{W}_{\text{att}} \in \mathbb{R}^{d_0 \times 1}
     $$

   * **变体 B — PageRank 启发式自适应 IRC（PageRank-based Adaptive IRC）**：计算所有节点的 PageRank 值，将排名前 $k\%$（$k \in \{5, 7, 10\}$）的高中心性节点赋予较高的固定值 $\lambda_{\max}$，其余节点赋予较低的固定值 $\lambda_{\min}$，免除残差参数学习开销。

2. **阶段二：多层 Adaptive IRC 消息传递**

   * 第 $\ell$ 层到第 $\ell+1$ 层的更新规则（论文式 (1)）：
     

     $$
     \mathbf{H}^{(\ell+1)} = \sigma\Big(\boldsymbol{\Lambda} \mathcal{A} \mathbf{H}^{(\ell)} \mathbf{W}^{(\ell)} + (\mathbf{I} - \boldsymbol{\Lambda}) \mathbf{H}^{(0)} \mathbf{\Theta}^{(\ell)}\Big)
     $$

     
     其中 $\mathbf{H}^{(\ell)} \in \mathbb{R}^{n \times d_\ell}$ 为当前层嵌入，$\mathbf{W}^{(\ell)}$ 与 $\mathbf{\Theta}^{(\ell)}$ 为第 $\ell$ 层可学习权重矩阵（注：论文第 3 页记为 $\mathbf{W}^{(\ell)}, \mathbf{\Theta}^{(\ell)} \in \mathbb{R}^{d_\ell \times d_{\ell+1}}$，而在第 5 页时间复杂度分析中指出 $\mathbf{H}^{(0)}\mathbf{\Theta}^{(\ell)}$ 开销为 $O(n d_0 d_{\ell+1})$，即 $\mathbf{\Theta}^{(\ell)}$ 实际将 $d_0$ 维初始特征投影至 $d_{\ell+1}$ 维），$\sigma(\cdot)$ 为逐元素非线性激活函数（如 ReLU、Leaky ReLU 或 Sigmoid）。

   * **特例退化**：当 $\boldsymbol{\Lambda} = \mathbf{I}$ 时退化为 vanilla GCN；当 $\boldsymbol{\Lambda} = \beta\mathbf{I}$ 时退化为静态 IRC。

   * **时间复杂度**：单层计算包含稀疏聚合 $O(\vert{}E\vert{}d_\ell)$、邻域嵌入变换 $O(nd_\ell d_{\ell+1})$ 与初始残差投影 $O(nd_0 d_{\ell+1})$（对角缩放 $O(nd_\ell)$ 可忽略）；统一维度 $d$ 时总复杂度为 $O(\vert{}E\vert{}d + nd^2)$，与 vanilla GCN 保持同阶。

3. **阶段三：理论防过平滑保证（Theoretical Foundations）**

   * **秩保持（Theorem 1，无激活与线性变换的简化形式** $\mathbf{H}^{(\ell+1)} = \boldsymbol{\Lambda}\mathcal{A}\mathbf{H}^{(\ell)} + (\mathbf{I}-\boldsymbol{\Lambda})\mathbf{H}^{(0)}$**）**：由 $\rho(\boldsymbol{\Lambda}\mathcal{A}) \le \Vert{}\boldsymbol{\Lambda}\Vert{}_2\Vert{}\mathcal{A}\Vert{}_2 < 1$ 保证 Neumann 级数收敛，极限状态为 $\lim_{\ell\to\infty}\mathbf{H}^{(\ell)} = (\mathbf{I}-\boldsymbol{\Lambda}\mathcal{A})^{-1}(\mathbf{I}-\boldsymbol{\Lambda})\mathbf{H}^{(0)}$，且因 $\mathbf{I}-\boldsymbol{\Lambda}$ 与 $(\mathbf{I}-\boldsymbol{\Lambda}\mathcal{A})^{-1}$ 均可逆，对所有 $\ell \in \mathbb{N}$ 严格保持 $\operatorname{rank}(\mathbf{H}^{(\ell)}) = \operatorname{rank}(\mathbf{H}^{(0)})$。

   * **Dirichlet 能量非零下界（Theorem 2，含非线性激活与逐层权重）**：在初始能量 $\mathcal{E}(\mathbf{H}^{(0)}) > 0$、权重最小非零奇异值平方存在一致正下界 $\bar{\sigma}_r(\mathbf{W}), \bar{\sigma}_r(\mathbf{\Theta}) > \epsilon$、$\lambda_{\min} \ge \delta, \lambda_{\max} \le 1 - \delta'$、激活函数满足能量保持性质 $\mathcal{E}(\sigma(\mathbf{f})) \ge \alpha^2\mathcal{E}(\mathbf{f})$（Lemma 3 证明负斜率 $0<\alpha<1$ 的 Leaky ReLU 满足）以及行列空间与边差分正对齐假设（Property 2: $\operatorname{tr}(\mathbf{X}^\top\mathcal{L}\mathbf{Y}) \ge 0$）下，任意深度均有：
     

     $$
     \mathcal{E}(\mathbf{H}^{(\ell+1)}) \ge \frac{\zeta \bar{\sigma}_r(\mathbf{\Theta})}{1 - \eta \bar{\sigma}_r(\mathbf{W})} \mathcal{E}(\mathbf{H}^{(0)}) > 0
     $$

     
     其中 $\eta := \alpha^2 \lambda_{\min}^2 \sigma_r^2(\mathcal{A})$，$\zeta := \alpha^2 (1 - \lambda_{\max})^2$（当 $\eta\bar{\sigma}_r(\mathbf{W}) < 1$ 时收敛给出上述下界；若 $\ge 1$ 则下界随 $\ell \to \infty$ 发散，结论显然成立）。

### 2.3 预测目标是什么（Prediction Target & Objective）

* **模型预测目标（Prediction Target / Output）**：下游任务为**节点分类（Node Classification）**，即基于最终层节点嵌入 $\mathbf{H}^{(L)}$ 预测图中每个节点的类别标签；在过平滑分析实验中则直接输出各层节点嵌入矩阵 $\mathbf{H}^{(\ell)}$ 以计算 Dirichlet 能量与二维分布。

* **训练目标与损失函数（Training Objective / Loss）**：使用 Adam 优化器对网络权重矩阵 $\mathbf{W}^{(\ell)}, \mathbf{\Theta}^{(\ell)}$（以及 Learnable 变体中的 $\mathbf{W}_{\text{att}}$）进行端到端有监督/半监督节点分类训练；**文中未明确说明具体的损失函数公式与最终分类头结构**。PageRank-based 变体的残差强度矩阵 $\boldsymbol{\Lambda}$ 为免学习（Non-learnable）启发式赋值，仅训练消息传递权重。

* **推理阶段输出方式（Inference）**：在测试节点上，Learnable 变体利用共享权重 $\mathbf{W}_{\text{att}}$ 根据初始特征动态计算 $\boldsymbol{\Lambda}$，PageRank 变体依据 PageRank 排序查表赋值 $\boldsymbol{\Lambda}$，前向通过多层 Adaptive IRC 输出节点分类预测（具体解码细节文中未明确说明）。

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） | 
| ----- | ----- | ----- | ----- | ----- | 
| **Synthetic SBM Graph** | 合成随机块模型无向图（参照 Wang et al. 2022; Wu et al. 2022） | 200 个节点，2 个等规模类别（各 100 节点） | 节点具有 2 维正态分布特征（标准差均为 2，均值分别为 $\mu_1=-0.5, \mu_2=0.5$）；同配连边：类内概率 $p=0.2$，类间概率 $q=0.05$ | 仅用于前向传播嵌入演化与能量衰减分析，无分类划分 | 
| **Cora** | 学术引文网络（McCallum et al. 2000） | 具体节点/边/特征数文中未明确说明 | 同配图（同配率 $H = 0.83$），节点附带特征向量与类别标签，用于节点分类 | 遵循 `torch-geometric` 默认划分（10 次实验使用不同划分与 10 次随机初始化） | 
| **CiteSeer** | 学术引文网络（Sen et al. 2008） | 具体节点/边/特征数文中未明确说明 | 同配图（同配率 $H = 0.71$），节点特征与类别标签，用于节点分类 | 遵循 `torch-geometric` 默认划分（10 次实验） | 
| **Pubmed** | 生物医学引文网络（Namata et al. 2012） | 具体节点/边/特征数文中未明确说明 | 同配图（同配率 $H = 0.79$），节点特征与类别标签，用于节点分类 | 遵循 `torch-geometric` 默认划分（10 次实验） | 
| **Texas / Wisconsin / Cornell** | WebKB 网页链接网络 | 具体节点/边/特征数文中未明确说明 | 强异配图（同配率分别为 $H = 0.11 / 0.21 / 0.30$），节点为网页特征与类别标签，用于节点分类 | 遵循 `torch-geometric` 默认划分（10 次实验） | 
| **Chameleon / Squirrel** | 维基百科页面网络（Rozemberczki et al. 2021） | 具体节点/边/特征数文中未明确说明 | 异配图（同配率分别为 $H = 0.23 / 0.22$），节点为页面特征与类别标签，用于节点分类 | 遵循 `torch-geometric` 默认划分（10 次实验） | 
| **Actor** | 演员共现网络（Tang et al. 2009） | 具体节点/边/特征数文中未明确说明 | 异配图（同配率 $H = 0.24$），节点为演员特征与类别标签，用于节点分类 | 遵循 `torch-geometric` 默认划分（10 次实验） | 

> 补充说明：所有真实图数据集的具体节点数、边数、特征维度与类别数在论文正文中均未列表披露；所有实验均采用 10 次随机权重初始化，并在 Table 1 标题中说明 10 次实验使用了不同的 train/validation/test 划分（依托 `torch-geometric` 默认接口）。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 | 
| ----- | ----- | ----- | ----- | 
| **Dirichlet Energy（**$\mathcal{E}(\mathbf{X})$**）** | 保持非零下界（远离 0 为优） | $\mathcal{E}(\mathbf{X}) = \operatorname{tr}(\mathbf{X}^\top\mathcal{L}\mathbf{X}) = \frac{1}{2}\sum_{(i,j)\in E} a_{ij}\left\Vert{}\frac{\mathbf{x}_i}{\sqrt{1+d_i}} - \frac{\mathbf{x}_j}{\sqrt{1+d_j}}\right\Vert{}_2^2$，在 Fig. 2 中以对数尺度随网络层数（0–100 层）绘制 | 过平滑缓解能力 / 特征判别力保持 | 
| **Test Accuracy（%）** | ↑ | 10 次独立实验测试集节点分类准确率的均值与标准差（Mean $\pm$ Std） | 下游节点分类精度与跨深度稳定性 | 
| **2D 嵌入可视化分布** | 定性（簇分离不坍缩） | 在合成 SBM 图的 0、2、4、16 层绘制 2 维节点嵌入散点分布（Fig. 1） | 嵌入空间秩坍缩与类别可分性 | 

### 3.3 对比基线与实验设置（Baselines & Setup）

* **对比基线（Baselines）**：

  * **经典消息传递与残差 GNN**：GCN (2017)、GAT (2018)、SGC (2019)、GraphSAGE-max / GraphSAGE-mean (2017)、Mixhop (2019)、JKNet (2018)、GCNII (2020b)。

  * **SOTA 架构**：GraphGPS (2022，图 Transformer)、DirGNN (2024，有向边异配图 GNN)。

* **关键实验设置**：

  * 优化器：Adam；学习率 $\text{lr} \in \{10^{-2}, 10^{-3}\}$；权重衰减 $10^{-4}$；Dropout 率 $0.4$。

  * 架构超参：隐藏层维度 $\in \{64, 128\}$；主实验隐藏层数 $\in \{2, 4\}$；PageRank 变体超参 $k \in \{5, 7, 10\}$，$\lambda_{\max} \in \{0.6, 0.7, 0.8\}$，$\lambda_{\min} \in \{0.1, 0.2, 0.3\}$。

  * 深度实验（2–16 层）：5 层及以内为各模型单独精调最优超参；超过 5 层直接沿用 5 层最优超参。PubMed 在深层（第 5→6 层）采用 batch training。硬件设备与训练轮数文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）

* **主实验结果（Table 1，节点分类）**：

  * **全面领先**：在 9 个数据集中，Adaptive IRC 在 **8 个数据集**上取得最优或次优（除 Actor 外全面超越基线）。其中 **PageRank-based** 拿下 **6 个第一**（Cora `80.7±0.4`、CiteSeer `70.2±0.4`、Pubmed `77.4±0.6`、Cornell `72.4±5.7`、Chameleon `65.0±2.0`、Squirrel `49.0±2.2`）和 **1 个第二**（Texas `77.0±6.8`，仅次于 DirGNN 的 `84.6±6.1`）；**Learnable** 拿下 **1 个第一**（Wisconsin `82.4±4.7`）和 **4 个第二**（Cora `80.1±1.0`、CiteSeer `69.3±0.6`、Chameleon `64.1±1.1`、Squirrel `47.7±2.2`）。

  * **异配图大幅超越静态残差（GCNII）**：PageRank-based Adaptive IRC 相比静态残差 GCNII，在 Texas、Wisconsin、Cornell、Chameleon、Squirrel 上分别提升了 **+17.5%、+18.6%、+25.4%、+28.8%、+20.2%**（仅在 Actor 上为 **-1.4%**）。

  * **Actor 数据集分析**：浅层设置下 DirGNN（`36.6±0.8`）和 Mixhop（`36.2±1.0`）高于 Adaptive IRC（`34.2` / `33.8`），但深度超过 5 层后 Adaptive IRC 反超基线（Fig. 3）。

* **过平滑缓解与深层鲁棒性（Fig. 1–3）**：

  * 在合成 SBM 图上，GCN 仅 2–4 层即坍缩成单点，100 层时 GCN 的 Dirichlet 能量骤降至 $\approx 10^{-38}$、GraphSAGE 降至 $\approx 10^{-14}$；而 Learnable Adaptive IRC 在 16 层仍清晰分离两类簇，100 层时 Dirichlet 能量始终维持在 $10^{-2}$ 以上。

  * 在 9 个真实图的 2–16 层深度曲线中，绝大多数基线超过 4 层即出现明显退化，而 Adaptive IRC 两种变体均能维持平稳高精度（PubMed 在第 5→6 层所有模型统一跳降，作者归因于深层启用 batch training）。

* **变体对比 / 消融分析（Learnable vs. PageRank-based）**：

  * 令人意外的是，免学习的 **PageRank-based 变体在 9 个数据集中有 7 个平均精度超过 Learnable 变体**（仅 Wisconsin 和 Actor 略低于 Learnable），验证了“高中心性节点赋予更大残差权重”这一结构启发式的有效性，同时省去了残差权重学习的优化负担。

* **效率 / 局限性分析**：

  * **理论复杂度**：单层 $O(\vert{}E\vert{}d + nd^2)$，与 vanilla GCN 同阶；但文中未报告各模型在真实数据集上的实际运行时间或显存开销对比表。

  * **未来方向与局限**：作者指出，面向结构相似节点组共享残差强度的免学习策略具有进一步探索价值；此外，理论证明依赖 Property 2 的边差分正对齐假设，该假设在强异配图上可能并不严格成立。

## 四、个人思考与毕业论文关联（Thesis Relevance）

* **毕业论文对应位置**：可作为毕业论文第二章相关工作（图神经网络表示学习 / 深层图编码器防过平滑与异配图建模）的参考，或在构建引文网络（如 `PubMed`、`DBLP`、`ogbn-arxiv`）的图表示增强模块时作为轻量级残差基线。

* **可借鉴之处**：

  1. **PageRank 启发式节点级残差分配**：在大型学术引文网络（如 `ogbn-arxiv`、`DBLP`）中，高被引枢纽论文（高 PageRank 节点）往往跨主题连接大量不同子领域的论文，极易在多层消息传递中被噪声邻居“稀释”。直接依据节点中心性为枢纽论文分配差异化的初始语义特征（如 SciBERT/SPECTER 文本向量）保留权重，既几乎零额外训练开销，又能有效防止论文语义表示在图传播中过平滑。

  2. **跨层共享 + 特征驱动的归纳式门控**：$\boldsymbol{\Lambda} = \operatorname{diag}(\sigma(\mathbf{H}^{(0)}\mathbf{W}_{\text{att}}))$ 仅增加 $d_0$ 个参数即可支持未见新论文（冷启动/归纳推理场景），非常适合新发表论文的引文推荐场景。

* **批判性思考与可改进点**：

  1. **理论假设与异配实验存在轻微张力**：Theorem 2 依赖 Property 2（$\operatorname{tr}(\mathbf{X}^\top\mathcal{L}\mathbf{Y}) \ge 0$），作者亦承认其带有一定同配直觉，但实验最大亮点恰恰在强异配图上；后续若将该方法迁移至异质引文图（含论文-作者-会议多类型节点与跨领域弱同配引用），需进一步检验负相关邻域下的稳定性。

  2. **PageRank 二值分段过于粗糙**：目前仅以 Top-$k\%$ 硬阈值切分为 $\lambda_{\max}$ 和 $\lambda_{\min}$ 两档，且 $k, \lambda_{\max}, \lambda_{\min}$ 仍需网格搜索调优；可考虑将其平滑化为基于 PageRank 分位数的连续映射，或结合节点局部同配度/文本相似度动态调整。

  3. **缺少实测效率对比与大图验证**：实验仅在中小规模节点分类基准上进行，缺乏 `ogbn-arxiv` 等大规模图上的可扩展性及真实 wall-clock 时间对比，实际用于百万级引文图时需补充验证。