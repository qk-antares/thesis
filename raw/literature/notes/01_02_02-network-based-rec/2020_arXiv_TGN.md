# Temporal Graph Networks for Deep Learning on Dynamic Graphs

> **中文译名**：用于动态图深度学习的时序图网络（Temporal Graph Networks, TGN）
> **作者与机构**：Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, Michael Bronstein (Twitter)
> **发表会议 / 年份**：arXiv 2020（预印本：`arXiv:2006.10637v3 [cs.LG]`，2020 年 10 月）
> **研究标签**：`动态图深度学习` `连续时间动态图 (CTDG)` `时序图神经网络` `节点记忆模块` `链接预测`
> **PDF 原文备份**：[2020_arXiv_TGN.pdf](../gnn-pdf/2020_arXiv_TGN.pdf)
> **代码 / 项目主页**：文中未提供具体链接（Appendix A.4 仅声明将公开复现代码）
> **一句话总结（TL;DR）**：本文提出面向连续时间动态图（CTDG）的通用归纳式框架 **Temporal Graph Networks（TGN）**，通过结合**节点级长期记忆模块（Memory）**、**基于 Raw Message Store 的延迟更新并行训练策略**以及**局部时间图注意力嵌入模块**，同时解决了“记忆陈旧”与计算效率瓶颈，在多数据集的直推/归纳未来边预测与动态节点分类上全面达到 SOTA，且单 epoch 训练速度比 TGAT 快高达 30 倍。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 图神经网络（GNN）在社交网络、推荐系统、生物交互网络与粒子物理等关系建模领域取得了广泛成功，但绝大多数 GNN 假设底层图结构与特征是**静态（static）**的。
- 现实世界中的交互系统通常是**动态（dynamic）**的，其节点/边特征与拓扑连接会随时间不断演化。直接把静态图方法套用于动态图会丢失时序演化规律，已被证明是次优的（sub-optimal）。
- 动态图主要有两种建模范式：
  1. **离散时间动态图（Discrete-Time Dynamic Graphs, DTDG）**：按固定时间间隔采样的静态图快照（snapshots）序列。
  2. **连续时间动态图（Continuous-Time Dynamic Graphs, CTDG）**：更通用的表达形式，将图演化建模为带时间戳的事件列表，涵盖边的增删、节点增删以及节点/边特征变化。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（离散快照难以刻画连续细粒度交互）**：早期动态图深度学习方法大多局限于 DTDG，无法自然处理社交网络等连续时间、新节点持续涌现的真实场景。
- **痛点 2（现有 CTDG 方法在“记忆陈旧”与“高计算成本/短视”之间顾此失彼）**：
  - **基于序列记忆的方法（如 Jodie、DyRep）**：在交互发生时用 RNN 更新源/目标节点的记忆，但生成节点嵌入时缺乏 GNN 式的图邻域聚合机制。当节点长期不活跃时，其状态无法借助近期活跃邻居刷新，导致**记忆陈旧问题（memory staleness problem）**，同时限制了表达能力。
  - **纯图注意力方法（如 TGAT）**：放弃了节点记忆，完全依赖多层时间图注意力聚合历史多跳邻居，虽然不依赖递归状态，但难以捕获超长时程依赖，且必须堆叠多层（如 2 层、每层采样 20 个邻居）才能有效，导致计算开销极高。
- **痛点 3（时序一致性、信息泄漏与梯度回传矛盾）**：在带图聚合的动态图批处理训练中，Jodie 的 `t-batch` 无法满足图聚合下的时序一致性；若先用当前 batch 交互更新记忆再预测同 batch 交互，会引发**信息泄漏（information leakage）**；若预测之后再更新记忆，则记忆相关模块不会影响当前损失，从而**无法获得梯度（no gradient）**。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：
  - 将连续时间动态（多重）图形式化为按时间戳排序的事件流 $\mathcal{G} = \{x(t_1), x(t_2), \dots\}$（$0 \le t_1 \le t_2 \le \dots$），其中事件 $x(t)$ 主要分为两类（Appendix A.1 补充支持边/节点删除事件）：
    1. **节点级事件（Node-wise event）** $\mathbf{v}_i(t)$：若节点 $i$ 首次出现则以特征 $\mathbf{v}$ 创建该节点，否则更新其特征；
    2. **交互事件（Interaction event）** $\mathbf{e}_{ij}(t)$：节点 $i$ 与 $j$ 之间的有向时间边（允许同对节点存在多条时间边，故为多重图 multigraph）。
  - 记时刻 $t$ 的图快照为 $\mathcal{G}(t) = (\mathcal{V}[0, t], \mathcal{E}[0, t])$，包含 $n(t)$ 个节点；$\mathcal{N}_i^k([0, t])$ 表示时间区间 $[0, t]$ 内节点 $i$ 的 $k$-hop 时间邻域。
  - 目标是构建一个通用的连续时间动态图编码器 $\text{TGN}$，在任意时刻 $t$ 输出图节点的动态嵌入 $\mathbf{Z}(t) = (\mathbf{z}_1(t), \dots, \mathbf{z}_{n(t)}(t))$，供下游解码器完成预测任务。
- **主要贡献**：
  1. 提出通用归纳式框架 **Temporal Graph Networks（TGN）**，统一了**节点记忆机制**与**时间图聚合模块**，并证明 Jodie、TGAT、DyRep 等既有 CTDG 模型以及静态 Graph Networks（除全局块外）均可作为 TGN 的特例。
  2. 设计了基于 **Raw Message Store** 的并行批处理训练算法：将交互引发的记忆更新延迟到后续 batch 执行，既消除信息泄漏又打通了记忆相关模块的梯度通路，在保持时序依赖的同时实现高效并行计算。
  3. 对记忆模块、嵌入模块、消息聚合器、图卷积层数与邻域采样策略进行了系统消融实验，揭示了速度与精度权衡规律，发现结合记忆后仅需 1 层图注意力即可达到最优效果，比 TGAT 每 epoch 快高达 $30\times$。
  4. 在直推式与归纳式未来边预测以及动态节点分类任务上全面刷新了三个数据集的 SOTA 指标。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - 按时间顺序组织的连续时间事件流 $\mathcal{G} = \{x(t_1), x(t_2), \dots\}$，训练/验证/测试时切分为时间有序的交互批次（batch），每批次默认包含 200 条交互事件 $(i, j, \mathbf{e}_{ij}(t), t)$。
  - **节点记忆状态**：每个已见节点 $i$ 维护一个压缩历史信息的记忆向量 $\mathbf{s}_i(t) \in \mathbb{R}^{d_s}$（实验配置 $d_s = 172$），新节点首次出现时初始化为零向量 $\mathbf{0}$。
  - **节点特征**：$\mathbf{v}_i(t)$（注：本文实验所用三个数据集均无原始节点特征，实验中统一为所有节点分配相同的零特征向量，且仅含交互边创建事件）。
  - **交互边特征与时间编码**：交互边属性 $\mathbf{e}_{ij}(t) \in \mathbb{R}^{d_e}$（Wikipedia/Reddit 为 172 维 LIWC 特征，Twitter 为 768 维 BERT 向量特征）；时间间隔 $\Delta t$ 通过 Time2Vec 形式的时间编码 $\phi(\cdot) \in \mathbb{R}^{100}$ 映射为连续向量。
- **输入构造与预处理**：
  - **邻域采样**：图嵌入模块不对全部历史邻居聚合，而是从截至当前时刻 $t$ 的时间邻域 $\mathcal{N}_i([0, t])$ 中采样 $k$ 个交互邻居（默认 $k = 10$），并采用**最近邻采样（most recent neighbors）**而非均匀采样。
  - **负采样**：在未来边预测训练与评测中，为每个 batch 的正样本交互 $(i, j)$ 采样等量负样本目标节点 $n$。
  - **Raw Message Store 缓存**：为每个曾参与事件的节点 $i$ 最多保存 1 条来自之前 batch 的原始消息 $rm_i = (\hat{\mathbf{s}}_i, \hat{\mathbf{s}}_j, t, \mathbf{e})$（即构造消息所需的原始张量，而非提前算好的消息本身），以便在下一批处理该节点时参与可微前向计算。

### 2.2 整体处理流程（Overall Pipeline）
TGN 的核心思想是**“先用历史批留存的原始消息更新记忆以打通梯度，再用更新后的记忆经图嵌入聚合邻居以消除陈旧性，最后预测并把本批新原始消息存入缓存”**。每个时间有序 batch $(i, j, \mathbf{e}, t)$ 的端到端计算流程如下（对应原文 Figure 2 与 Algorithm 1）：

```mermaid
flowchart LR
    A["Raw Message Store<br>历史 batch 原始消息 rm_i"] --> B["1. Message Function<br>计算旧交互消息 m_i"]
    B --> C["2. Message Aggregator<br>同节点多消息聚合 m_bar_i"]
    C --> D["3. Memory Updater<br>GRU 更新节点记忆 s_hat"]
    D --> E["4. Embedding Module<br>1层时间图注意力聚合邻域<br>生成 z_i(t), z_j(t), z_n(t)"]
    F["当前 Batch 交互<br>(i, j, e, t) 及负样本 n"] --> E
    E --> G["5. Task Decoder & Loss<br>预测交互概率 & 计算 BCE 损失"]
    F --> H["6. Store Raw Messages<br>生成本批原始消息存入 Store<br>持久化记忆 s <- s_hat"]
    D --> H
```

1. **阶段一：消息函数（Message Function）**
   - 从 Raw Message Store 提取此前 batch 留存的原始消息，为相关节点计算更新记忆所需的消息向量：
     - 对于交互事件 $\mathbf{e}_{ij}(t')$：
       $$\mathbf{m}_i(t') = \text{msg}_s\big(\mathbf{s}_i(t'^-), \mathbf{s}_j(t'^-), \Delta t, \mathbf{e}_{ij}(t')\big), \quad \mathbf{m}_j(t') = \text{msg}_d\big(\mathbf{s}_j(t'^-), \mathbf{s}_i(t'^-), \Delta t, \mathbf{e}_{ij}(t')\big)$$
     - 对于节点级事件 $\mathbf{v}_i(t')$：$\mathbf{m}_i(t') = \text{msg}_n\big(\mathbf{s}_i(t'^-), t', \mathbf{v}_i(t')\big)$（Appendix A.1 对边删除事件给出同构公式 $\text{msg}_{s'}, \text{msg}_{d'}$，对节点删除直接从图中移除节点及其边）。
   - **设计考量**：$\text{msg}$ 可为 MLP 等可学习函数；本文所有实验为简化采用 **identity（`id`）**，即直接拼接各输入项。
2. **阶段二：消息聚合器（Message Aggregator）**
   - 批处理中同一节点可能对应多条消息 $\mathbf{m}_i(t_1), \dots, \mathbf{m}_i(t_b)$（$t_1, \dots, t_b \le t$），需聚合成单一向量：
     $$\bar{\mathbf{m}}_i(t) = \text{agg}\big(\mathbf{m}_i(t_1), \dots, \mathbf{m}_i(t_b)\big)$$
   - 文中对比了两种非参数实现：**most recent message（`last`）**（仅保留时间最新的一条消息，作为默认配置）和 **mean message（`mean`）**（对同节点消息取平均）。
3. **阶段三：记忆更新器（Memory Updater）**
   - 用聚合消息更新节点记忆（输出 $\hat{\mathbf{s}}_i$）：
     $$\mathbf{s}_i(t) = \text{mem}\big(\bar{\mathbf{m}}_i(t), \mathbf{s}_i(t^-)\big)$$
   - 交互事件同时更新两端节点记忆，节点级事件仅更新自身记忆。$\text{mem}$ 采用循环神经网络（如 LSTM 或 GRU；TGN 主配置使用 **GRU**）。由于这一更新发生在当前 batch 嵌入与损失计算**之前**（且输入来自**过去 batch** 的原始消息），记忆模块不仅不会造成当前 batch 的信息泄漏，还能直接从损失中获得反向传播梯度。
4. **阶段四：图嵌入模块（Embedding Module）**
   - 利用更新后的记忆 $\hat{\mathbf{s}}$ 与截至时刻 $t$ 的时间图计算节点嵌入 $\mathbf{z}_i(t) = \text{emb}_{\hat{\mathbf{s}}}(i, t) \in \mathbb{R}^{100}$，其核心目的在于解决**记忆陈旧问题**：即使节点 $i$ 本身久未发生事件，也能通过聚合其近期活跃邻居的最新记忆来刷新自身表征。
   - 统一表达形式：$\mathbf{z}_i(t) = \sum_{j \in \mathcal{N}_i^k([0, t])} h(\mathbf{s}_i(t), \mathbf{s}_j(t), \mathbf{e}_{ij}, \mathbf{v}_i(t), \mathbf{v}_j(t))$。
   - 文中评估了四种具体变体（主模型 `TGN-attn` 采用 1 层 **Temporal Graph Attention**，采样 10 个最近邻、2 个注意力头）：
     - **Identity（`id`）**：$\text{emb}(i, t) = \mathbf{s}_i(t)$，直接使用记忆；
     - **Time projection（`time`）**：$\text{emb}(i, t) = (1 + \Delta t \mathbf{w}) \circ \mathbf{s}_i(t)$（即 Jodie 方案）；
     - **Temporal Graph Attention（`attn`）**：令初始输入 $\mathbf{h}_j^{(0)}(t) = \mathbf{s}_j(t) + \mathbf{v}_j(t)$，第 $l$ 层以 $\mathbf{q}^{(l)}(t) = \mathbf{h}_i^{(l-1)}(t) \parallel \phi(0)$ 为 Query，以 $N$ 个时间邻居拼接特征 $\mathbf{C}^{(l)}(t) = [\mathbf{h}_1^{(l-1)}(t) \parallel \mathbf{e}_{i1}(t_1) \parallel \phi(t - t_1), \dots]$ 为 Key 和 Value 进行多头注意力计算，再用 $\text{MLP}^{(l)}$ 融合自身表征与注意力输出；
     - **Temporal Graph Sum（`sum`）**：对邻居拼接特征作线性变换并求和后接 $\text{ReLU}$，再与自身表征拼接后线性投影。
5. **阶段五：解码预测与缓存写回**
   - 将嵌入 $\mathbf{z}_i(t), \mathbf{z}_j(t), \mathbf{z}_n(t)$ 送入解码器计算预测与损失并更新网络权重；随后为当前 batch 的交互生成新的原始消息 `m_raw_i, m_raw_j` 覆盖写入 Raw Message Store 供未来 batch 使用，并保存 $\mathbf{s}_i, \mathbf{s}_j \leftarrow \hat{\mathbf{s}}_i, \hat{\mathbf{s}}_j$。
   - **Batch size 权衡**：同 batch 内所有事件共享相同的记忆状态，过大的 batch 会导致 batch 尾部事件的记忆严重滞后（极端情况下全数据集作单 batch 将永远使用全零初始记忆），故取 `batch_size = 200` 平衡速度与更新粒度。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - 编码器在任意时刻 $t$ 输出节点嵌入 $\mathbf{z}_i(t) \in \mathbb{R}^{100}$，结合解码器支持两类下游预测任务：
    1. **未来边预测（Future Edge Prediction，自监督）**：利用简单的 MLP 解码器，将节点对嵌入拼接 $[\mathbf{z}_i(t) \parallel \mathbf{z}_j(t)]$ 映射为时刻 $t$ 两节点间发生交互边的概率 $p((i, j)|t)$。同时考察**直推式（transductive）**（预测训练阶段见过的节点之间的未来边）与**归纳式（inductive）**（预测训练阶段从未见过的新节点之间的未来边）。
    2. **动态节点分类（Dynamic Node Classification，半监督）**：基于节点当前时刻的嵌入 $\mathbf{z}_i(t)$ 预测节点的动态标签（在 Wikipedia/Reddit 上为用户是否被封禁的二分类标签，采用直推式设置；文中未单列节点分类解码器的具体层结构与损失公式，仅以未来边预测为例给出完整伪代码）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 在未来边预测中（Algorithm 1 第 9–10 行），针对正样本交互概率 $p_{\text{pos}} = \text{dec}(\mathbf{z}_i, \mathbf{z}_j)$ 与等量采样的负样本交互概率 $p_{\text{neg}} = \text{dec}(\mathbf{z}_i, \mathbf{z}_n)$，最小化**二元交叉熵损失（Binary Cross-Entropy Loss, BCE）**：$l = \text{BCE}(p_{\text{pos}}, p_{\text{neg}})$。
  - 优化器采用 Adam（学习率 $0.0001$），早停耐心度为 5 个 epoch（以平均精确率 AP 为监控指标）。
- **推理阶段输出方式（Inference）**：
  - 模型训练完成后，测试/推理阶段仍按时间顺序以 `batch_size = 200` 推进事件流，遇到新节点时将其记忆初始化为零向量并随每次交互持续更新节点记忆，再由解码器输出边发生概率或节点类别预测得分用于评估。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（节点 / 边 / 时长 / 标签） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `Wikipedia` | 社交协作双分图（源自 Kumar et al., 2019） | 9,227 个节点<br>157,474 条边<br>时间跨度 30 天<br>217 个节点带动态标签 | 节点为“用户”和“维基页面”（无原始节点特征，统一赋全零向量）；有向时间边表示用户在某时刻编辑页面，边特征为 172 维 LIWC 文本特征；动态标签为带时间戳的用户封禁状态（banned）。仅含边创建事件。 | 按时间顺序划分：70% - 15% - 15% |
| `Reddit` | 在线社区双分图（源自 Kumar et al., 2019） | 11,000 个节点<br>672,447 条边<br>时间跨度 30 天<br>366 个节点带动态标签 | 节点为“用户”和“子版块（sub-reddit）”（无原始节点特征，统一赋全零向量）；有向时间边表示用户在某时刻向某子版块发帖，边特征为 172 维 LIWC 文本特征；动态标签为带时间戳的用户封禁状态。仅含边创建事件。 | 按时间顺序划分：70% - 15% - 15% |
| `Twitter` | 社交转推非双分多重图（源自 2020 RecSys Challenge, Belli et al., 2020） | 8,861 个节点<br>119,872 条边<br>时间跨度 7 天<br>无节点动态标签（`–`） | 节点为用户（无原始节点特征，统一赋全零向量）；交互边为带时间戳的转推（retweet，同一对用户可多次转推），边特征为 768 维基于 BERT 的转推文本向量。仅含边创建事件，仅用于未来边预测。 | 按时间顺序划分：70% - 15% - 15% |

> 补充说明（Twitter 数据集构造细节）：从 2020/09/06 的 RecSys Challenge 训练数据快照出发，首先过滤仅保留带有时间戳的转推边（约占原数据 10%）；随后在转推多重图中仅保留最大连通分量；最后筛选入度前 5,000 与出度前 5,000 的节点（两者存在重叠），最终得到 8,861 个节点。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Average Precision (AP, %)` | ↑ | 在正负交互样本 1:1 采样设定下计算的精确率-召回率曲线下面积（平均精确率），同时作为训练早停的验证参考指标。 | 未来边预测准确性（Transductive & Inductive） |
| `ROC AUC (%)` | ↑ | 受试者工作特征曲线下面积（Area Under ROC Curve），衡量不平衡动态二分类（用户是否被封禁）的排序与判别能力。 | 动态节点分类准确性 |
| `Time per epoch (sec)` | ↓ | 在相同硬件环境下（AWS `p3.16xlarge`）完成单轮训练（1 epoch）所需的墙钟时间（秒）。 | 模型训练计算效率 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **静态图方法（*）**：GAE、VGAE（原文表中拼写为 VAGE*）、DeepWalk、Node2Vec（以上四者均不支持归纳式设定）、GAT、GraphSAGE；
  - **连续时间动态图方法**：CTDNE（不支持归纳式）、Jodie、TGAT、DyRep（其中静态基线、CTDNE 与 TGAT 结果直接引自 TGAT 原论文；Jodie 与 DyRep 由作者在 PyTorch 中实现为 TGN 框架的对应特例以进行公平对比）；
  - **TGN 消融变体（Table 1）**：`TGN-attn`（默认最优：node 记忆 + GRU + 1 层 10 邻域 `attn` + `last` + `id`）、`TGN-2l`（2 层 10 邻域）、`TGN-no-mem`（无记忆）、`TGN-time`（时间投影嵌入）、`TGN-id`（无图聚合直接输出记忆）、`TGN-sum`（求和图聚合）、`TGN-mean`（均值消息聚合）。
- **关键实验设置**：
  - 优化与训练：Adam 优化器，学习率 `0.0001`，训练/验证/测试 `batch_size = 200`，早停 patience = `5`，正负采样比例 `1:1`；
  - 核心超参数（Table 5）：Memory Dimension = `172`，Node Embedding Dimension = `100`，Time Embedding Dimension = `100`，# Attention Heads = `2`，Dropout = `0.1`；
  - 硬件与统计：AWS `p3.16xlarge` 服务器，所有数值均为 **10 次独立运行**的均值与标准差。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2 & Table 3）**：
  - **未来边预测（AP %）**：`TGN-attn` 在全部 3 个数据集的直推式与归纳式设定下均稳居第一，显著超越所有基线：
    - Wikipedia：Transductive **`98.46 ± 0.1`**（次优 TGAT `95.34 ± 0.1`），Inductive **`97.81 ± 0.1`**（次优 TGAT `93.99 ± 0.3`）；
    - Reddit：Transductive **`98.70 ± 0.1`**（次优 TGAT `98.12 ± 0.2`），Inductive **`97.55 ± 0.1`**（次优 TGAT `96.62 ± 0.3`）；
    - Twitter：Transductive **`94.52 ± 0.5`**（次优 Jodie `85.20 ± 2.4`，DyRep `83.52 ± 3.0`），Inductive **`91.37 ± 1.1`**（次优 Jodie `79.83 ± 2.5`，DyRep `78.38 ± 4.0`）。*（注：原文 5.1 节正文中口头表述为“超越第二名 DyRep 超过 4% 与 10%”，而 Table 2 实际数值显示 Jodie 表现高于 DyRep，且 `TGN-attn` 领先两者幅度均超过 9%。）*
  - **动态节点分类（ROC AUC %）**：`TGN-attn` 同样达到最优：
    - Wikipedia：**`87.81 ± 0.3`**（次优 JODIE `84.84 ± 1.2`）；
    - Reddit：**`67.06 ± 0.9`**（次优 TGAT `65.56 ± 0.7`）。
- **消融实验与速度-精度权衡（Wikipedia Transductive，Figure 3 & Figure 5）**：
  1. **Memory 模块的作用**：`TGN-attn` 相比去掉记忆的 `TGN-no-mem` 耗时增加约 $3\times$，但 AP 提升接近 **4%**；在增加采样邻居数（1~40）的实验中，带记忆模型全程大幅领先无记忆模型，且只需更少邻居即可达到最优精度。
  2. **Embedding 模块的作用**：`TGN-time` 略逊于 `TGN-id`，说明单纯按时间衰减投影记忆会轻微损害性能；而基于图的嵌入（`TGN-attn`、`TGN-sum`）大幅超越无图基线（`TGN-id`），且 `TGN-attn` 仅比 `TGN-sum` 略慢却取得最高精度，证实了通过邻居记忆刷新表征及注意力筛选重要邻居的价值。
  3. **Message Aggregator 选择**：`TGN-mean` 精度比 `TGN-attn`（`last`）略高一点，但单 epoch 耗时高出 $3\times$ 以上（Figure 3a 中约 140s vs 24s），性价比不如 `last`。
  4. **图卷积层数（1 层 vs 2 层）**：无记忆的 TGAT 必须依赖 2 层图注意力（比 1 层高 10% 以上 AP），而 TGN 因 1 跳邻居的记忆本身已压缩了更远跳数的历史信息，**1 层（`TGN-attn`）与 2 层（`TGN-2l`）性能几乎一致**，却避免了多层邻域爆炸。
  5. **邻域采样策略（Appendix A.4.1, Figure 5）**：采样 10 个**最近邻居（most recent）**不仅 AP 明显高于**均匀采样（uniform）**（约 98.4% vs 97.6%），单 epoch 耗时也更低（约 23.5s vs 26.5s）。
- **效率与局限性**：
  - **计算效率**：得益于并行 batch 处理与仅需 1 层图注意力，`TGN-attn` 每 epoch 耗时仅约二十余秒，相比约 730s/epoch 的 TGAT **提速高达 $30\times$**，且收敛所需 epoch 数相当。
  - **作者指出的局限与未来方向**：尚未引入全局（graph-wise）记忆；消息函数与聚合器在实验中仅测试了非参数或简单拼接方案（`id`/`last`/`mean`）；当前评测数据集缺乏节点自身特征，且仅覆盖边创建事件，未能实证检验节点特征更新及删除事件处理能力。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：适合作为“连续时间动态图神经网络（CTDG）”方向的核心基础架构文献写入**第二章相关工作（记忆增强时序图模型）**，以及**第三章/第四章实验对比的强基线模型（`TGN-attn`）**。
- **可借鉴之处**：
  1. **架构统一视角**：将“节点记忆（压缩长程历史）+ 局部图注意力（缓解记忆陈旧）”解耦成五个标准模块（Memory / Message Function / Aggregator / Updater / Embedding），逻辑极其清晰，非常适合作为综述分类框架来梳理 Jodie、DyRep、TGAT 等前置工作。
  2. **防信息泄漏的延迟更新技巧**：`Raw Message Store` 把本批原始消息延迟至下一批更新记忆的机制，优雅解决了动态图记忆网络“无泄漏”与“端到端梯度回传”之间的工程矛盾，对自研时序图模型具有直接参考价值。
- **批判性思考与可改进点**：
  1. **Batch 内部滞后偏差**：正如作者承认，同一 batch（如 200 条边）共享同一初始记忆快照，当出现同一高频节点在短时间内连续突发交互（bursty events）时，batch 尾部的预测会丢失同批前序交互的状态变化，且 `last` 聚合器会直接丢弃同一节点在该 batch 内的早期消息。
  2. **节点/全局特征与非结构化事件覆盖不足**：实验数据集均将节点特征设为全零且只包含边创建事件，论文中提出的节点更新、边/节点删除公式以及消息函数（`MLP`）均未经过充分的实证检验，后续若应用于真实异构事件流或带属性演化图（如金融风控、知识图谱演化）仍有进一步验证与扩展空间。
