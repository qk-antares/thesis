# Temporal Graph Neural Network-Powered Paper Recommendation on Dynamic Citation Networks

> **中文译名**：基于时序图神经网络的动态引文网络论文推荐
> **作者与机构**：Junhao Shen¹, Mohammad Ausaf Ali Haqqani¹, Beichen Hu¹, Cheng Huang¹, Xihao Xie¹, Tsengdar Lee², Jia Zhang¹（¹Southern Methodist University, USA；²NASA Headquarters, USA）
> **发表会议 / 年份**：SDU@AAAI’24（Workshop on Scientific Document Understanding，2024 年 2 月，CEUR Workshop Proceedings）；arXiv 预印本 `arXiv:2408.15371v1 [cs.IR]`（2024 年 8 月）
> **研究标签**：`动态引文网络` `论文推荐` `时序图神经网络 (TGN)` `Graph Transformer` `连续时间动态图`
> **PDF 原文备份**：[2024_SDU-AAAI_TGN-TRec.pdf](../network-based-rec-pdf/2024_SDU-AAAI_TGN-TRec.pdf)
> **代码 / 项目主页**：文中未提供（实验数据集构建自公开平台 [PaperWithCode](https://paperswithcode.com) 与 Semantic Scholar API）
> **一句话总结（TL;DR）**：针对现有基于静态图的论文推荐忽略引用时间戳与学术影响力动态演化的痛点，本文提出融合 **SciBERT 语义记忆初始化、TGN-GRU 长期记忆模块、自适应消息模块与 Graph Transformer 卷积层**的连续时间动态引文推荐引擎 **TGN-TRec**，在 31 万余篇 PaperWithCode 论文构建的动态引文网络上取得 0.975 MRR 与 0.940 Recall@50，全面超越 GAT/GraphSAGE/GIN 等静态图基线。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 学术文献数量高速增长，研究者为撰写中的论文筛选合适参考文献变得愈发困难且迫切。
- 现有科学论文推荐方法包括基于内容的过滤、协同过滤、共现分析、基于图的方法、全局相关性及混合模型；近年来图神经网络（GNN）因能有效刻画论文间的引文结构关系而被广泛采用。
- 动态图表示学习通常分为**离散时间动态图（DTDG，静态快照序列）**和**连续时间动态图（CTDG，带边级时间戳的交互事件流）**，其中基于序列记忆（如 TGN）与时间编码（如 TGAT）的 CTDG 模型能更细粒度地捕捉因果与时序依赖。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（静态图假设忽略引用时间维度与影响力演变）**：绝大多数现有 GNN 论文推荐模型将引文网络视为**静态图**，把每条引用视为无时间属性的静态存在。事实上，论文的学术影响随新引用产生而持续演化——例如一篇发表于图像处理会议的论文早期多被视觉研究引用，几年后可能主要因其中的机器学习算法而被 ML 社区引用；近期社区视角应当以更高权重塑造该论文的当前表示，且待检索参考文献的在研论文将在**未来时间点**发表。
- **痛点 2（现有动态/时序推荐研究未充分适配科学引文演化）**：此前工作要么基于离散年度静态快照仅做引用次数预测（如 Holm 等 [11]），要么面向用户-物品二分图序贯推荐（如 TGSRec [19]），缺乏针对科学引文网络、能够建模“既有论文嵌入随新引用动态更新”的连续时间推荐方案，同时演化图中也缺乏抑制过度消息交换（excessive message interchanges）的自适应机制。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：
  - 将动态引文网络形式化为连续时间图 $\mathcal{G}(T) = (\mathcal{V}(T), \mathcal{E}(T))$。由于引文网络仅包含添加操作，每当新论文加入图谱时产生有向边 $e_{ij}(t)$（表示论文 $v_i$ 在时间戳 $t$ 引用论文 $v_j$），同时考虑既有论文的影响力传导，采用**双向消息传递**使既有节点的嵌入随新引用动态更新，从而在任意时刻 $t$ 维护节点嵌入序列 $\mathbf{X}(t) = \{x_1(t), x_2(t), \dots, x_N(t)\}$，用于预测未来时间跨度内的潜在引用概率与参考文献排序。
- **主要贡献**：
  1. **将时间维度引入引文网络**：同时建模论文间的时序拓扑结构与随时间演化的节点嵌入，为理解学术影响力的时间演变提供新视角。
  2. **构建大规模时序引文网络的工程方法**：整合 PaperWithCode 论文元信息、Semantic Scholar API 引文关系、基于发表日期差的时间戳及 SciBERT 摘要标题语义向量，构建超过 31 万篇论文的连续时间引文网络。
  3. **提出 TGN-TRec 论文推荐引擎**：将 TGN 记忆更新器（GRU）、可自学习消息模块（抑制冗余消息交互）与带时间编码的 Graph Transformer 卷积层结合，并验证了其在未来引文推荐上的有效性。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - 按时间戳升序排列的**连续时间引文事件流**，按批（batch）送入模型。批内每条交互边表示为 $e_{ij}(t) = (v_i, v_j, t)$，代表施引论文（source）$v_i$ 在时刻 $t$ 引用被引论文（destination）$v_j$。
  - **节点初始特征 / 记忆状态**：每篇论文的**标题（title）与摘要（abstract）**经预训练科学文献模型 **SciBERT** [22] 编码为初始语义嵌入 $\mathbf{S}(t_0)$，作为节点加入引文图时的初始记忆状态（消融实验中对比了零初始化 / 纯结构方法）。节点记忆向量与隐藏层具体维度数值文中未明确说明。
  - **边的时间属性**：每条边的绝对时间戳 $t$ 定义为**施引论文发表日期与数据集最早论文发表日期之间的天数**；在消息模块与图注意力中进一步提取当前时刻与节点上次交互时刻的时间差 $\Delta t = t - t^-$，并通过通用时间编码函数 $\phi(t - t^-)$ 映射为时间特征（对应 Figure 2 中的 `time feature`）。
- **输入构造与预处理**：
  - 将全量引文边按时间戳严格排序以模拟引文网络随时间增量生长的过程；在推荐训练与评估阶段，构建真实的**正样本引用边对**以及通过负采样生成的**负样本边对**。

### 2.2 整体处理流程（Overall Pipeline）
TGN-TRec 遵循“**批内双向消息计算与聚合 $\rightarrow$ GRU 长期记忆更新 $\rightarrow$ Graph Transformer 邻域时间注意力聚合 $\rightarrow$ 推荐打分与排序**”的端到端连续时间编码-解码流程（对应原文 Figure 2）：

```mermaid
flowchart LR
    A["输入批: 时序引文边 (P_src, P_dst, t)<br/>+ 历史记忆 Memory Buffer s(t^-) + SciBERT 初始态"] --> B["阶段一: 双向消息模块<br/>MessageEncoding (Id / Self-learned)<br/>+ Aggregator (mean / last)"]
    B --> C["阶段二: 长期记忆模块<br/>GRU 更新节点记忆 s_i(t)"]
    C --> D["阶段三: Graph Transformer 模块<br/>Q=src记忆, K/V=dst记忆+时间编码<br/>多头缩放点积注意力 + 门控残差"]
    D --> E["阶段四: 推荐打分模块<br/>双 Linear 映射拼接 + ReLU + Linear (+ Sigmoid)<br/>输出引用得分与排序"]
```

1. **阶段一：双向消息编码与聚合（Message Module）**
   - 针对批内每条引用交互 $(i, j, t)$，考虑施引与被引论文之间的双向影响力传递，按如下规则计算双向消息：
     $$\mathbf{m}_i(t) = \text{msg}_s(\mathbf{s}_i(t^-), \mathbf{s}_j(t^-), \Delta t), \quad \mathbf{m}_j(t) = \text{msg}_d(\mathbf{s}_j(t^-), \mathbf{s}_i(t^-), \Delta t)$$
   - 其中 $\mathbf{s}_i(t^-), \mathbf{s}_j(t^-)$ 为节点在上一时间戳的记忆状态，$\Delta t$ 为编码后的时间差。消息编码函数 `msg` 探讨了两种形式：**Identity（直接拼接）** 与 **Self-learned（自学习线性层）**，后者用于自适应计算节点间消息并防止演化图中出现过度的消息交换。
   - 随后通过消息聚合器汇总同一节点在批内的多条消息：$\overline{\mathbf{m}}_i(t) = \text{agg}(\mathbf{m}_i(t_1), \dots, \mathbf{m}_i(t_b))$（$t_1, \dots, t_b \le t_N$），分别对比了均值聚合（`mean`）与最新消息聚合（`last`，仅保留批内最新时间戳的消息）。

2. **阶段二：基于 GRU 的节点记忆模块（Memory Module）**
   - 采用 TGN 的长期记忆架构，以 **GRU** [20] 作为循环记忆更新器，将来自 `Memory Buffer` 的上一状态 $\mathbf{s}_i(t^-)$ 与聚合消息 $\mathbf{m}_i(t)$（文中简写为 $m_i(t)$）融合，更新节点当前状态 $\mathbf{s}_i(t)$：
     $$r = \sigma(W_{ir}m_i(t) + b_{ir} + W_{hr}s_i(t^-) + b_{hr})$$
     $$z = \sigma(W_{iz}m_i(t) + b_{iz} + W_{hz}s_i(t^-) + b_{hz})$$
     $$n = \tanh(W_{in}m_i(t) + b_{in} + r * (W_{hn}s_i(t^-) + b_{hn}))$$
     $$s_i(t) = (1 - z) * n + z * s_i(t^-)$$
   - 该机制在压缩保留论文原始 SciBERT 摘要语义的同时，连续记录其随新引用不断累积的交互历史。

3. **阶段三：Graph Transformer 卷积模块（Graph Transformer Module）**
   - 在各节点记忆状态更新后，引入带多头注意力机制的 **Graph Transformer Convolution（TransConv）** [3] 模拟推荐上下文中的信息聚合：以源节点（施引论文）嵌入作为 Query，目标节点嵌入结合编码时间差特征 $\phi(t - t^-)$ 作为 Key 和 Value：
     $$\mathbf{s}'_i(t) = \mathbf{W}_1 \mathbf{s}_i(t) + \sum_{j \in \mathcal{N}(i)} \alpha_{i,j}\left(\mathbf{W}_2 \mathbf{s}_j(t) + \mathbf{W}_6 \phi(t - t^-)\right)$$
     $$\alpha_{i,j} = \text{softmax}\left(\frac{(\mathbf{W}_3 \mathbf{s}_i(t))^\top (\mathbf{W}_4 \mathbf{s}_j(t) + \mathbf{W}_6 \phi(t - t^-))}{\sqrt{d}}\right)$$
   - 其中 $d$ 为每个注意力头的隐藏层维度，$\mathbf{W}_1 \mathbf{s}_i(t)$ 在 Figure 2 中对应带门控残差（`Gated Residual`）的连接，配合缩放点积注意力、拼接、LayerNorm 与 ReLU 生成最终的时序图节点嵌入。

4. **阶段四：论文推荐模块（Recommendation Module）**
   - 基于上一阶段在时刻 $t$ 输出的源节点与目标节点嵌入 $\mathbf{s}_i(t), \mathbf{s}_j(t)$（Figure 2 标注为 $z_{src}(t), z_{dst}(t)$），通过各自线性映射拼接后送入前馈网络计算边引用得分：
     $$Score_{e_{ij}} = \mathbf{W}_{out}\left(\text{RELU}\left(\mathbf{W}_i(\mathbf{s}_i(t)) \parallel \mathbf{W}_j(\mathbf{s}_j(t))\right)\right)$$
   - （注：原文 Figure 2 架构图显示在 $\mathbf{W}_{out}$ 线性层之后接有 `Sigmoid` 激活并输出分数列表送入 `Ranking Process`，而 3.6 节公式中未写出 `Sigmoid`。）

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：预测给定查询论文 $v_i$ 在特定（未来）时间戳 $t$ 引用目标候选论文 $v_j$ 的边的置信/相关性得分 $Score_{e_{ij}}$，从而辨别真实引用边（正样本）与噪声/无关论文对（负样本），预测未来时间跨度内的潜在引用概率。
- **训练目标与损失函数（Training Objective / Loss）**：模型基于成对的正样本引用边与负采样非引用边进行端到端有监督训练，并在实验图（Figure 3）中监控训练损失（`Train Loss`）随 epoch 的下降过程；**但原文未明确给出具体损失函数公式（如交叉熵损失或排序损失）、优化器及学习率等训练超参数**。
- **推理阶段输出方式（Inference）**：在测试时间段内，对查询论文与正/负候选论文集逐一计算推荐得分（Figure 2 中经 `Sigmoid` 后生成 `score_list` 并进入 `Ranking Process`），按得分降序排列，选取排名靠前的 Top-$K$（$K=10, 20, 50$）论文作为推荐参考文献。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（节点数 / 边数） | 数据形态（输入与标签形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| **PaperWithCode 时序引文网络**（自建） | 机器学习及相关学科（CS、Physics、Astronomy、Mathematics、Statistics），论文元数据来自 **PaperWithCode**，引用列表通过 ArXiv ID 查询 **Semantic Scholar API** [21] 获取 | 过滤后共 **313,278 篇论文**（发表年份 1900–2023 年；表 1 按 `<=2010` 至 `2023` 逐年统计，近年文献增长迅猛，如 2021 年 56,821 篇、2022 年 61,783 篇、2023 年 33,062 篇）；共 **2,233,780 条引文边**（覆盖 1985–2023 年） | **节点特征**：所有论文标题与摘要经 SciBERT 提取的初始文本嵌入；单篇论文参考文献数中位数从早期的 25~34 增至 2023 年的 43，均值从 33.97 增至 47.48（单篇最高引用 2,644 篇）。<br>**边与时间戳**：有向边 $(v_i, v_j, t)$，时间戳 $t$ 为施引论文发表日期距最早论文发表日期的天数，按时间戳排序输入。<br>**标签**：真实引用对（正样本）与负采样构建的非引用对（负样本） | 按时间窗口严格划分（并为静态图基线构造等规模快照）：<br>• **Train**：2021 年之前的所有论文<br>• **Val**：2021–2022 年论文<br>• **Test**：2022 年 – 2023 年 3 月论文 |

> 补充说明：为保证跨模型对比公平，作者按上述相同的时间切分点为静态图基线构建了等规模静态图快照（原文 4.3 节）。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| **MRR**（Mean Reciprocal Rank） | ↑ | $\text{MRR} = \frac{1}{\|Q\|}\sum_{i=1}^{\|Q\|}\frac{1}{\text{rank}_i}$，计算正边在正负候选边概率排序中的倒数名次均值。注：4.5 节说明本文 MRR 仅比较单个正候选与单个负候选的相对排序 | 排序首位优先能力（文中指出单正负对口径相对宽松） |
| **Precision@K**（$K=10, 20, 50$） | ↑ | $\frac{\text{Top } K \text{ 推荐中相关文献数}}{K}$，在严格的多负采样策略下统计前 $K$ 推荐命中率 | Top-$K$ 推荐精确率（严格负采样） |
| **Recall@K**（$K=10, 20, 50$） | ↑ | $\frac{\text{Top } K \text{ 推荐中相关文献数}}{\text{真实相关文献总数}}$，在严格的多负采样策略下衡量前 $K$ 推荐的查全能力 | Top-$K$ 推荐召回率（严格负采样） |
| **APS / AUCS**（验证集监控） | ↑ | Average Precision Score 与 Area Under the Curve Score，在 4.4.2 节与 Figure 4 中按 epoch 监控验证集动态表现 | 模型收敛稳定性与抗过拟合能力 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  1. **静态图神经网络基线**（均使用 SciBERT 初始化特征 `initialization = yes`）：
     - **GAT** [7]（`self-attention` 聚合）
     - **GraphSAGE** [6]（`mean` 聚合）
     - **GIN** [23]（图同构网络）
  2. **TGN-TRec 消融变体**（覆盖 $2 \times 2 \times 2 = 8$ 种配置组合）：
     - 记忆初始化：`yes`（SciBERT 标题+摘要语义初始化） vs. `no`（零初始化 / 纯结构方法）
     - 消息模块：`Id`（Identity 直接拼接） vs. `Sl`（Self-learned 自学习线性层）
     - 消息聚合器：`mean`（批内消息平均） vs. `last`（保留批内最新消息）
- **关键实验设置**：所有 TGN-TRec 变体训练 **50 个 epochs**，在 $K \in \{10, 20, 50\}$ 下采用严格负采样策略评估 Precision@K 与 Recall@K；具体学习率、优化器、批大小（batch size）、隐层/时间编码维度及硬件环境等超参数**文中未明确说明**。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2）**：
  - 完整配置 **`TGN-TRec (init=yes, Message=Sl, Aggregator=last)`** 在所有评测指标上均取得最优成绩：**MRR = 0.975**，**Recall@10 / @20 / @50 = 0.460 / 0.690 / 0.940**，**Precision@10 / @20 / @50 = 0.925 / 0.835 / 0.645**。
  - 相比表现最好的静态基线（MRR 最优为 GIN 的 0.970；Recall 最优为 GIN 的 0.447 / 0.637 / 0.893；Precision@10 最优为 GAT 的 0.902），TGN-TRec 在严格负采样指标上优势显著：Recall@20 提升 **+0.053**，Recall@50 提升 **+0.047**，Precision@10 提升 **+0.023**。
  - 作者同时指出，静态 GNN 基线（如 GAT 和 GIN）由于面向静态数据设计，在实验中容易出现过拟合，且表现仅大致相当于**未做语义记忆初始化**的 TGN-TRec 变体。

- **消融实验（Ablation Study）**：
  1. **SciBERT 语义记忆初始化起决定性作用**：未初始化记忆（`no`）的变体性能大幅落后，尤其是搭配 `Sl` 时 MRR 跌至 **0.7717**（`last`）和 **0.7817**（`mean`）；Figure 3 与 Figure 4 显示，有初始化的模型训练损失从 ~1.05 平滑下降至 ~0.5，验证集 MRR/APS/AUCS 稳步升至 0.95+，而零初始化模型起始损失高达 ~80，且 `Sl` 变体在验证集上停滞在 0.55–0.78 难以收敛，证明预训练科学文本语义为动态记忆提供了关键起点并防止过拟合。
  2. **`last` 聚合器显著优于 `mean` 聚合器**：在有 SciBERT 初始化的前提下，使用 `last` 保留最新消息（MRR 0.970–0.975，Recall@50 0.920–0.940）明显超越 `mean` 均值聚合（MRR 0.960–0.965，Recall@50 0.881–0.891），印证了论文近期引用视角更能代表当前社区认知的核心假设。
  3. **自学习消息模块（`Sl`）需配合良好初始化发挥优势**：在 `init=yes` + `last` 条件下，`Sl` 全面超越 `Id`（MRR 0.975 vs. 0.970；Recall@50 0.940 vs. 0.920），验证了自适应过滤冗余消息的价值；但无初始化时 `Sl` 反而比 `Id` 更差（0.7717 vs. 0.9384）。

- **局限性与未来工作（作者自述）**：
  1. 模型在超大规模引文数据集上的可扩展性（特别是记忆更新机制的计算开销）有待进一步优化；
  2. 当前采用标准时间编码函数，未来计划探索更精细的时间戳编码方法；
  3. 计划搭建真实学术论文推荐 Web 门户收集在线用户反馈以迭代优化（注：第 5 节正文声称有“four directions”，实际仅列出了上述三点）。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：第三章/第二章 **“时序图神经网络在动态引文网络与学术推荐中的应用”** 典型案例或核心对比基线，可直接衔接本论文库已整理的底层基础方法 [2020_arXiv_TGN](../gnn-notes/2020_arXiv_TGN.md)。
- **可借鉴之处**：
  1. **领域迁移范式清晰**：将通用 CTDG 框架（[2020_arXiv_TGN](../gnn-notes/2020_arXiv_TGN.md)）迁移到学术引文推荐时，针对引文网络“无原生动态特征但有丰富文本内容”的特点，用 **SciBERT 摘要/标题嵌入初始化节点 Memory**，有效解决了冷启动和零初始化收敛差的问题。
  2. **编码器组合设计**：将 TGN 的 GRU 记忆更新器与 **Graph Transformer（TransConv）** 结合，并将源/目标节点与相对时间差分别映射为 Q/K/V，对建模时间衰减的引用注意力具有参考价值。
  3. **时间严格切分的评测意识**：按发表年份划分 Train/Val/Test 并区分单对 MRR 与多负采样 Recall@K/Precision@K 的严谨度差异，在设计论文实验协议时值得借鉴。
- **批判性思考与可改进点**：
  1. **实验披露完整度不足**：论文未明确说明具体训练损失函数、batch size、负采样比例、记忆/隐藏层维度与时间编码器实现细节，且未与 **TGAT、Jodie、DyRep** 或 **原版 TGN（GAT/TimeConv）** 以及 **文本+静态图融合方法** 做直接对比，难以剥离“TGN 记忆模块”与“Graph Transformer 卷积”各自的独立贡献。
  2. **双向消息传递与引用有向性的权衡**：作者仅声明采用双向消息传递使被引用论文嵌入随新引用更新，但未针对“施引边方向性”或“跨领域引用主题漂移”做显式建模，且未解决新发表待推荐论文（冷启动查询节点尚无任何入边/出边交互历史）在推理时的动态交互更新细节。
  3. **可扩展性瓶颈**：如作者所言，随着引文网络规模扩大（数十万至数千万节点），全量时序批处理下的 GRU 记忆更新与多头注意力开销仍需针对性优化。
