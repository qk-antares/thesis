## 第 3 章 时序网络增强的文献表示学习方法

第 2 章介绍了预训练语言模型与时序图神经网络的基础理论。在学术文献智能检索与推荐任务中，文献向量表示既需要准确表达标题与摘要的静态主题内涵，又需要刻画论文发表后随引用关系不断积累的动态演进状态。然而，现有的文献表示方法多停留在静态文本编码或离散图快照聚合，忽略了学术影响力的连续时间因果演进，也难以兼顾新发表冷启动文献与成熟高被引文献的模态差异。为此，本章提出一种**时序网络增强的文献表示学习方法（Temporal-Network Enhanced Paper Representation，简称 TNPR）**。模型采用双分支并行结构与自适应融合机制：一方面利用分层注意力编码器提取多粒度文本语义特征，另一方面基于连续时间动态引文网络建模历次有向引文交互与时序邻域演化，最终通过维度级跨模态门控形成任意查询时刻的文献动态融合表示。本章以下依次介绍研究动机（3.1 节）、问题描述与模型架构（3.2 节）及核心模块设计（3.3 节），实验验证与结果分析将在 3.4 节展开。

### 3.1 研究动机

早期的学术文本表示方法主要借助词袋、主题模型或面向科技文本的预训练语言模型（如 BERT[@Devlin2019BERT] 和 SciBERT[@Beltagy2019SciBERT]）直接编码标题与摘要。后续研究引入引文信号开展对比或层级监督训练：SPECTER 利用引文三元组约束优化文档向量[@Cohan2020SPECTER]，SciNCL 通过邻域对比采样缓解难负样本偏差[@Ostendorff2022SciNCL]，HAtten 则在局部引用推荐中通过层级注意力融合标题、摘要与引文上下文[@Gu2022HAtten]。另一类研究借助图神经网络将文本语义与引文拓扑结合，如 SCR-NTR 联合网络表示与文本表示学习[@Qiu2021SCRNTR]，以及基于静态同构/异构图聚合的研究[@Kipf2017GCN;@Hu2020HGT]。然而，将其直接应用于真实动态演化的大规模引文库仍面临两方面突出局限：

（1）**静态文本编码与离散图快照建模难以刻画学术影响力的连续动态演化。** 一篇论文发表后标题与摘要基本固定，但它在学术网络中的知识位置随时间推移持续变迁：部分奠基性工作发表初期仅有少量引用，随后在多年内因跨领域借鉴而逐渐成为连接多个研究分支的枢纽节点。SPECTER 与 SciNCL 等纯文本编码器缺失发表后的引文交互增量，同一篇论文在不同历史时刻只能呈现固定向量；SCR-NTR 等基于静态图或离散时间切片的方法虽能利用局部拓扑[@Qiu2021SCRNTR]，但往往将时间窗口内的引文合并为无序边集，不仅丢失引用交互的先后时序，也难以在任意给定时刻严格隔离未来引文带来的信息泄露[@Rossi2020TGN;@Shen2024TGNTRec]。同时，现有动态学术图工作多聚焦于单一的未来引用次数或节点重要性预测[@Geng2022DynamicHetero;@Zhang2025EnhancedTGN]，较少围绕连续时间交互框架构建同时适配链路预测、主题分类与下游向量召回的通用表示模型。

（2）**单模态特征与浅层静态拼接难以适应学术文献在生命周期中的演化异质性。** 在连续时间动态引文网络中，不同生命周期文献对“静态内容语义”与“动态网络结构”的依赖强度存在本质差异。对刚发表或暂未获得广泛引用的新近文献而言，其历史引文邻域极其稀疏甚至为空，若直接依赖图记忆更新则易受限于拓扑冷启动难题[@Shen2024TGNTRec]；而对发表多年、积累大量交互的成熟文献而言，即使自身长期未产生新引用，其所处邻域的持续演进仍会导致孤立记忆产生陈旧偏差，此时最新时序邻域演化比原始摘要更能揭示其当下的学科定位。现有文本-结构融合方案（如向量直接拼接、等权相加或“先编码文本再输入静态图”的单向串联[@Qiu2021SCRNTR]）普遍对全体文献采用固定融合方式，既未利用深层文本语义锚定新节点的初始记忆状态，也无法根据单篇文献的演化阶段自适应调节两类特征的贡献比例。

针对上述问题，本章提出 TNPR 模型。该模型通过冻结预训练词元编码主干与轻量文档级融合提取层次化文本特征，并以之初始化动态节点记忆缓解冷启动盲区；借助区分方向的消息传递、GRU 记忆更新与多层时序图注意力捕捉连续交互演进并抑制记忆陈旧；最终利用跨模态门控网络沿每个特征维度自适应融合双分支输出，形成兼具语义区分力与时间因果性的文献表示。

### 3.2 问题描述与模型架构

#### 3.2.1 问题描述

连续时间动态引文网络将论文发表与文献引用统一视为随时间序发生的事件流。为严密约束特征演化与预测评估过程中的时间因果性，给出如下形式化定义。

> **定义 3.1（连续时间动态引文网络）** 连续时间动态引文网络（Continuous-Time Dynamic Citation Graph，简称 CTDG）定义为时间有序的事件流集合 $\mathcal{G} = \{x_i^t\} \cup \{e_{ij}^t\}$，其中 $x_i^t$ 为节点 $i$ 的属性观测事件（通常对应论文 $i$ 在发表时刻 $t_0$ 携带标题 $T_i$ 与摘要 $A_i$ 接入系统），$e_{ij}^t$ 为施引文献 $i$ 在时刻 $t$ 指向被引文献 $j$ 的有向引文交互事件。记截止时刻 $\mathcal{T}$ 为止的可见节点集与可见引文边集分别为 $\mathcal{V}_{\mathcal{T}} = \{i \mid \exists x_i^t \in \mathcal{G},\, t \le \mathcal{T}\}$ 和 $\mathcal{E}(\mathcal{T}) = \{e_{ij}^t \in \mathcal{G} \mid t \le \mathcal{T}\}$；每条引文边可附加边特征向量 $\mathbf{e}_{ij}^t$，若无显式边属性则以预定义维度的零向量统一占位。

> **定义 3.2（时序感知文献表示学习）** 给定任意文献 $n \in \mathcal{V}_t$ 的标题与摘要 $(T_n, A_n)$ 及查询时刻 $t$ 之前可见的历史引文快照 $(\mathcal{V}_t, \mathcal{E}(t^-))$（满足参与计算的历史引文时间戳均严格小于 $t$），本章任务旨在学习带参数映射函数 $f_{\Theta}$，产出文献 $n$ 在时刻 $t$ 的 $d$ 维动态融合表示：
> $$
> \mathbf{z}_n(t) = f_{\Theta}\bigl(T_n, A_n, \mathcal{V}_t, \mathcal{E}(t^-);\, t\bigr) \in \mathbb{R}^{d}.
> \tag{3-1}
> $$
> 其中，$\Theta$ 为全部可训练参数。该表示在主训练任务中用于预测未来时序引文边 $e_{ij}^t$ 的生成倾向（时序引文链接预测），亦可直接支持下游文献主题分类及第 4 章候选检索索引构建。

表 3-1 汇总了本章主要数学符号及其物理含义。

**表 3-1 第 3 章核心数学符号及含义**

| 符号 | 含义说明 |
| :--- | :--- |
| $\mathcal{G} = \{x_i^t\} \cup \{e_{ij}^t\}$ | 连续时间动态引文网络事件流，$\mathcal{V}_{\mathcal{T}}$、$\mathcal{E}(\mathcal{T})$ 为截止 $\mathcal{T}$ 的可见节点与边集 |
| $T_n,\ A_n$ | 文献 $n$ 的标题与摘要词元序列 |
| $\mathbf{u}_n^{(T)},\ \mathbf{u}_n^{(A)}$ | 经冻结段落级编码器提取的标题与摘要 768 维字段语义向量 |
| $\mathbf{e}_{\text{type}}^{(k)},\ \mathbf{H}_{\text{doc}}$ | 可学习字段类型嵌入（$k\in\{1,2\}$）与文档级 Transformer 输出矩阵 |
| $\mathbf{h}_n^{\text{text}} \in \mathbb{R}^d$ | 分层文本语义特征提取分支输出的静态文本语义表征 |
| $\mathbf{s}_i^{t^-},\ \mathbf{s}_i^t$ | 文献节点 $i$ 在时刻 $t$ 事件处理前（$t^-$）与更新后（$t$）的记忆向量 |
| $\mathbf{m}_{i\to j}^t,\ \mathbf{m}_i^t$ | 时刻 $t$ 的有向交互消息及节点 $i$ 经批内聚合后的汇总消息 |
| $\phi(\Delta t)$ | 将时间差 $\Delta t = t - t_j$ 映射至 $d_{\text{time}}$ 维的连续时间编码函数 |
| $\mathcal{N}_i^t$ | 文献 $i$ 在时刻 $t$ 之前可见的历史一跳时序引文邻域集合 |
| $\mathbf{h}_n^{l,t},\ \mathbf{h}_n^{\text{temp}}(t)$ | 第 $l$ 层时序图注意力输出与节点 $n$ 在时刻 $t$ 的动态时序表征 |
| $\mathbf{g}_n^t,\ \mathbf{z}_n(t) \in \mathbb{R}^d$ | 跨模态门控自适应权重向量与文献动态融合表示 |
| $\mathcal{L}_{\mathrm{BPR}},\ \mathcal{L}_{\mathrm{cls}}$ | 时序引文链接预测成对排序损失与下游文献主题分类交叉熵损失 |

#### 3.2.2 模型架构

本章提出的 TNPR 模型总体结构如图 3-1 所示，由分层文本语义特征提取分支、连续时间动态引文网络分支和跨模态门控融合模块协同组成。

![TNPR 整体模型架构](figures/fig_3_1_tnpr_architecture.drawio.png)

*图 3-1 TNPR 整体模型架构*

（1）**分层文本语义特征提取分支**：在段落级利用冻结参数的 SciBERT[@Beltagy2019SciBERT] 分别编码标题与摘要词元序列并池化；在文档级叠加字段类型嵌入，经单层 Transformer 交互与多头注意力池化投影得到紧致的静态文本表征 $\mathbf{h}_n^{\text{text}}$。

（2）**连续时间动态引文网络分支**：借鉴 TGN 连续时间记忆框架[@Rossi2020TGN]，首先以 $\mathbf{s}_i^0 = \mathbf{h}_i^{\text{text}}$ 为新节点赋予文本语义锚定初始记忆；每当发生引文事件时，结合连续时间编码 $\phi(\Delta t)$ 不对称构造施引端与被引端消息并批内聚合，再通过 GRU 单元更新持久记忆 $\mathbf{s}_i^t$；随后通过 $L$ 层时序图注意力聚合合法历史邻域 $\mathcal{N}_i^t$，缓解记忆陈旧并输出动态时序表征 $\mathbf{h}_n^{\text{temp}}(t)$。

（3）**跨模态门控融合与下游适配**：依据静态与动态特征分布计算维度级门控权重 $\mathbf{g}_n^t$，对 $\mathbf{h}_n^{\text{text}}$ 与 $\mathbf{h}_n^{\text{temp}}(t)$ 进行逐元素自适应加权融合，得到时刻感知表示 $\mathbf{z}_n(t)$。该表示主任务端采用时序因果负采样下的成对 BPR 排序损失优化，并在下游扩展至主题分类头及第 4 章密集检索索引。训练期间严格执行“先依托上一批记忆算损回传、再延迟写入本批交互消息”的批处理协议，防止批内未来信息泄露。

### 3.3 时序网络增强的文献表示学习

#### 3.3.1 分层文本语义特征提取

论文标题短小精悍、高度浓缩方法核心与研究主题，而摘要篇幅较长、侧重背景动机与实验概述。若直接将二者拼接输入编码器做整体池化，标题中的关键学术术语极易被摘要长序列稀释。受分层文档注意力架构启发[@Gu2022HAtten]，本节采用图 3-2 所示的“段落级编码—文档级融合”两阶段结构提取文献静态语义表征。

![分层文本语义特征提取模块结构](figures/fig_3_2_hierarchical_text_encoder.drawio.png)

*图 3-2 分层文本语义特征提取模块结构*

**（1）冻结主干的段落级编码器（Paragraph Encoder）**

设文献 $n$ 的标题序列为 $T_n = [w_1^{(T)}, \dots, w_{|T_n|}^{(T)}]$，摘要序列为 $A_n = [w_1^{(A)}, \dots, w_{|A_n|}^{(A)}]$。本模块选取面向科学论文预训练的 SciBERT 作为词元编码主干并冻结全部参数[@Beltagy2019SciBERT]，兼顾科技词表覆盖度与全库离线预计算效率。将 $T_n$ 与 $A_n$ 分别输入 SciBERT 获取末端隐状态序列，去除填充位后执行掩码平均池化，生成 768 维标题语义向量 $\mathbf{u}_n^{(T)}$ 与摘要语义向量 $\mathbf{u}_n^{(A)}$：

$$
\mathbf{u}_n^{(T)} = \frac{1}{|T_n|}\sum_{k=1}^{|T_n|} \operatorname{SciBERT}(T_n)_k \in \mathbb{R}^{768},\qquad
\mathbf{u}_n^{(A)} = \frac{1}{|A_n|}\sum_{k=1}^{|A_n|} \operatorname{SciBERT}(A_n)_k \in \mathbb{R}^{768}.
\tag{3-2}
$$

其中，$\operatorname{SciBERT}(\cdot)_k$ 为第 $k$ 个有效词元的隐藏层输出。独立池化使标题核心词与摘要语境在同维空间内互不干扰地得到保留。

**（2）可训练的文档级编码器（Document Encoder）**

获得字段向量后，轻量可训练的文档级编码器负责对齐并融合不同粒度的文本语义。首先叠加可学习的字段类型嵌入 $\mathbf{e}_{\text{type}}^{(1)}, \mathbf{e}_{\text{type}}^{(2)} \in \mathbb{R}^{768}$ 以区分标题与摘要字段身份，拼合构建文档特征矩阵 $\mathbf{U}_n^{(0)}$：

$$
\tilde{\mathbf{u}}_n^{(T)} = \mathbf{u}_n^{(T)} + \mathbf{e}_{\text{type}}^{(1)},\qquad
\tilde{\mathbf{u}}_n^{(A)} = \mathbf{u}_n^{(A)} + \mathbf{e}_{\text{type}}^{(2)},\qquad
\mathbf{U}_n^{(0)} = \bigl[\tilde{\mathbf{u}}_n^{(T)};\,\tilde{\mathbf{u}}_n^{(A)}\bigr] \in \mathbb{R}^{2\times 768}.
\tag{3-3}
$$

继而输入单层可训练 Transformer 编码层建立标题与摘要间的双向自注意力交互[@Vaswani2017Transformer]，使宏观题旨与详细论述相互校准并输出上下文感知隐状态矩阵 $\mathbf{H}_{\text{doc}}$：

$$
\mathbf{H}_{\text{doc}} = \operatorname{TransformerLayer}\bigl(\mathbf{U}_n^{(0)}\bigr) = \bigl[\tilde{\mathbf{h}}_n^{(T)};\,\tilde{\mathbf{h}}_n^{(A)}\bigr] \in \mathbb{R}^{2\times 768}.
\tag{3-4}
$$

随后通过多头注意力池化（Multi-Head Attention Pooling）聚合两个字段。设池化头数为 $H_{\text{pool}}$，第 $p$ 个头具备可学习查询向量 $\mathbf{q}_{\text{pool}}^{(p)} \in \mathbb{R}^{d_p}$ 与线性投影 $\mathbf{W}_K^{(p)}, \mathbf{W}_V^{(p)} \in \mathbb{R}^{d_p \times 768}$（$d_p = 768 / H_{\text{pool}}$），其字段注意力权重与池化向量定义为

$$
\alpha_{n,k}^{(p)} = \frac{\exp\!\left(\frac{\left(\mathbf{q}_{\text{pool}}^{(p)}\right)^\top \mathbf{W}_K^{(p)}\mathbf{H}_{\text{doc}}[k]}{\sqrt{d_p}}\right)}{\sum_{r\in\{T,A\}} \exp\!\left(\frac{\left(\mathbf{q}_{\text{pool}}^{(p)}\right)^\top \mathbf{W}_K^{(p)}\mathbf{H}_{\text{doc}}[r]}{\sqrt{d_p}}\right)},\qquad
\mathbf{c}_n^{(p)} = \sum_{k\in\{T,A\}} \alpha_{n,k}^{(p)}\,\mathbf{W}_V^{(p)}\mathbf{H}_{\text{doc}}[k],
\tag{3-5}
$$

其中，$\mathbf{H}_{\text{doc}}[k]$（$k \in \{T, A\}$）表示矩阵对应行向量。拼接各头结果并经线性投影矩阵 $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{d \times 768}$ 与偏置 $\mathbf{b}_{\text{proj}} \in \mathbb{R}^{d}$ 映射至统一表示空间，得到文献静态语义表征 $\mathbf{h}_n^{\text{text}}$：

$$
\mathbf{h}_n^{\text{text}} = \mathbf{W}_{\text{proj}} \bigl[\mathbf{c}_n^{(1)} \parallel \mathbf{c}_n^{(2)} \parallel \dots \parallel \mathbf{c}_n^{(H_{\text{pool}})}\bigr] + \mathbf{b}_{\text{proj}} \in \mathbb{R}^{d}.
\tag{3-6}
$$

其中，$\parallel$ 表示向量拼接。第 4 章中的查询侧分层编码器将沿用这一双层设计，确保推荐阶段查询向量与本章候选文本特征保持同构语义对齐。

#### 3.3.2 时序引文网络建模

为刻画论文在引文交互流中的连续动态演进，本节基于连续时间动态引文网络构建图 3-3 所示的时序建模分支，包含语义初始化、方向敏感消息传递、GRU 记忆更新与多层时序图注意力聚合四个步骤。

![时序引文网络建模与记忆更新流程](figures/fig_3_3_temporal_citation_network.drawio.png)

*图 3-3 时序引文网络建模与记忆更新流程*

**（1）语义锚定的节点记忆初始化**

传统 TGN 将未观测交互节点初始化为全零向量[@Rossi2020TGN]，致使新发表文献在缺乏足够引用积累前丧失特征区分度。TNPR 直接利用 3.3.1 节产出的静态文本表征锚定新节点首次入库时的初始记忆：

$$
\mathbf{s}_i^0 = \mathbf{h}_i^{\text{text}} \in \mathbb{R}^{d}.
\tag{3-7}
$$

该设定使零引文或极低引文度论文自发表时刻起即处于语义合理的特征区域，后续新发引文在此语义基线上连续迭代。

**（2）双向消息构造、连续时间编码与批内聚合**

文献引用具有严格的有向角色差异：施引行为体现了技术需求与溯源拓展，被引行为反映了核心贡献的学术扩散。当原始消息缓存池（Raw Message Store）中的历史事件 $e_{ij}^t$ 参与状态更新时，TNPR 基于事件发生前双方的持久记忆 $\mathbf{s}_i^{t^-}$ 与 $\mathbf{s}_j^{t^-}$，分别通过施引端函数 $\operatorname{msg}_s$ 与被引端函数 $\operatorname{msg}_d$ 构造有向交互消息：

$$
\begin{aligned}
\mathbf{m}_{i\to i}^t &= \operatorname{msg}_s\bigl(\mathbf{s}_i^{t^-},\,\mathbf{s}_j^{t^-},\,\Delta t_i,\,\mathbf{e}_{ij}^t\bigr) = \operatorname{MLP}_s\bigl(\mathbf{s}_i^{t^-} \parallel \mathbf{s}_j^{t^-} \parallel \phi(\Delta t_i) \parallel \mathbf{e}_{ij}^t\bigr), \\
\mathbf{m}_{j\to j}^t &= \operatorname{msg}_d\bigl(\mathbf{s}_j^{t^-},\,\mathbf{s}_i^{t^-},\,\Delta t_j,\,\mathbf{e}_{ij}^t\bigr) = \operatorname{MLP}_d\bigl(\mathbf{s}_j^{t^-} \parallel \mathbf{s}_i^{t^-} \parallel \phi(\Delta t_j) \parallel \mathbf{e}_{ij}^t\bigr),
\end{aligned}
\tag{3-8}
$$

其中，$\operatorname{MLP}_s$ 与 $\operatorname{MLP}_d$ 为两层独立感知机（简记到达施引端与被引端的事件消息为 $\mathbf{m}_{i\to j}^t$ 触发的节点更新消息）；$\Delta t_i = t - t_i^{\mathrm{last}}$、$\Delta t_j = t - t_j^{\mathrm{last}}$ 为距上次记忆更新的时间间隔；$\mathbf{e}_{ij}^t$ 为有向边特征。参考 TGAT 的 Bochner 谐波时间编码[@Xu2020TGAT]，利用 $d_{\text{time}}/2$ 组可学习频率 $\omega_1,\dots,\omega_{d_{\text{time}}/2}$ 将连续间隔 $\Delta t \ge 0$ 映射为 $d_{\text{time}}$ 维向量（$d_{\text{time}}$ 取偶数）：

$$
\phi(\Delta t) = \sqrt{\frac{2}{d_{\text{time}}}} \Bigl[\cos(\omega_1 \Delta t),\,\sin(\omega_1 \Delta t),\,\dots,\,\cos(\omega_{d_{\text{time}}/2} \Delta t),\,\sin(\omega_{d_{\text{time}}/2} \Delta t)\Bigr]^\top \in \mathbb{R}^{d_{\text{time}}}.
\tag{3-9}
$$

针对单个时间批次内可能触发多次交互的节点，引入批内聚合函数 $\operatorname{agg}(\cdot)$ 将该节点收到的 $b$ 条原始消息规约为单条聚合向量 $\mathbf{m}_i^t$：

$$
\mathbf{m}_i^t = \operatorname{agg}\bigl(\mathbf{m}_i^{t_1},\,\mathbf{m}_i^{t_2},\,\dots,\,\mathbf{m}_i^{t_b}\bigr),
\tag{3-10}
$$

其中，$\operatorname{agg}(\cdot)$ 可选用最近消息保留（$\operatorname{last}$，取最大时间戳对应消息以凸显最近动态）或批内均值（$\operatorname{mean}$，取算术平均以均衡吸收同批多篇关联交互）。

**（3）基于 GRU 的节点历史记忆更新**

随后，利用门控循环单元（GRU）依据 $\mathbf{m}_i^t$ 动态平衡既有记忆留存与新增交互吸纳。记 GRU 重置门为 $\mathbf{r}_i^t$、更新门为 $\mathbf{u}_i^{\mathrm{gru},t}$（避免与输出表征 $\mathbf{z}_n(t)$ 混用），状态更新过程表示为

$$
\begin{aligned}
\mathbf{r}_i^t &= \sigma\bigl(\mathbf{W}_r \mathbf{m}_i^t + \mathbf{U}_r \mathbf{s}_i^{t^-} + \mathbf{b}_r\bigr), \\
\mathbf{u}_i^{\mathrm{gru},t} &= \sigma\bigl(\mathbf{W}_u \mathbf{m}_i^t + \mathbf{U}_u \mathbf{s}_i^{t^-} + \mathbf{b}_u\bigr), \\
\tilde{\mathbf{s}}_i^t &= \tanh\bigl(\mathbf{W}_s \mathbf{m}_i^t + \mathbf{U}_s (\mathbf{r}_i^t \odot \mathbf{s}_i^{t^-}) + \mathbf{b}_s\bigr), \\
\mathbf{s}_i^t &= \bigl(\mathbf{1} - \mathbf{u}_i^{\mathrm{gru},t}\bigr) \odot \mathbf{s}_i^{t^-} + \mathbf{u}_i^{\mathrm{gru},t} \odot \tilde{\mathbf{s}}_i^t,
\end{aligned}
\tag{3-11}
$$

其中，$\sigma(\cdot)$ 为 Sigmoid 函数，$\odot$ 为逐元素乘积，$\mathbf{W}_*, \mathbf{U}_*, \mathbf{b}_*$ 为 GRU 可训练参数矩阵与偏置。迭代更新后的记忆 $\mathbf{s}_i^t \in \mathbb{R}^d$ 将节点历史演化压缩于定长潜空间中。

**（4）多层时序图注意力嵌入生成**

当文献在较长时期内未产生直接交互时，其节点记忆 $\mathbf{s}_n^t$ 可能滞后于所处引文社区的整体发展，即存在记忆陈旧（Memory Staleness）问题[@Rossi2020TGN]。为此，模型引入 $L$ 层时序图注意力机制[@Xu2020TGAT;@Rossi2020TGN]，在时刻 $t$ 实时聚合节点 $n$ 历史一跳时序邻域 $\mathcal{N}_n^t = \{(j, t') \mid (e_{nj}^{t'} \in \mathcal{E}(t) \text{ 或 } e_{jn}^{t'} \in \mathcal{E}(t)),\, t' < t\}$ 内最近 $K_{\mathrm{nbr}}$ 个邻域节点状态。置 $\mathbf{h}_n^{0,t} = \mathbf{s}_n^t$，第 $l$ 层（$l=1,\dots,L$）的查询向量 $\mathbf{q}_n^{l,t}$ 与邻居键值矩阵 $\mathbf{K}_n^{l,t}, \mathbf{V}_n^{l,t}$ 构造如下：

$$
\begin{aligned}
\mathbf{q}_n^{l,t} &= \mathbf{h}_n^{l-1,t} \parallel \phi(0), \\
\mathbf{K}_n^{l,t} = \mathbf{V}_n^{l,t} &= \Bigl[\,\mathbf{h}_{j_1}^{l-1,t} \parallel \mathbf{e}_{nj_1}^{t_1} \parallel \phi(t - t_1),\,\dots,\,\mathbf{h}_{j_k}^{l-1,t} \parallel \mathbf{e}_{nj_k}^{t_k} \parallel \phi(t - t_k)\,\Bigr]^\top,
\end{aligned}
\tag{3-12}
$$

其中，$(j_r, t_r) \in \mathcal{N}_n^t$（$r=1,\dots,k \le K_{\mathrm{nbr}}$）严格满足因果时序条件 $t_r < t$。经多头注意力计算邻域上下文 $\tilde{\mathbf{h}}_n^{l,t}$ 并融合中心节点残差特征，逐层更新节点动态嵌入：

$$
\begin{aligned}
\tilde{\mathbf{h}}_n^{l,t} &= \operatorname{MultiHeadAttention}^{(l)}\bigl(\mathbf{q}_n^{l,t},\,\mathbf{K}_n^{l,t},\,\mathbf{V}_n^{l,t}\bigr), \\
\mathbf{h}_n^{l,t} &= \mathbf{W}_2^{(l)} \operatorname{ReLU}\!\Bigl(\mathbf{W}_1^{(l)}\bigl[\mathbf{h}_n^{l-1,t} \parallel \tilde{\mathbf{h}}_n^{l,t}\bigr] + \mathbf{b}_1^{(l)}\Bigr) + \mathbf{b}_2^{(l)}.
\end{aligned}
\tag{3-13}
$$

经过 $L$ 层消息传递，节点能够穿透邻域静止期感知多跳引文演进趋势，取最顶层输出记为时序网络表征 $\mathbf{h}_n^{\text{temp}}(t) = \mathbf{h}_n^{L,t} \in \mathbb{R}^d$。

#### 3.3.3 跨模态门控融合

在查询时刻 $t$，静态文本表征 $\mathbf{h}_n^{\text{text}}$ 保留论文发表时的固有语义基调，时序表征 $\mathbf{h}_n^{\text{temp}}(t)$ 则承载其连续演化结构信号。二者效用随文献生命周期动态变化：冷启动文献邻域稀疏，主要依赖静态内容锚定；跨周期经典文献虽摘要术语固定，却可借助演进中的引文邻域重塑当下定位。直接拼接或定权相加无法表达这一状态依赖的模态权衡。为此，本节设计维度级跨模态门控融合机制，首先通过线性投影与 Sigmoid 函数计算各特征通道的自适应权重向量 $\mathbf{g}_n^t$：

$$
\mathbf{g}_n^t = \sigma\Bigl(\mathbf{W}_g \bigl[\mathbf{h}_n^{\text{text}} \parallel \mathbf{h}_n^{\text{temp}}(t)\bigr] + \mathbf{b}_g\Bigr) \in (0, 1)^{d}.
\tag{3-14}
$$

其中，$\mathbf{W}_g \in \mathbb{R}^{d \times 2d}$、$\mathbf{b}_g \in \mathbb{R}^{d}$ 为可训练门控参数。随后沿维度执行凸组合，输出文献 $n$ 在时刻 $t$ 的动态融合表示 $\mathbf{z}_n(t)$：

$$
\mathbf{z}_n(t) = \mathbf{g}_n^t \odot \mathbf{h}_n^{\text{text}} + \bigl(\mathbf{1} - \mathbf{g}_n^t\bigr) \odot \mathbf{h}_n^{\text{temp}}(t) \in \mathbb{R}^{d}.
\tag{3-15}
$$

逐维门控允许模型在冷启动期将对应通道推近静态语义分支以保障退化安全性，同时在活跃演化节点的不同潜空间维度上按需放大时序结构信号。

#### 3.3.4 训练目标与损失函数

TNPR 采用成对排序主目标联合防信息泄露批处理协议进行端到端优化，并支持直接扩展至下游节点分类评估。

**（1）时序引文链接预测主任务（BPR 损失）**

针对时刻 $t$ 发生的有向引文边 $e_{ij}^t$，取施引文献 $\mathbf{z}_i(t)$ 与被引文献 $\mathbf{z}_j(t)$ 按顺序拼接并经两层感知机预测成边倾向得分：

$$
\operatorname{Score}(e_{ij}^t) = \operatorname{MLP}_{\text{link}}\bigl(\mathbf{z}_i(t) \parallel \mathbf{z}_j(t)\bigr) \in \mathbb{R}.
\tag{3-16}
$$

鉴于引文边高度稀疏且未引用文献未必与施引文章无关，模型采用贝叶斯个性化排序（Bayesian Personalized Ranking，简称 BPR）成对损失取代逐点分类。对每条正样本边 $(i, j, t)$，仅在时刻 $t$ 之前已发表且尚未被 $i$ 引用的时间合法候选节点集 $\mathcal{V}_t \setminus (\mathcal{N}_i^{t,\text{out}} \cup \{i, j\})$ 中采样负样本 $k$（杜绝借未发表未来文献带来的捷径偏差），结合 $L_2$ 正则化构造总损失：

$$
\mathcal{L}_{\mathrm{BPR}} = -\sum_{(i,j,k,t)\in\mathcal{B}_{\mathrm{train}}} \ln \sigma\Bigl(\operatorname{Score}(e_{ij}^t) - \operatorname{Score}(e_{ik}^t)\Bigr) + \lambda \|\Theta\|_2^2.
\tag{3-17}
$$

其中，$\mathcal{B}_{\mathrm{train}}$ 为按时间切片组织的训练四元组批次，$\Theta$ 为模型可训练参数全集，$\lambda$ 为正则化系数。

**（2）下游文献主题分类扩展**

为验证融合表示脱离链路预测场景后的语义泛化能力，引入多分类节点主题分类任务。对携带学科标签 $y_n \in \{1, \dots, C\}$ 的文献，截取评估时刻 $T_{\mathrm{eval}}$ 前形成演化状态后的表示 $\mathbf{z}_n(T_{\mathrm{eval}})$，接入线性分类头并以交叉熵损失训练评估：

$$
\hat{\mathbf{y}}_n = \operatorname{softmax}\bigl(\mathbf{W}_c \mathbf{z}_n(T_{\mathrm{eval}}) + \mathbf{b}_c\bigr),\qquad
\mathcal{L}_{\mathrm{cls}} = -\frac{1}{|\mathcal{V}_{\mathrm{cls}}|}\sum_{n\in\mathcal{V}_{\mathrm{cls}}} \sum_{c=1}^{C} \mathbb{I}(y_n = c)\,\ln \hat{\mathbf{y}}_{n,c}.
\tag{3-18}
$$

其中，$\mathbf{W}_c \in \mathbb{R}^{C \times d}$、$\mathbf{b}_c \in \mathbb{R}^{C}$ 为分类层参数，$\mathbb{I}(\cdot)$ 为指示函数，$\mathcal{V}_{\mathrm{cls}}$ 为分类样本集合。

**（3）防信息泄露的批后延迟写回协议**

动态图批训练若直接将当前批次边提前写入节点记忆，会导致待预测目标自身特征泄露至预测过程[@Rossi2020TGN]。为此，TNPR 在每个时间有序批次 $\mathcal{B}_b = \{(i,j,t)\}$ 上严格执行如图 3-3 底端虚线框所示的四步延迟写回协议：第一，仅读取缓存池中**上一批次及更早**的历史交互，依据式（3-8）至式（3-11）向前推进节点记忆（新节点以式（3-7）初始化）；第二，固定该最新合法记忆及严格满足 $t' < t$ 的历史邻域，经式（3-12）至式（3-17）计算本批正负对 BPR 损失并反向传播更新 $\Theta$；第三，完成梯度回传并分离计算图状态后，方才持久化刷新后的记忆 $\mathbf{s}_i \leftarrow \mathbf{s}_i^t$ 并将**本批真实交互事件**写入 Raw Message Store 供后续批次使用；第四，测试评估及向第 4 章推荐检索库流式更新向量时保持完全一致的“先预测、后写回”时序因果逻辑。
