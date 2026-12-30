# Improving Temporal Link Prediction via Temporal Walk Matrix Projection

> **中文译名**：基于时序游走矩阵投影的时序链接预测改进方法
> **作者与机构**：Xiaodong Lu, Leilei Sun\*, Tongyu Zhu, Weifeng Lv（北京航空航天大学 CCSE Lab）
> **发表会议 / 年份**：NeurIPS 2024（38th Conference on Neural Information Processing Systems）
> **研究标签**：`Temporal Graph` `Temporal Link Prediction` `Relative Encoding` `Random Projection` `Graph Neural Networks`
> **代码 / 项目主页**：https://github.com/lxd99/TPNet
> **一句话总结（TL;DR）**：本文将现有时序链接预测中的相对编码统一为“时序游走矩阵的函数”，并提出带时间衰减的时序游走矩阵及基于随机特征传播的隐式维护框架 **TPNet**，在 13 个动态图基准上取得综合排名第一（Transductive 随机负采样下平均排名 1.08），同时相比 SOTA 基线 DyGFormer 实现最高 **33.3×** 的推理加速。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 许多现实世界的动态系统（如在线推荐、社交交互、信息传播）可抽象为**连续时间时序图（Continuous-time Temporal Graph）**，其中节点代表实体，带时间戳的边代表交互事件。
- **时序链接预测（Temporal Link Prediction）**旨在基于历史交互预测未来两个节点之间是否会发生交互，是理解动态图演化规律的核心任务。
- 早期方法（node-wise methods，如 JODIE、TGAT、TGN、GraphMixer）独立地从节点 $u$ 和 $v$ 的 $k$-hop 子图中学习表示 $h_u(t), h_v(t)$，但正如论文图 1 的反例所示：若两个节点局部结构同构，独立表示无法区分它们与目标节点之间的成对关联（pairwise information）。因此，近年来的主流强基线（link-wise methods，如 CAWN、NAT、PINT、DyGFormer）普遍引入**相对编码（Relative Encoding）**作为节点附加特征，以显式注入成对结构信息。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（概念碎片化，缺乏统一视角）**：现有相对编码（DyGFormer 的邻居共现计数、PINT 的时序游走计数、NAT 的哈希缓存、CAWN 的因果匿名游走采样）均源自各自独立的启发式设计，缺乏统一数学框架来剖析它们之间的内在联系并指导新编码设计。
- **痛点 2（方法设计忽略时间信息或引入采样误差）**：除 CAWN 外，现有方法（DyGFormer、PINT、NAT）构造相对编码时仅关注结构连通性（对每条时序游走均赋予常数权重 $1$），忽略了交互发生时间先后带来的**时间衰减效应**；而 CAWN 虽考虑了时间信息，但依赖蒙特卡洛游走采样估计，引入较大估计误差。
- **痛点 3（计算与存储效率瓶颈严重）**：现有 link-wise 方法对每条待预测边都需从头执行耗时的图查询操作（如游走采样或邻域交集查询），在 LastFM 和 MOOC 上相对编码构造占总运行时间的 70% 以上（DyGFormer 甚至高达 91.6%–93.6%）；若像 PINT 一样显式存储时序游走矩阵，空间复杂度高达 $O((k+1)n^2)$，在边数达到 $10^7$ 时即发生显存溢出（OOM）。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：给定连续时间时序图 $\mathcal{G} = [(\{u_1, v_1\}, t_1), (\{u_2, v_2\}, t_2), \dots]$（$0 \le t_1 \le t_2 \le \dots$），如何在 $t$ 时刻之前的所有历史交互 $\{(\{u', v'\}, t') \mid t' < t\}$ 基础上，以**理论有保障、计算与存储高效、且同时融合时间与结构信息**的方式为任意候选边 $(u, v, t)$ 注入成对信息，并预测其发生概率 $p^t_{u,v} \in (0,1)$？
- **主要贡献**：
  1. **统一理论视角（Concept）**：证明现有主流相对编码（DyGFormer、PINT、NAT、CAWN）均可统一表示为 $k$ 阶**时序游走矩阵（Temporal Walk Matrix）**的函数 $r^{w|u} = g([A^{(0)}_{u,w}(t), A^{(1)}_{u,w}(t), \dots, A^{(k)}_{u,w}(t)])$，不同方法本质上对应不同的游走打分函数 $s(W)$ 与特征提取函数 $g(\cdot)$。
  2. **高效模型设计（TPNet）**：提出结合时间衰减效应的新型时序游走矩阵（$s(W) = \prod_{i=1}^k e^{-\lambda(t - t_i)}$），并设计**随机特征传播（Random Feature Propagation）**机制在低维节点表示 $H^{(0)}, \dots, H^{(k)} \in \mathbb{R}^{n \times d_R}$ 中隐式维护该矩阵；更新仅需 $O(kd_R)$ 时间、存储仅需 $O((k+1)nd_R)$ 空间，且维护的表示可在不同待测链接间共享，彻底消除重复图查询。
  3. **理论保证与全面实验验证**：从 Johnson-Lindenstrauss 引理出发证明所维护的节点表示是时序游走矩阵的精确随机投影（Theorem 1）且高概率保内积（Theorem 2），给出可推广至其他时序游走矩阵的线性更新充要条件及算法（Appendix D）；在 13 个真实基准和合成超大图上验证了 TPNet 的 SOTA 精度、最高 33.3× 加速与近线性可扩展性。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - **连续时间时序图**：按时间戳非递减排列的无向交互序列 $\mathcal{G} = [(\{u_1, v_1\}, t_1), (\{u_2, v_2\}, t_2), \dots]$，$0 \le t_1 \le t_2 \le \dots$，节点总数 $n$，交互总数 $E$。
  - **节点与边辅助特征**：节点特征 $x_u \in \mathbb{R}^{d_N}$（13 个数据集中均无原始节点特征）和交互边特征 $e^t_{u,v} \in \mathbb{R}^{d_E}$（如 LIWC 172 维文本特征或 1–4 维权重/属性特征；部分数据集无边特征）。
  - **待预测目标边**：三元组 $(u, v, t)$，表示查询节点 $u$ 与 $v$ 在时刻 $t$ 是否会发生交互。
- **输入构造与预处理**：
  - **随机特征矩阵初始化（用于 NRM 模块）**：采样高斯随机矩阵 $P \in \mathbb{R}^{n \times d_R}$，其中每个元素独立同分布于 $\mathcal{N}(0, 1/d_R)$；初始化 $H^{(0)}(t) = P$，高阶表示 $H^{(1)}(t), \dots, H^{(k)}(t) \in \mathbb{R}^{n \times d_R}$ 为零矩阵（实验中取 $k=3, d_R = 10 \cdot \log(2E)$）。
  - **历史交互序列切片（用于 LLC 模块）**：为目标节点 $u$（及 $v$）提取时刻 $t$ 之前最近的 $m$ 条历史交互 $\mathcal{S}_u = [(\{u, w_1\}, t_1), \dots, (\{u, w_m\}, t_m)]$（实验中 $m=20$），不足 $m$ 条时以零填充。

### 2.2 整体处理流程（Overall Pipeline）
TPNet 由两大核心模块组成：**节点表示维护模块（NRM, Node Representation Maintaining）**在交互流到达时增量式维护隐含时序游走矩阵的随机投影表示；**链接似然计算模块（LLC, Link Likelihood Computing）**在预测时刻直接基于共享的节点表示解码成对特征，并结合历史交互的辅助特征经 MLP-Mixer 编码输出最终链接概率。

```mermaid
flowchart LR
    A["输入: 时序交互流 G 与待测边 (u, v, t)"] --> B["阶段一 NRM: 随机特征传播增量维护 H^(0)...H^(k)"]
    B --> C["阶段二 LLC-解码: 跨层内积 F_uv F_uv^T + ReLU/log + MLP 得到成对特征 f_uv"]
    A --> D["阶段三 LLC-序列编码: 最近 m 条交互 (节点/边/时间编码/相对编码序列) + MLP-Mixer"]
    C --> D
    C --> E["预测头: 2层 MLP([h_u, h_v, f_uv]) + Sigmoid"]
    D --> E
    E --> F["输出: 链接概率 p^t_{u,v}"]
```

1. **阶段一：节点表示维护模块（NRM — 时间衰减时序游走矩阵的隐式随机投影）**
   - **时序游走矩阵定义**：对于 $t$ 时刻一条 $k$ 步时序游走 $W = [(w_0, t_0), (w_1, t_1), \dots, (w_k, t_k)]$（$t = t_0 > t_1 > \dots > t_k$），定义带指数时间衰减的打分函数：
     $$s(W) = \prod_{i=1}^{k} e^{-\lambda(t - t_i)}, \quad A^{(k)}_{u,v}(t) = \sum_{W \in \mathcal{M}^k_{u,v}(t)} s(W)$$
     其中 $\lambda > 0$ 控制时间衰减速度，$A^{(0)}(t) = I$。
   - **随机特征传播更新（Algorithm 1）**：每当新交互 $(u, v, t)$ 到达时，按 $l = k \to 1$ 逆序更新 $u, v$ 的各层表示（式 4）：
     $$H^{(l)}_u(t^+) = H^{(l)}_u(t) + e^{\lambda t} \cdot H^{(l-1)}_v(t), \quad H^{(l)}_v(t^+) = H^{(l)}_v(t) + e^{\lambda t} \cdot H^{(l-1)}_u(t)$$
     若同一时间戳存在多条并发交互，采用批次更新机制（Appendix C, Algorithm 3）先独立累积增量 $\Delta H^{(l)}$ 再统一叠加。
   - **理论保证**：Theorem 1 证明 $e^{-\lambda l t} H^{(l)}(t) = A^{(l)}(t) P$ 恒成立；Theorem 2 基于 Johnson-Lindenstrauss 引理证明当 $d_R \ge \frac{24}{\epsilon^2}\log(4^{1/3}(k+1)n)$ 时，任意两层节点表示的内积 $\langle \bar{H}^{(l_1)}_u(t), \bar{H}^{(l_2)}_v(t) \rangle$ 以至少 $1 - \frac{1}{(k+1)n}$ 的概率逼近对应时序游走矩阵行的真实内积 $\langle A^{(l_1)}_u(t), A^{(l_2)}_v(t) \rangle$。

2. **阶段二：成对特征解码（Pairwise Feature Decoding）**
   - 为同时捕获 $u, v$ 所有阶数游走表示之间的相关性（而不局限于第 0 层与其他层的内积），取出缩放后的全层表示 $F_* = [e^{-\lambda \cdot 0 \cdot t} H^{(0)}_*, \dots, e^{-\lambda k t} H^{(k)}_*] \in \mathbb{R}^{(k+1)\times d_R}$（$* \in \{u, v\}$），拼接得 $F_{u,v} = [F_u; F_v] \in \mathbb{R}^{2(k+1)\times d_R}$。
   - 计算所有行之间的成对内积并展平：$\tilde{f}_{u,v} = \operatorname{flat}(F_{u,v} F_{u,v}^\top) \in \mathbb{R}^{4(k+1)^2}$。
   - 经非负截断、对数缩放与 MLP 映射得到最终成对特征：
     $$f_{u,v} = \operatorname{MLP}\!\left(\log(\operatorname{ReLU}(\tilde{f}_{u,v}) + 1)\right)$$
     其中 $\operatorname{ReLU}(\cdot)$ 消除随机投影产生的负值误差（真实游走内积非负），$\log(\cdot + 1)$ 压缩不同层间跨越多个数量级的范数差异，防止梯度不稳定与数值溢出。

3. **阶段三：辅助特征学习与链接概率预测（Auxiliary Feature Learning & Prediction）**
   - 对节点 $u$ 的最近 $m$ 条交互 $\mathcal{S}_u$，分别构造四个序列特征：邻居节点特征 $X_{u,N} \in \mathbb{R}^{m \times d_N}$、边特征 $X_{u,E} \in \mathbb{R}^{m \times d_E}$、周期性时间编码 $X_{u,T} = [\phi(t - t_1), \dots, \phi(t - t_m)] \in \mathbb{R}^{m \times d_T}$（$\phi(\Delta t) = [\cos(w_1 \Delta t), \dots, \cos(w_{d_T} \Delta t)]$），以及注入相对编码的成对特征序列 $X_{u,F} = [f_{u,w_1} \oplus f_{v,w_1}, \dots, f_{u,w_m} \oplus f_{v,w_m}] \in \mathbb{R}^{m \times 8(k+1)^2}$。
   - 拼接四类特征并经 MLP 映射得到 $Z^{(0)}_u = \operatorname{MLP}([X_{u,N}, X_{u,E}, X_{u,T}, X_{u,F}]) \in \mathbb{R}^{m \times d}$，随后堆叠多层 **MLP-Mixer**（式 6，含 LayerNorm、GeLU 与残差连接）建模序列内的时间与结构依赖，最后通过均值池化得节点嵌入 $h_u = \operatorname{MEAN}(Z^{(l)}_u)$（$h_v$ 同理）。
   - 将 $[h_u, h_v, f_{u,v}]$ 输入两层 MLP（输出层接 Sigmoid）预测链接发生概率 $p^t_{u,v}$。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：预测给定时刻 $t$ 候选节点对 $(u, v)$ 发生交互的二分类概率 $p^t_{u,v} = \operatorname{MLP}([h_u, h_v, f_{u,v}]) \in (0, 1)$。
- **训练目标与损失函数（Training Objective / Loss）**：论文明确说明训练与测试流程严格沿用 DyGLib [9] 的统一管线，但**文中未明确说明**具体的损失函数数学公式、优化器类型、学习率及批大小等训练细节。
- **推理阶段输出方式（Inference）**：在测试集（涵盖 Transductive 与 Inductive 两种设定及 Random / Historical / Inductive 三种负采样策略）上，由两层 MLP + Sigmoid 直接输出正负样本边的连续概率分数 $p^t_{u,v}$，用于计算 AP 与 AUC-ROC 排序指标。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

论文在 [16] 收集的 13 个动态链接预测标准基准数据集上进行评测（Table 3 & Appendix F.1），全部按时间顺序以 **70% / 15% / 15%** 划分训练集 / 验证集 / 测试集：

| 数据集名称 | 领域 / 来源 | 规模（节点数 / 交互边数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `Wikipedia` | Social（二分图） | 9,227 / 157,474 | 用户-页面编辑记录（1 个月，Unix 时间戳，152,757 个唯一时间步）；无节点特征，每条边含 172 维 LIWC 特征；标签为未来是否编辑 | 按时间 70% / 15% / 15% |
| `Reddit` | Social（二分图） | 10,984 / 672,447 | 用户-子版块发帖记录（1 个月，Unix 时间戳，669,065 步）；无节点特征，每条边含 172 维 LIWC 特征；标签为未来是否发帖 | 按时间 70% / 15% / 15% |
| `MOOC` | Interaction（二分图） | 7,144 / 411,749 | 学生-课程内容单元访问网络（17 个月，Unix 时间戳，345,600 步）；无节点特征，每条边含 4 维特征；标签为未来访问行为 | 按时间 70% / 15% / 15% |
| `LastFM` | Interaction（二分图） | 1,980 / 1,293,103 | 用户-歌曲收听网络（1 个月，Unix 时间戳，1,283,614 步）；无节点和边特征；标签为未来收听行为 | 按时间 70% / 15% / 15% |
| `Enron` | Social（非二分图） | 184 / 125,235 | Enron 公司员工间邮件往来（3 年，Unix 时间戳，22,632 步）；无节点和边特征；标签为未来邮件通信 | 按时间 70% / 15% / 15% |
| `Social Evo.` | Proximity（非二分图） | 74 / 2,099,519 | 本科宿舍手机近距离接触网络（8 个月，Unix 时间戳，565,932 步）；无节点特征，边含 2 维特征；标签为未来接触 | 按时间 70% / 15% / 15% |
| `UCI` | Social（非二分图） | 1,899 / 59,835 | 大学生在线消息通信网络（196 天，Unix 时间戳，58,911 步）；无节点和边特征；标签为未来发消息 | 按时间 70% / 15% / 15% |
| `Flights` | Transport（非二分图） | 13,169 / 1,927,145 | 疫情期间机场间航班网络（4 个月，按天粒度，122 步）；无节点特征，边含 1 维每日航班数权重；标签为未来航线连接 | 按时间 70% / 15% / 15% |
| `Can. Parl.` | Politics（非二分图） | 734 / 74,478 | 加拿大议员法案共同赞成投票网络（14 年，按年粒度，14 步）；无节点特征，边含 1 维年共同投票次数权重；标签为未来共同投票 | 按时间 70% / 15% / 15% |
| `US Legis.` | Politics（非二分图） | 225 / 60,396 | 美国参议员法案联合提案网络（12 届国会，按届粒度，12 步）；无节点特征，边含 1 维联合提案次数权重；标签为未来合作提案 | 按时间 70% / 15% / 15% |
| `UN Trade` | Economics（非二分图） | 255 / 507,497 | 181 国农产品贸易网络（32 年，按年粒度，32 步）；无节点特征，边含 1 维归一化进出口额权重；标签为未来贸易往来 | 按时间 70% / 15% / 15% |
| `UN Vote` | Politics（非二分图） | 201 / 1,035,742 | 联合国大会唱名表决共同赞成网络（72 年，按年粒度，72 步）；无节点特征，边含 1 维累计共同赞成权重；标签为未来共同赞成 | 按时间 70% / 15% / 15% |
| `Contact` | Proximity（非二分图） | 692 / 2,426,279 | 约 700 名大学生面对面近距离接触网络（1 个月，5 分钟粒度，8,064 步）；无节点特征，边含 1 维接触亲密度权重；标签为未来接触 | 按时间 70% / 15% / 15% |

> 补充说明：除上述 13 个真实数据集外，可扩展性实验（Section 4.2, Figure 5）还构造了平均度固定为 100、边数从 $10^5$ 到 $10^8$ 递增的合成随机时序图。所有真实数据集的负样本均采用 [16] 提出的三种负采样策略：**Random**（随机负采样）、**Historical**（历史负采样）与 **Inductive**（归纳负采样），并在 **Transductive**（预测训练期见过的节点间链接）与 **Inductive**（预测训练期未见过的新节点间链接）两种设定下分别评测。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `AP`（Average Precision） | ↑ | 精确率-召回率曲线下面积，衡量模型对正负样本边排序的综合精度（5 次重复实验均值 ± 标准差） | 预测准确性 |
| `AUC-ROC` | ↑ | 受试者工作特征曲线下面积，衡量模型区分正样本边与负样本边的排序能力（5 次重复实验均值 ± 标准差） | 预测准确性 |
| `Avg. Rank` | ↓ | 模型在 13 个数据集上的平均名次，用于综合比较跨数据集的整体表现 | 跨数据集综合排名 |
| `Relative Time per Epoch / Speedup` | ↓ / ↑ | 以 TPNet 单轮推理/运行时间为基准（1.0×）的相对耗时倍数，并统计相对编码构造耗时占比 | 计算效率 |
| `Running Time & GPU Memory` | ↓ | 随合成图边数（$10^5 \to 10^8$）增长的运行时间与显存占用曲线 | 可扩展性 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（11 个主流动态图方法）**：
  - **Node-wise / 记忆 / 序列 / 统计类**：`JODIE`（RNN 轨迹投影）、`DyRep`（深度时序点过程）、`TGAT`（Bochner 时间编码 + GAT）、`TGN`（动态记忆 + 图注意力）、`EdgeBank`（基于历史交互统计的非参数方法）、`TCL`（BFS 采样 + Graph Transformer）、`GraphMixer`（MLP-Mixer 序列编码）。
  - **Link-wise（含相对编码）**：`CAWN`（因果匿名游走采样）、`NAT`（字典/哈希缓存邻域表示）、`PINT`（单射消息传递 + 显式时序游走计数）、`DyGFormer`（长历史 Patching + 邻居共现编码，原 SOTA）。
- **关键实验设置**：
  - **TPNet 超参数**：节点表示层数 $l = 3$（即最高 3 步时序游走）、最近历史交互数 $m = 20$、节点表示维度 $d_R = 10 \cdot \log(2E)$（$E$ 为交互边数）。时间衰减系数 $\lambda \in [10^{-4}, 10^{-7}]$ 经网格搜索确定：`Contact` 为 $10^{-4}$；`MOOC`、`Can. Parl.`、`UN Vote` 为 $10^{-5}$；`Wikipedia`、`Reddit`、`Enron`、`Social Evo.`、`Flights`、`US Legis.` 为 $10^{-6}$；`LastFM`、`UCI`、`UN Trade` 为 $10^{-7}$。
  - **实现与硬件环境**：其余基线采用 DyGLib [9] 调优实现（NAT、PINT 采用官方代码并网格搜索超参）；硬件为 Ubuntu 服务器，配备 1× Intel Xeon Gold 6226R CPU @ 2.9GHz（64 核）与 4× GeForce RTX 3090 GPU（24 GB 显存）。所有实验均运行 5 次取均值与标准差。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果**：
  - **Transductive + Random 负采样（Table 1）**：TPNet 在 AP 与 AUC 上均取得 **Avg. Rank = 1.08**（远超次优的 DyGFormer 3.15 / 3.23、PINT 3.69 / 3.46 与 NAT 4.15 / 4.08），在 13 个数据集中的 **12 个**夺冠（仅在 `Can. Parl.` 上次于 DyGFormer，AP 为 90.28 vs. 97.36）。在部分数据集上提升尤为显著，如 `MOOC` AP 达 **96.39**（次优 TGN 89.15）、`UN Trade` AP 达 **87.24**（次优 NAT 73.95）、`UN Vote` AP 达 **75.12**（次优 NAT 70.45）。
  - **其他 5 种评测设定（Appendix G.1, Tables 6–10）**：在 Inductive + Random（AP 排名 1.23 / AUC 1.62）、Transductive + Historical（2.46 / 2.08）、Inductive + Historical（3.15 / 3.31）、Transductive + Inductive NS（2.85 / 3.23）以及 Inductive + Inductive NS（3.15 / 3.31）全部设定下，TPNet 均保持综合平均排名第一（注：附录表 6、8、10 的列标题将 TPNet 误印为 `RPNet`）。
- **消融实验（Table 2，在 7 个数据集上验证）**：
  - **`w/o NR`（移除随机特征传播维护的节点表示及成对解码特征）**：性能断崖式下跌（如 MOOC 96.39 → 83.21、LastFM 94.50 → 76.52、UN Trade 87.24 → 62.56、UN Vote 75.12 → 52.58），证明隐式维护的成对游走信息是性能核心来源。
  - **`w/o Time`（设 $\lambda = 0$，退化为纯结构游走计数）**：性能明显下降，在时间演化强的网络上尤为剧烈（如 US Legis. 80.58 → 71.83、UN Trade 87.24 → 65.98、UN Vote 75.12 → 54.80），验证了时间衰减建模的必要性。
  - **`w/o Scale`（移除成对特征解码中的 `log` 与 `ReLU`）**：性能大幅恶化，甚至在 LastFM 和 Enron 上出现数值溢出（`N/A`）；附录 Table 5 表明各层节点表示范数相差数个量级（如 Reddit 第 1/2/3 层平均范数分别为 $4.28\times 10^1$、$2.52\times 10^5$、$2.54\times 10^9$），不缩放会导致训练极不稳定。
- **维度敏感性、效率、可扩展性与局限性分析**：
  - **维度敏感性（Figure 3 & Figure 8）**：所需维度 $d_R$ 极小，稀疏图（MOOC、Wikipedia）甚至 $d_R=1$ 即可取得优异效果，稠密图（LastFM、Enron）约 $d_R=16$ 即可收敛，经验公式 $10\log(2E)$ 在所有数据集上均表现稳健。
  - **计算效率（Figure 4 & Figure 7）**：在 LastFM 上 TPNet 相比 DyGFormer 提速 **33.3×**、相比 CAWN 提速 **71.5×**（在 MOOC 上分别提速 **18.9×** 和 **31.0×**）。瓶颈剖析显示，DyGFormer 和 CAWN 分别有 **93.6%** 和 **73.5%** 的时间消耗在相对编码构造上，而 TPNet 仅占 **15.5%**。
  - **可扩展性（Figure 5 & Table 4）**：在边数从 $10^5$ 增至 $10^8$ 的合成图上，TPNet 运行时间近似线性增长、GPU 显存低于线性增长；而显式存储游走矩阵的 PINT 在 $10^7$ 边时即报 OOM。
  - **作者承认的局限性（Section 6）**：时序游走矩阵的构造方式（如固定的指数时间衰减）需要人工预先设定，对于具有**强长程依赖**的网络（例如 `Can. Parl.`，DyGFormer 通过长历史 Patching 表现更优）可能并非最优；未来值得探索自适应的矩阵构造与特征传播机制。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为第二章“动态图神经网络与时序链接预测”相关工作中的最新代表性文献（2024 NeurIPS），重点梳理“相对编码从启发式走向矩阵统一视角、从显式查询走向随机投影隐式维护”的技术演进脉络；若毕业论文涉及动态引文网络上的链接/引用预测，也可作为高效 link-wise 基线参考。
- **可借鉴之处**：
  1. **理论统一 + 瓶颈剖析的写作范式**：先将 4 类代表性 SOTA 统一到一个简洁公式（式 3），再用相对编码耗时占比实验（Figure 4 括号百分比）精准定位真瓶颈，随后引出带理论保证（JL 引理保内积）的增量算法，逻辑极为严密。
  2. **跨层内积解码与数值稳定技巧**：用 `log(ReLU(·) + 1)` 处理跨层高阶游走内积的指数级尺度差异，在设计多跳结构特征融合时非常实用。
- **批判性思考与可改进点**：
  1. **固定指数衰减的局限**：正如作者在 Section 6 所言，单一全局超参 $\lambda$ 的指数衰减假设所有交互都按相同速率遗忘，在学术引文网络等存在“睡美人论文（长程引用依赖）”或异质关系（作者/机构/论文/领域）的场景下可能不够灵活，可结合可学习/多尺度衰减系数或异质边类型权重进行扩展。
  2. **无节点特征数据集的覆盖局限**：实验所用的 13 个动态图基准均不含丰富节点特征（如论文文本语义嵌入），在文本属性图或学术异质图上，结构随机投影特征 $f_{u,v}$ 与预训练语言模型语义特征的协同融合机制仍有进一步验证空间。
