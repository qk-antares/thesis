# G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering

> **中文译名**：G-Retriever：面向文本图理解与问答的检索增强生成
> **作者与机构**：Xiaoxin He1, Yijun Tian2, Yifei Sun1, Nitesh V. Chawla2, Thomas Laurent3, Yann LeCun4,5, Xavier Bresson1, Bryan Hooi1（1National University of Singapore; 2University of Notre Dame; 3Loyola Marymount University; 4New York University; 5Meta AI）
> **发表会议 / 年份**：NeurIPS 2024（38th Conference on Neural Information Processing Systems）
> **研究标签**：`G-Retriever` `GraphRAG` `PCST` `Textual Graph` `GraphQA` `Soft Prompt Tuning`
> **代码 / 项目主页**：[https://github.com/XiaoxinHe/G-Retriever](https://github.com/XiaoxinHe/G-Retriever)
> **一句话总结（TL;DR）**：针对大语言模型处理真实大规模文本图时面临的上下文溢出、纯图软提示严重幻觉及现有 RAG 忽视拓扑连通性的痛点，本文提出面向通用文本图的首个 GraphRAG 框架 **G-Retriever**——将连通子图检索建模为**奖金收集斯坦纳树（PCST）**优化问题，并将 GNN 编码的图软提示与文本化子图联合输入 LLM，在自建标准化 **GraphQA** 基准（3 大领域）上全面领先基线，WebQSP 节点/Token 压缩率达 **99%** 且将图幻觉率降低 **54%**。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 现实世界大量数据天然表现为**文本属性图（Textual Graphs）**（如网页图、电商图、推荐系统、知识图谱、场景图），节点与边均携带丰富的自然语言属性。
- 现有“GNN + LLM”结合工作主要局限于传统图分类/节点分类任务，或在小型合成图上回答度、连通性、最短路径等基础结构查询，尚缺乏面向真实复杂文本图的通用对话式问答（“Chat with Your Graph”）框架与基准。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（Graph LLM 存在严重幻觉）**：借鉴多模态模型（如 MiniGPT-4 / GraphToken）将整张图用 GNN 编码为软提示喂给冻结 LLM 时，单一图嵌入难以无损记忆全图结构，导致 LLM 在问答中大量编造不存在的节点和边（Table 1 与 Table 5 实测基线完全合法图比例仅 **8%**）。
- **痛点 2（全图文本化无法扩展至大规模图）**：将数千节点和边的文本图直接展平为自然语言序列会远超 LLM 上下文窗口（如 WebQSP 单图平均高达 **100,627 tokens**），而简单截断会严重丢失关键证据。
- **痛点 3（现有 RAG 忽视一般图的拓扑结构）**：既有文本 RAG 或知识图谱 RAG（如 KAPING）往往孤立检索文本块或三元组，忽略节点邻域与起桥梁作用的连接路径，难以支撑多跳图推理。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：给定节点和边均含文本属性的真实大规模图 $G=(V, E, \{x_n\}_{n\in V}, \{x_e\}_{e\in E})$ 与自然语言问题 $x_q$，如何高效检索出一个**规模可控且拓扑连通的高相关子图 $S^*$**，并融合结构表示与文本表示让 LLM 生成忠实、准确、可解释的回答？
- **主要贡献**：
  1. **提出首个面向通用文本图的 GraphRAG 框架 `G-Retriever`**：将子图检索形式化为**奖金收集斯坦纳树（Prize-Collecting Steiner Tree, PCST）**优化问题（并通过“虚拟节点”技巧扩展支持边奖金），同时结合 GNN 图软提示与子图文本化，兼顾拓扑感知、可扩展性与抗幻觉。
  2. **构建标准化真实场景 `GraphQA` 基准**：将常识推理（ExplaGraphs）、视觉场景图理解（SceneGraphs）与多跳知识图谱问答（WebQSP）统一为标准 CSV 风格节点/边文本图格式，填补真实文本图 QA 基准空白。
  3. **全面的精度、效率与抗幻觉实证**：在冻结 LLM + Prompt Tuning 与 LoRA 微调设置下均全面超越基线；在 WebQSP 上压缩 **99%** 节点与 Token、训练提速 **67%**；在 SceneGraphs 人工忠实度评测中将“完全合法图”比例从 8% 提升至 **62%**（幻觉降低 54%）。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - **文本图 $G=(V, E, \{x_n\}_{n\in V}, \{x_e\}_{e\in E})$**：其中节点文本属性 $x_n \in D^{L_n}$、边文本属性 $x_e \in D^{L_e}$（$D$ 为词表，$L_n, L_e$ 为序列长度）。
  - **用户自然语言查询 $x_q$**：面向图内容的事实问答、推理或开放式创作指令。
- **输入构造与预处理**：
  - **离线嵌入索引**：使用冻结的预训练语言模型（**SentenceBert**）分别编码全部节点属性 $z_n = \text{LM}(x_n) \in \mathbb{R}^d$ 与边属性 $z_e = \text{LM}(x_e) \in \mathbb{R}^d$，存入近邻检索数据结构。
  - **图文本化（`textualize(·)`）**：将检索出的子图 $S^*$ 展平为类 CSV 文本列表——节点表（`node_id, node_attr`）+ 边表（`src, edge_attr, dst`），与查询 $x_q$ 拼接输入 LLM 词嵌入层。

### 2.2 整体处理流程（Overall Pipeline）
G-Retriever 由“索引 $\rightarrow$ 向量召回 $\rightarrow$ PCST 连通子图构建 $\rightarrow$ 双模态融合生成”四步组成：先用 SentenceBert 对查询和全图节点/边做余弦相似度 Top-$k$ 召回，再以 PCST 求解最大总奖金减去边代价的最优连通子图 $S^*$，最后并行经过“GNN + MLP 映射为图软提示 $\hat{h}_g$”与“子图文本化拼接查询经 LLM 嵌入层得 $h_t$”两条支路，拼接 $[\hat{h}_g; h_t]$ 送入 LLM 生成答案。

```mermaid
flowchart LR
    G["文本图 G=(V, E, {x_n}, {x_e})"] --> S1["Step 1: Indexing<br/>SentenceBert 编码节点 z_n 与边 z_e"]
    Q["自然语言查询 x_q"] --> S2["Step 2: Retrieval<br/>SentenceBert 编码 z_q<br/>余弦相似度召回 Top-k 节点 V_k 与边 E_k"]
    S1 --> S2
    S2 --> S3["Step 3: PCST 子图构建<br/>赋予降序节点/边奖金 (虚拟节点处理边奖金)<br/>近线性时间求最优连通子图 S*=(V*, E*)"]
    S3 --> B1["图编码支路:<br/>Graph Transformer (4层) + Mean Pool -> h_g<br/>MLP 投影对齐 -> 图软提示 h_hat_g"]
    S3 --> B2["文本支路:<br/>textualize(S*) 拼接 x_q<br/>冻结 LLM TextEmbedder -> h_t"]
    Q --> B2
    B1 --> CAT["拼接 [h_hat_g ; h_t]"]
    B2 --> CAT
    CAT --> LLM["LLM (Llama2-7b)<br/>冻结 (Prompt Tuning) 或 LoRA 微调"]
    LLM --> OUT["自然语言答案 Y + 检索子图 S* (可解释依据)"]
```

1. **阶段一：索引与 k-NN 检索（Indexing & Retrieval）**
   - 节点、边与查询共用同一预训练 `SentenceBert` 编码器，计算余弦相似度召回最相关的 Top-$k$ 节点集 $V_k$ 与边集 $E_k$：
     $$V_k = \text{argtopk}_{n \in V} \cos(z_q, z_n), \quad E_k = \text{argtopk}_{e \in E} \cos(z_q, z_e)$$
2. **阶段二：基于 PCST 的连通子图构建（Subgraph Construction）**
   - **奖金分配**：为 $V_k$ 中排位第 $i$ 的节点赋予降序奖金 $\text{prize}(n) = k - i$（其余节点为 0），边奖金同理。
   - **PCST 目标函数**：寻找**连通**子图 $S^*=(V^*, E^*)$，最大化选中节点与边的总奖金并惩罚子图边数（$C_e$ 为预设单边代价，用于控制子图规模）：
     $$S^* = \arg\max_{S \subseteq G,\; S\text{ is connected}} \sum_{n \in V_S} \text{prize}(n) + \sum_{e \in E_S} \text{prize}(e) - |E_S| \times C_e$$
   - **边奖金的虚拟节点转换**：经典 PCST 仅支持节点奖金且不允许负边权。当 $C_e > P_e$ 时直接将边代价降为 $C_e - P_e$；当 $P_e > C_e$ 时，将边 $e$ 替换为连接其两端点的**虚拟节点 $v_e$**，赋予 $v_e$ 奖金 $P_e - C_e$，两条新连边代价设为 0。随后调用近线性时间近似算法 [9] 高效求解（不仅保留高相关元素，还自动拉入起连通作用的“桥接节点”）。
3. **阶段三：图软提示与文本化双路生成（Answer Generation）**
   - **图编码器与投影层**：使用 GNN（方法节以 GAT 为例，实验默认采用 4 层 4 头、隐藏维 1024 的 **Graph Transformer**）对 $S^*$ 编码并均值池化得 $h_g = \text{POOL}(\text{GNN}_{\phi_1}(S^*)) \in \mathbb{R}^{d_g}$，再经 MLP 投影对齐到 LLM 隐藏空间得图软提示 Token $\hat{h}_g = \text{MLP}_{\phi_2}(h_g) \in \mathbb{R}^{d_l}$。
   - **文本嵌入与自回归生成**：将 `textualize(S*)` 与查询 $x_q$ 拼接，经冻结 LLM 的第一层词嵌入映射为 $h_t \in \mathbb{R}^{L \times d_l}$，最后将 $[\hat{h}_g; h_t]$ 送入 LLM 自注意力层自回归生成答案：
     $$p_{\theta, \phi_1, \phi_2}(Y \mid S^*, x_q) = \prod_{i=1}^r p_{\theta, \phi_1, \phi_2}(y_i \mid y_{<i}, [\hat{h}_g; h_t])$$

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - 自回归生成目标自然语言答案序列 $Y = \{y_1, \dots, y_r\}$（基准评测最大生成 32 tokens：ExplaGraphs 为单词 `'support'`/`'counter'`，SceneGraphs 为开放短答案，WebQSP 为实体名；对话演示支持长文本生成），同时直接返回检索子图 $S^*$ 作为可追溯的结构化证据。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 最大化目标序列 $Y$ 的自回归条件对数似然（标准交叉熵语言建模损失），包含两种训练配置：
    1. **冻结 LLM + 图软提示微调（`G-Retriever`）**：LLM 参数 $\theta$ 完全冻结，梯度经图 Token $\hat{h}_g$ 反向传播，**仅更新 GNN 编码器 $\phi_1$ 与投影层 $\phi_2$**。
    2. **联合 LoRA 微调（`G-Retriever w/ LoRA`）**：同步训练 $\phi_1, \phi_2$ 及 LLM 的 LoRA 适配器（$r=8, \alpha=16, \text{dropout}=0.05$）。
  - 注：前端检索模块（SentenceBert + PCST）为**静态免训练**组件。
- **推理阶段输出方式（Inference）**：
  - 在线/预处理阶段通过 SentenceBert + PCST 提取子图 $S^*$，并行计算图软提示 $\hat{h}_g$ 与文本嵌入 $h_t$，由 `Llama2-7b`（或 `Llama2-13b`）自回归解码输出答案文本。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（图数 / 平均节点数 / 平均边数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `ExplaGraphs` | 常识推理与辩论立场预测（由 Saha et al. 三元组转换） | 2,766 图 / 5.17 节点 / 4.25 边 | 节点：常识概念；边：常识关系；输入：两个论点 + 文本化解释图；标注：`'support'` 或 `'counter'` | 取原集 Train+Val 按 **6:2:2** 划分 |
| `SceneGraphs` | 场景图问答（采自 GQA JSON，不含原始图像） | 100,000 图 / 19.13 节点 / 68.44 边 | 节点：物体名、颜色/形状属性及边界框 `(x,y,w,h)`；边：动作与空间方位关系；标注：开放式问题答案 | 随机采样 100K 按 **6:2:2** 划分 |
| `WebQSP` | 多跳知识图谱问答（Freebase 2-hop 子图，沿用 RoG 预处理并转小写） | 4,737 图 / 1,370.89 节点 / 4,252.37 边 | 节点：Freebase 实体；边：Freebase 关系；单图检索前平均 **100,627 tokens**；标注：实体答案（可能多答案） | 沿用原数据集标准划分 |

> 补充说明：PCST 检索超参按图规模配置——ExplaGraphs 图极小（均 5.17 节点）设 $k=0$ 保留全图；SceneGraphs 设节点/边 $k=3, C_e=1$；WebQSP 设节点 $k=3$、边 $k=5, C_e=0.5$。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Accuracy` | ↑ | ExplaGraphs（立场二分类）与 SceneGraphs（开放式场景问答）的预测准确率 | 常识与场景图 QA 准确性 |
| `Hit@1` | ↑ | WebQSP 多答案知识图谱问答中，模型返回首条答案命中任一真值答案的比例 | 多跳 KGQA 准确性 |
| `Valid Nodes / Valid Edges / Fully Valid Graphs` | ↑ | 人工审查 100 条 SceneGraphs 回答（要求列举支撑节点与边）：引用节点合法比例、引用边合法比例、整组引用节点与边全部真实存在于原图的比例 | 图忠实度 / 抗幻觉能力 |
| `# Tokens / # Nodes / Min per Epoch` | ↓ | 检索前后图文本化 Token 数、子图节点数与每轮训练耗时 | 可扩展性与训练效率 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **仅推理（Inference-only）**：`Zero-shot`、`Zero-CoT`、`CoT-BAG`（Build-a-Graph Prompting）、`KAPING`（零样本知识图谱三元组检索增强）。
  - **冻结 LLM + Prompt Tuning**：传统 `Prompt tuning`（10 个可学习软 Token）、`GraphToken`（GNN 编码全图作为软提示）。
  - **微调 LLM**：标准 `LoRA` 微调。
  - **图检索方法对照（Appendix D, Table 10）**：`top-k triples (KAPING)`、`top-k nodes + 1-hop neighbors`、`shortest path retrieval`。
- **关键实验设置**：
  - 文本编码器 `SentenceBert`，图编码器 4 层 4 头 `Graph Transformer`（隐藏维 1024），LLM 底座 `Llama2-7b`（最大输入 512 tokens，最大生成 32 tokens；另测 `Llama2-13b`）；AdamW，初始 lr $10^{-5}$，权重衰减 0.05，余弦退火，BS=4，10 epochs（早停耐心 2），2 张 NVIDIA A100-80G，4 组随机种子取均值与标准差。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 3，Llama2-7b）**：
  - **冻结 LLM + Prompt Tuning**：`G-Retriever` 在 ExplaGraphs（**0.8516**）、SceneGraphs（**0.8131**）与 WebQSP（**70.49**）上全面领先，相对传统 Prompt Tuning 分别提升 **+47.77% / +28.23% / +45.81%**（平均 +40.6%），相对 `GraphToken` 平均提升 **+30.8%**（SceneGraphs 上 0.8131 vs. 0.4903，WebQSP 上 70.49 vs. 57.05）。
  - **结合 LoRA 微调**：`G-Retriever w/ LoRA` 达到全场最佳——ExplaGraphs **0.8705**（+1.95%）、SceneGraphs **0.8683**（+11.74%）、WebQSP **73.79**（+10.44%）。
- **效率与可扩展性（Table 4 & Table 12）**：
  - **SceneGraphs**：Token 从 1,396 降至 **235（↓83%）**，节点从 19 降至 **5（↓74%）**，训练耗时从 123.1 降至 **86.8 min/epoch（↓29%）**。
  - **WebQSP**：Token 从 100,627 骤降至 **610（↓99%）**，节点从 1,371 骤降至 **18（↓99%）**，训练耗时从 18.7 降至 **6.2 min/epoch（↓67%）**。
- **抗幻觉评测（Table 5，SceneGraphs 100 条人工核验）**：
  - 相比纯图软提示基线（Valid Nodes 31%、Valid Edges 12%、Fully Valid Graphs **8%**），`G-Retriever` 将三项指标分别跃升至 **77%、76% 与 62%**（完全合法图绝对提升 **+54%**）。
- **消融实验（Tables 6, 7, 8, 10, 11）**：
  - **组件消融（Table 6，WebQSP）**：完整版 **70.49** $\rightarrow$ 去掉图编码器骤降至 **54.62（↓22.51%）**、去掉文本化子图骤降至 **56.96（↓19.19%）**、去掉图检索降至 **63.84（↓9.43%）**、去掉投影层微降至 **69.70（↓1.11%）**——说明**GNN 结构软提示与文本化子图高度互补**，缺一不可。
  - **图检索算法对比（Table 10，WebQSP, $k=5$）**：**PCST 检索 66.17** 大幅优于最短路径检索（55.20）、Top-$k$ 三元组 KAPING（52.64）与 Top-$k$ 节点+一跳邻居（49.82），验证了连通性 + 规模可控的价值。
  - **参数与底座敏感性**：$k$ 呈现先升后降趋势（Table 11，WebQSP 在 $k=10$ 达峰值 **72.48**）；对 GNN 底座鲁棒（Table 7，GCN/GAT/Graph Transformer 均在 70.27–70.70）；升级底座至 `Llama2-13b` 进一步升至 **75.58**（Table 8）。
- **作者承认的局限（Section 7）**：当前检索模块（SentenceBert + PCST）是**静态不可训练**的，未来可探索可微/可训练的端到端图检索器。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - **第二章（相关工作）**：“图检索增强生成（GraphRAG）与图大模型”小节的**必引标志性文献（NeurIPS 2024）**，用于阐明“为什么不能直接把整张图丢给 LLM 或只做一跳/三元组检索，而需要专门的连通子图检索机制”。
  - **第四章（《意图感知图检索增强的学术文献推荐模型》）**：作为 GraphRAG 路线的核心方法论对照——同样围绕“从大规模文本属性图中检索紧凑、高相关、结构连通的子图再交由 LLM 推理”这一核心范式，但针对学术引文网络推荐场景做了针对性演进。
- **可借鉴之处**：
  1. **图检索方法对比消融（Table 10）与效率对比表（Table 4）**：G-Retriever 在 WebQSP 上把 PCST 与“Top-$k$ 三元组”、“Top-$k$ 节点 + 一跳邻居”、“最短路径”做控制变量对比，同时汇报检索前后的节点数/Token 数/训练耗时缩减比例——这套实验结构非常适合直接迁移到你第四章中，对比“纯向量 Top-20”、“普通 1-hop 引文扩展”与你提出的“意图感知引文图搜索扩展（剪枝至 Top-20）”。
  2. **“结构表征 + 文本化上下文”互补性的论证（Table 6）**：Table 6 证明纯文本化和纯图嵌入各自拿掉都会掉 ~20%，这可以很好地呼应你第三章（文本 + 时序动态图门控融合得 $\mathbf{z}_n(t)$）与第四章（图结构检索扩展 + 文本/引用句证据送入 `Qwen2.5-7B-Instruct`）的双路协同设计。
  3. **虚拟节点处理边权/边语义的建模灵感**：G-Retriever 强调边语义（Edge Attributes）不可忽视；在你的引文网络中，边属性正是“引用意图分布 + 引用上下文句”，同样是驱动图检索扩展的核心信号。
- **批判性思考与可改进点**：
  1. **静态检索与纯文本余弦相似度局限**：正如作者在 Section 7 承认的，G-Retriever 仅用冻结的 SentenceBert 做静态余弦检索，没有利用图本身的时序演化特征与端到端领域适配；而你第三章先通过 HAtten + TGN 学出融合时序拓扑的文献表示 $\mathbf{z}_n(t)$，第四章再用 InfoNCE + 伪查询损失对齐检索空间，正好克服了静态文本检索的不足。
  2. **PCST 面向通用连通子图，缺乏面向学术推荐的“引用意图引导”**：PCST 追求无差别的最小边代价连通树，但在学术文献推荐中，不同边的引用意图（背景、方法、对比）权重截然不同，且需要区分局部单意图与全局多意图模式——这正是你第四章**意图感知图检索扩展**相对通用 G-Retriever 的关键领域创新。
