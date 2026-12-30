# Multi-Vector Models with Textual Guidance for Fine-Grained Scientific Document Similarity

> **中文译名**：基于文本引导的多向量细粒度科学文档相似度模型（ASPIRE）
> **作者与机构**：Sheshera Mysore* (University of Massachusetts Amherst; internship at AI2), Arman Cohan (University of Washington; Allen Institute for AI), Tom Hope (University of Washington; Allen Institute for AI)
> **发表会议 / 年份**：NAACL-HLT 2022 (Proceedings of NAACL-HLT 2022, pp. 4453–4470)
> **研究标签**：`Multi-Vector Retrieval` `Fine-Grained Document Similarity` `Optimal Transport` `Co-Citation Supervision` `Multi-Instance Learning`
> **代码 / 项目主页**：[https://github.com/allenai/aspire](https://github.com/allenai/aspire)
> **一句话总结（TL;DR）**：本文突破传统科学文档“单向量”表征的粒度瓶颈，提出多向量细粒度文档相似度模型 **ASPIRE**，将每篇论文编码为上下文感知的句子向量矩阵，利用全文共引上下文作为天然文本监督，分别通过快速单匹配（`TSASPIRE`）与基于最优传输的稀疏多匹配（`OTASPIRE`）聚合句级对齐，在 4 个科学文献数据集（CSFCUBE、TRECCOVID$_{\text{RF}}$、RELISH、SCIDOCS）的细粒度与整篇摘要检索任务上全面超越 SPECTER、SciNCL 与 OTMPNET-1B。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 科学论文包含多维度（multifaceted）的论点与结构要素（如研究背景/目标、方法、实验结果等）。在文献推荐、探索性/类比搜索、审稿人匹配等场景中，能够匹配特定细粒度方面（aspect）的模型不仅能支持按方面检索，也能更准确地刻画整篇文档的相似度。
- 主流科学文档表征模型（如 SPECTER、SciNCL）通常将整篇论文的标题与摘要压缩为**单一稠密向量**，无法显式建模细粒度的句级/方面级对齐。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：单向量摘要表征缺乏细粒度与方面可控性**：单向量模型无法区分两篇论文是在“方法”上相似还是在“背景”上相似，也无法响应“给定查询论文的某几个方法句子，检索方法相似论文”的方面条件检索需求。
- **痛点 2：缺乏无标注的细粒度监督与上下文丢失**：早期方面级模型依赖预定义标签体系（如 PICO）和人工句级标注，难以泛化到开放学科；而直接用通用句子编码器（如 Sentence-BERT、MPNet-1B）孤立地编码摘要各句，会丢失整篇摘要的全局上下文信息。
- **痛点 3：交叉注意力模型难以扩展到大规模语料库**：在查询与候选长文档对之间运行完整交叉注意力（cross-attention）计算代价高昂，无法满足百万级科学文献库的高效推理需求。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题（§2 形式化定义）**：给定查询文档 $Q$ 与候选文档集合 $\mathcal{C}$（每篇文档由 $N$ 个句子 $\langle S_1, \dots, S_N \rangle$ 组成），设计可扩展的多向量文档相似度模型，同时支持：
  - **Def 1（整篇摘要检索）**：给定 $Q$ 和 $\mathcal{C}$，输出 $\mathcal{C}$ 的相似度排序；
  - **Def 2（句级方面条件检索）**：给定 $Q$、$\mathcal{C}$ 及查询文档的句子子集 $\mathcal{S}_Q \subseteq Q$，条件于该方面子集输出 $\mathcal{C}$ 的排序。
- **主要贡献**：
  1. 提出多向量文档相似度模型 **ASPIRE**（Aspectual Scientific Paper Relations），在多示例学习（MIL）框架下将文档表征为上下文句子向量矩阵，并提出**文本引导单匹配（`TSASPIRE`）**与**最优传输稀疏多匹配（`OTASPIRE`）**及多任务变体（`TS+OTASPIRE`）。
  2. 创新性地将全文中的**共引上下文句子（co-citation contexts）**作为隐式**自然语言文本监督（textual supervision）**，无需任何人工句级对齐标注即可指导模型学习跨论文的方面匹配。
  3. 在 4 个英文科学文献数据集、7 项细粒度与整篇摘要相似度任务上取得 SOTA，且快速单匹配模型天然兼容近似最近邻（ANN）检索，适用于大规模科学语料库。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **文档编码器输入（训练与推理）**：单篇论文的标题与摘要拼接序列 `[CLS] Title [SEP] Abstract`。使用 spaCy `en_core_sci_sm` 切分摘要句子，保留 3–20 句、无超过 80 tokens 长句且非全短句（≤3 tokens）的摘要（Appendix A）。
- **共引训练数据与文本监督构造（§3.1, §3.2.2, Appendix A）**：
  - 从 S2ORC 810 万篇英文全文文章中抽取**同一句子内共引 2 或 3 篇论文**的论文集合 $\mathcal{P}$ 及对应的共引上下文句子集合 $\mathcal{E}$（约 30% 共引论文对在多篇论文中被共引，形成多条上下文 $e \in \mathcal{E}$）。
  - 构造三元组 $(p, p', n)$：集合 $\mathcal{P}$ 中所有论文两两配对作为正例 $(p, p')$，随机采样 $n \notin \mathcal{P}$ 作为负例；按目标领域分别随机采样 **1.3M** 训练三元组（生医、计算机科学、以及 60/40 生医+CS 混合）。
  - **训练期隐式文本监督**：通过冻结的辅助句子编码器 $\text{BERT}_{\mathcal{E}}$（`CoSentBert`，由 SciBERT 在共引同一组论文的共引上下文“改写集合” $\mathcal{E}$ 上通过 in-batch 对比学习预训练得到）分别编码共引上下文 $e \in \mathcal{E}$ 以及 $p, p'$ 中的独立句子，仅用于训练阶段锚定对齐句对，**推理阶段完全不需要**。

### 2.2 整体处理流程（Overall Pipeline）
ASPIRE 将文档相似度建模为句子级方面距离的加权聚合 $f(p, p') = \sum_{(i,i') \in \mathcal{A}_p \times \mathcal{A}_{p'}} w_{i,i'} \cdot d_{i,i'}$（Eq. 1），视作一种面向相似度学习的多示例学习（MIL）问题。文档编码器先将标题与摘要编码为上下文句子矩阵 $\mathbf{S} \in \mathbb{R}^{N \times d}$ 并计算成对 L2 距离矩阵 $\mathbf{D} \in \mathbb{R}^{N \times N'}$，随后分别通过单匹配或最优传输多匹配聚合得到文档距离。

```mermaid
flowchart LR
    A["输入文档 p, p': [CLS] Title [SEP] Abstract"] --> B["文档编码器 BERT_theta (SPECTER初始化) + 句内Mean-Pooling"]
    B --> C["多向量上下文句矩阵 Sp (N x d) 与 Sp' (N' x d)"]
    C --> D["成对句子 L2 距离矩阵 D (N x N')"]
    E["训练期共引上下文 E + 冻结辅助编码器 CoSentBert"] --> F["分支1 TSASPIRE: 锚定最佳单句对齐 (ip, ip') -> f_TS = D[ip, ip']"]
    D --> F
    D --> G["分支2 OTASPIRE: Sinkhorn 求解熵正则最优传输矩阵 P^ -> f_OT = <D, P^>"]
    F --> H["三元组间隔损失 L_TS / L_OT / L_TS+L_OT 更新 BERT_theta"]
    G --> H
    H --> I["推理: 整篇摘要全句匹配 或 截取查询方面子集 D[Aq, :] 条件检索"]
```

1. **阶段一：上下文多向量文档编码（§3.2.1, Eq. 2）**
   - 将整篇论文标题和摘要一次性输入预训练 BERT 编码器 $\text{BERT}_{\theta}$（默认由 SPECTER 初始化，记作下标 `Spec`）：$\mathbf{S} = \text{BERT}_{\theta}(\texttt{[CLS]}\ \text{Title}\ \texttt{[SEP]}\ \text{Abstract})$。
   - 对最后一层中每个句子包含的 WordPiece token 向量做 **Mean-Pooling**，得到上下文感知的句子表示矩阵 $\mathbf{S} \in \mathbb{R}^{N \times d}$，并计算两篇论文所有句对间的 L2 欧氏距离矩阵 $\mathbf{D} \in \mathbb{R}^{N \times N'}$。
2. **阶段二：细粒度方面匹配与距离聚合（两种机制 + 多任务）**
   - **变体 1 — 文本监督单匹配（`TSASPIRE`，§3.2.2, Eq. 3）**：假设文档相似度由单一最佳句对决定（$w=1$ 仅在最佳对齐处，其余为 0）。训练时利用冻结的 $\text{BERT}_{\mathcal{E}}$ 分别找出 $p$ 和 $p'$ 中与共引上下文 $e \in \mathcal{E}$ 内积最大的句子：
     $$\hat{i}_p, \hat{k}_p = \arg\max_{i,k} \mathbf{R}_p \mathbf{R}_{\mathcal{E}}^T, \quad \hat{i}_{p'}, \hat{k}_{p'} = \arg\max_{i,k} \mathbf{R}_{p'} \mathbf{R}_{\mathcal{E}}^T$$
     将 $(\hat{i}_p, \hat{i}_{p'})$ 作为跨论文对齐句对，定义文档距离 $f_{\text{TS}}(p, p') = \mathbf{D}[\hat{i}_p, \hat{i}_{p'}]$。
   - **变体 2 — 最优传输稀疏多匹配（`OTASPIRE`，§3.2.3, Eq. 4–6）**：为捕捉多方面对齐并忽略无关句对，求解带熵正则化（$\min_{\mathbf{P} \in \mathcal{S}} \langle \mathbf{D}, \mathbf{P} \rangle - \frac{1}{\lambda}h(\mathbf{P}),\ \lambda=20$）的**最优传输（Optimal Transport / Earth Mover's Distance）**问题：
     $$\mathcal{W} = \min_{\mathbf{P} \in \mathcal{S}} \langle \mathbf{D}, \mathbf{P} \rangle, \quad \mathcal{S} = \{\mathbf{P} \in \mathbb{R}_+^{N \times N'} \mid \mathbf{P}\mathbf{1}_{N'} = \mathbf{x}_p,\ \mathbf{P}^T\mathbf{1}_N = \mathbf{x}_{p'}\}$$
     边缘分布 $\mathbf{x} = \text{softmax}(-\mathbf{s}/\tau)$ 由最小成对距离 $\mathbf{s}_p = \min_i \mathbf{D}$、$\mathbf{s}_{p'} = \min_j \mathbf{D}$ 经温度 $\tau$ 计算；通过可微 **Sinkhorn 迭代**（$\mathcal{O}(N^2)$）求得仅有 $\mathcal{O}(N+N')$ 非零项的软稀疏传输矩阵 $\hat{\mathbf{P}}$，定义文档距离 $f_{\text{OT}}(p, p') = \langle \mathbf{D}, \hat{\mathbf{P}} \rangle$。
   - **变体 3 — 多任务联合模型（`TS+OTASPIRE`）**：以 $\mathcal{L}_{f_{\text{TS}}} + \mathcal{L}_{f_{\text{OT}}}$ 联合训练，将共引文本监督与多方面稀疏匹配结合。
3. **阶段三：双任务可扩展推理（§3.3）**
   - **整篇摘要检索**：`TSASPIRE` 直接取 $\min_{i,j} \mathbf{D}$（仅需 $|\mathcal{A}_Q|$ 次 ANN 检索，易于大规模扩展）；`OTASPIRE` / `TS+OTASPIRE` 计算 $\langle \mathbf{D}, \hat{\mathbf{P}} \rangle$。
   - **方面条件检索**：仅截取查询文档指定方面句子子集 $\mathcal{A}_q \subset \mathcal{A}_Q$ 的距离子矩阵 $\mathbf{D}^{\mathcal{A}_q} = \mathbf{D}[\mathcal{A}_q, :]$，与候选文档全部句子做单匹配或 OT 多匹配（$\mathbf{S}_Q$ 仍保留完整摘要上下文）。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：输出单篇论文的多向量上下文句子嵌入矩阵 $\mathbf{S} \in \mathbb{R}^{N \times d}$，并经单匹配或 OT 多匹配聚合为文档级距离标量 $f(p, p')$ 用于候选排序。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 采用**三元组间隔排序损失（Triplet Margin Ranking Loss）**，间隔 $m = 1$：
    $$\mathcal{L}_f(p, p', n) = \max\big[f(p, p') - f(p, n) + m,\ 0\big]$$
  - `TSASPIRE` 最小化 $\mathcal{L}_{f_{\text{TS}}}$，`OTASPIRE` 最小化 $\mathcal{L}_{f_{\text{OT}}}$，`TS+OTASPIRE` 最小化 $\mathcal{L}_{f_{\text{TS}}} + \mathcal{L}_{f_{\text{OT}}}$；训练中仅更新文档编码器 $\text{BERT}_{\theta}$，辅助编码器 $\text{BERT}_{\mathcal{E}}$ 保持冻结（Appendix C 证实微调它反而效果更差）。
- **推理阶段输出方式（Inference）**：对查询文档 $Q$（或指定方面句集 $\mathcal{A}_q$）与候选文档集 $\mathcal{C}$ 逐一计算聚合距离 $f(Q, C)$，按距离升序输出排序列表。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `S2ORC 共引训练集` | 生物医学 / 计算机科学（S2ORC 8.1M 英文全文） | 每个领域各 1.3M 训练三元组（生医、CS、生医/CS 60/40 混合） | 同一句子内共引 2–3 篇论文构成正例对 + 随机负例 + 对应共引上下文句子集合 $\mathcal{E}$ | 随机采样 1.3M 训练三元组，并留出独立共引验证集监控收敛 |
| `CSFCUBE` | 计算机科学 ML/NLP（Mysore et al., 2021） | 50 条查询，每条约 120 篇候选 | 专家标注的**细粒度方面条件检索**：对查询摘要中对应 `background/objective`、`method`、`result` 三方面的句子标注候选相关性 | 2 折交叉验证（验证集调参、测试折评测） |
| `RELISH` | 生物医学（Brown et al., 2019） | Dev 与 Test 各 1,638 条查询，每条候选池 60 篇 | 生物医学专家（多为查询论文作者）标注的**整篇摘要相似度**分级相关标签 | 官方 Dev（1,638）/ Test（1,638）划分 |
| `TRECCOVID_RF` | 生物医学 COVID-19（改编自 Voorhees et al., 2021 / CORD-19） | Dev 与 Test 各约 1,200 条查询，每条候选池约 9,000 篇 | 将同一 ad-hoc 查询下相关度为 2 的摘要互视为正例、其他查询相关文档视为负例，构造成大候选池**整篇摘要相似度**检索 | 官方改编 Dev（~1,200）/ Test（~1,200）划分 |
| `SCIDOCS (4 检索子任务)` | 多学科（Cohan et al., 2020） | 4 个排序任务（Citations、Co-Citations、Co-Reads、Co-Views），每任务 Dev/Test 各约 1,000 查询，候选池 30 篇 | 整篇摘要级相似度排序（本文排除需要额外分类/推荐组件的 3 个子任务） | 沿用 SCIDOCS 官方 Dev / Test 划分 |

> 补充说明：针对不同评测领域分别训练了对应领域模型——CS 语料用于 CSFCUBE，生医语料用于 RELISH 与 TRECCOVID$_{\text{RF}}$，60/40 生医+CS 混合语料用于 SCIDOCS。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `MAP` | ↑ | Mean Average Precision，衡量所有相关文档在排序列表中的整体靠前程度 | 整体检索排序精度 |
| `NDCG_%20` | ↑ | 用于 CSFCUBE、TRECCOVID$_{\text{RF}}$、RELISH；按 Wang et al. (2013) 设 $K = 0.2 \times |\mathcal{C}|$（取各查询候选池前 20% 截断），适配候选池大小差异 | 头部位置加权排序质量 |
| `NDCG` | ↑ | 用于 SCIDOCS 4 个排序子任务（Table 3）的标准归一化折损累计增益 | 摘要级排序质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（三类）**：
  1. 句子级模型：`MPNET-1B`（11.7 亿句对对比训练）、`SENTBERT-PP` / `SENTBERT-NLI`、`UNSIMCSE-BERT` / `SUSIMCSE-BERT`、`CoSentBert`、`ICTSENTBERT`（均按单匹配方式推理）。
  2. 摘要级单向量模型：`SPECTER`、`SCINCL`（同期 SOTA），以及用相同共引数据重训的 `SPECTER-COCITE`（分 SciBERT 与 SPECTER 初始化两版）。
  3. 句子模型 + OT 聚合：`OTMPNET-1B`。
- **关键实验设置（Appendix E & F）**：
  - 框架：PyTorch + HuggingFace + GeomLoss；Adam 优化器，2,000 步线性 warmup + 线性衰减，有效 batch size=30，margin $m=1$，学习率从 `{1e-5, 2e-5, 3e-5}` 调优；OT 熵正则 $\lambda=20$，温度 $\tau$ 在细粒度 CSFCUBE 取低温 `0.5`、在整篇摘要任务取高温 `5000`（近似均匀边缘分布）。
  - 硬件与预算：8×GTX 1080 Ti (12GB) / 4×Tesla M40 (24GB) / 2×Quadro RTX 8000 (48GB)，单次实验耗时 5–20 小时，全文累计约 4,746 GPU 小时；结果均为 3 次重训均值（附标准差）。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **细粒度方面检索 CSFCUBE（Table 1，Aggregated）**：
  - 基线中 `MPNET-1B`（MAP 34.64 / NDCG$_{\%20}$ 54.94）与 `OTMPNET-1B`（36.41 / 56.91）超越单向量 `SPECTER`（34.23 / 53.28），而同期工作 `SCINCL` 达 39.37 / 59.24。
  - 本文三个变体全面领先：`TSASPIRE` 达 **40.26 / 60.71**，`OTASPIRE` 达 **40.79 / 61.41**（超越 SPECTER 6.5–8.1 分、超越 SciNCL 1.4–2.2 分、超越同数据重训的 `SPECTER-COCITESpec` 3.0–3.4 分），`TS+OTASPIRE` 达 **40.26 / 60.86**。
  - **分方面规律**：`TSASPIRE` 在最难的 `method` 方面表现最佳（28.86 / 48.20，得益于共引文本常描述方法关联）；`OTASPIRE` 在需综合全文语境的 `result` 方面最佳（44.75 / 67.38）；`TS+OTASPIRE` 在 `background` MAP 最佳（51.79）。
- **整篇摘要相似度（Table 2，TRECCOVID$_{\text{RF}}$ & RELISH）**：
  - 孤立句模型 `MPNET-1B` 在整篇摘要检索上远弱于 `SPECTER`；上下文单匹配 `TSASPIRE` 虽大幅超越所有孤立句模型，但仍弱于单向量摘要模型。
  - 多匹配模型 **`OTASPIRE`**（TRECCOVID$_{\text{RF}}$ **30.92 / 62.23**，RELISH 62.57 / 78.95）与 **`TS+OTASPIRE`**（TRECCOVID$_{\text{RF}}$ 30.90 / 62.18，RELISH **62.71 / 79.18**）全面超越 `SPECTER`（28.24 / 59.28；60.62 / 77.20）与 `SCINCL`（28.73 / 59.16；62.09 / 78.72）。
- **SCIDOCS 4 项检索子任务（Appendix G Table 3）**：
  - ASPIRE 变体在 Co-Citations（最高 90.92 / 95.26）、Co-Reads（87.60 / 92.98）与 Co-Views（85.87 / 91.46）3 项任务上稳定超越 SPECTER 1–2.6 分；仅在 Direct Citations 略逊 SPECTER（91.13 vs 92.39，因 SPECTER 直接以直接引用训练，而 ASPIRE 以共引训练）。
- **关键消融结论（Appendix H Table 4–6）**：
  - **A1 共引文本监督的独立贡献（Table 4）**：移除共引文本、直接用 $\text{BERT}_{\mathcal{E}}$ 对齐摘要句子的 `ABSASPIRE` 在三数据集上全面低于 `TSASPIRE`（CSFCUBE MAP 37.03 vs 40.26；RELISH 58.78 vs 61.29），证明增益来自共引上下文的自然语言监督而非单纯蒸馏 `CoSentBert`。
  - **A2 最优传输 OT vs 注意力软对齐（Table 5）**：以 softmax 注意力替代 OT 的 `ATTASPIRE` 在 CSFCUBE 上方差大近 3 倍（±1.52 vs ±0.53），在整篇摘要检索 TRECCOVID$_{\text{RF}}$（29.51 vs 30.92）与 RELISH（61.92 vs 62.57）上明显弱于 `OTASPIRE`，验证了 OT 稀疏传输计划的归纳偏置优势。
  - **A3 无文本监督单匹配 `MAXASPIRE`（Table 6）**：仅靠 $\text{BERT}_{\theta}$ 自身找最近句对的 `MAXASPIRE` 极度依赖初始化（用 SciBERT 初始化时 CSFCUBE 跌至 36.66），而 `TSASPIRE` 在 SciBERT（40.10）与 SPECTER（40.26）初始化下均稳健高分。
- **效率与局限性**：`TSASPIRE` 仅需 $|\mathcal{A}_Q|$ 次 ANN 查询即可扩展至大规模语料；`OTASPIRE` 的 Sinkhorn 迭代为 $\mathcal{O}(N^2)$（类似后期交互 Late Interaction），虽远快于交叉注意力但在超大规模首轮召回中仍较耗时（需借助 Wasserstein 近似检索或用于重排阶段）。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：与 **Citeomatic（2018）**、**SPECTER（2020）**、**SciNCL（2022）** 共同构成科学文献相似度/检索演进的关键一环——前三者聚焦**单向量**文档表征的编码器与采样升级，而 **ASPIRE（2022）** 则沿着**表征粒度（单向量 $\rightarrow$ 多向量句级方面）**与**监督信号（离散引用/图拓扑 $\rightarrow$ 全文共引上下文文本监督）**开辟了正交方向。
- **可借鉴之处**：
  1. **天然的“免费文本监督”挖掘思路**：全文中共引同一组论文的句子，天然自带“这两篇论文在哪个方面相似”的自然语言解释，利用它做弱监督跨论文对齐，避免昂贵的人工句级标注，这一思路在科研综述生成、相关工作检索中极具启发。
  2. **多向量 + 最优传输（OT）的稀疏对齐设计**：单向量适合粗召回，多向量单匹配适合快速细粒度检索，而 OT 稀疏多匹配在整篇文档精细匹配上兼具可解释性（能看到哪几句对齐）与低方差优势；并且作者特意用温度 $\tau$ 统一了细粒度（低温聚焦少数句）与整篇摘要（高温均匀覆盖）两种场景。
  3. **上下文句子编码的必要性**：把整篇摘要一次性喂进 Transformer 再按句 Mean-Pooling，比孤立编码每个句子（MPNet-1B/SBERT）显著更强，因为每句向量都携带了整篇论文的上下文指代与主题语境。
- **批判性思考与可改进点**：
  1. **与 SciNCL 的互补结合空间**：ASPIRE 的训练负样本仅使用“简单随机负样本”（$n \notin \mathcal{P}$），尚未引入 SciNCL 的引文图嵌入难负样本挖掘（作者也在 §4.1 明确指出二者高度互补）。
  2. **存储与检索开销权衡**：每篇论文从存储 1 个向量变成存储 $N$ 个（3–20 个）句子向量，索引体积放大近一个数量级；在实际大规模系统中，更合理的工程架构通常是“SciNCL/SPECTER 单向量粗召回 + ASPIRE-OT 多向量精排”。
  3. **共引上下文噪音与长文本限制**：并非所有共引句子都具体说明了共享方面（例如“近期大量工作研究了该问题 [A, B, C]”这类泛化共引），若结合大语言模型过滤低信息量共引句或扩展至全文结构化段落，有望进一步提升细粒度对齐质量。
