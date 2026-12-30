# Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings

> **中文译名**：基于引文嵌入邻域对比学习的科学文档表征
> **作者与机构**：Malte Ostendorff (DFKI GmbH; University of Göttingen), Nils Rethmeier (DFKI GmbH; University of Copenhagen), Isabelle Augenstein (University of Copenhagen), Bela Gipp (University of Göttingen), Georg Rehm (DFKI GmbH)
> **发表会议 / 年份**：EMNLP 2022 (Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pp. 11670–11688)
> **研究标签**：`Scientific Document Representation` `Contrastive Learning` `Citation Graph Embeddings` `Hard Sample Mining` `SCIDOCS`
> **代码 / 项目主页**：[https://github.com/malteos/scincl](https://github.com/malteos/scincl)
> **一句话总结（TL;DR）**：本文指出 SPECTER 依赖离散单向引用构造对比三元组会造成语义硬截断与正负样本冲突，提出先在引文图上学习连续节点嵌入、再通过受控 kNN 邻域与采样诱导间隔挖掘难正/难负样本的对比学习框架 **SciNCL**，在 SCIDOCS 上达到 81.8 平均分（较 SPECTER 提升 1.8 分，逼近 83.0 的 Oracle 上界），且仅用 1% 训练三元组、通用 BERT 底座或 BitFit（0.1% 参数）即可超越 SPECTER。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 预训练大语言模型（如 BERT、SciBERT）直接提取的文档向量存在严重的**各向异性（anisotropy）**问题，在文档相似度与检索任务上甚至不如静态词向量基线。
- 结合对比学习微调（如 SPECTER）能显著改善科学文档表征（Scientific Document Representations, SDRs），其核心瓶颈在于如何构造能准确编码语义相似性的正负对比样本。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：离散引用关系强加“硬截断”且含噪声**：SPECTER 与 Citeomatic 将“查询论文是否引用候选论文”作为二值离散相似度信号，但高度相关的论文常常没有直接互引（如同期工作或漏引），而直接引用也可能出于礼节或背景铺垫而非高度相似。
- **痛点 2：单向引用采样引发正负样本冲突（Collisions）**：SPECTER 仅将“查询论文引用的论文”视为正样本，忽略反向引用（引用查询论文的文献），导致被采作负样本的论文实际上可能引用了查询论文，造成同一对论文在训练集中同时作为正例与负例出现（Appendix F.10 证实仅将 SPECTER 改为双向引用即可提分 +0.4）。
- **痛点 3：缺乏对正负样本难度与间隔的精细控制**：对比学习理论（Tian et al., 2020b; Saunshi et al., 2019; Wang & Isola, 2020）指出，正样本过易会导致梯度坍缩，难负样本若与正样本重叠则会引入标签噪声；离散引用无法在连续相似度尺度上精细调节样本难度。
- **额外发现（SPECTER 评测数据泄露）**：作者复现 SPECTER 时发现其训练集中有 **40.5%**（126,176 / 311,860 篇）的论文与 SCIDOCS 验证/测试集重叠（仅泄露无监督论文元数据，未泄露金标准标签），需要同时在“含泄露复现集”和“无泄露随机 S2ORC 子集”上公平评测。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：在不改动 SciBERT 编码器与三元组间隔损失的前提下，如何基于引文图的连续嵌入空间，设计受控邻域采样策略，构造**难度可调且无正负冲突**的三元组，从而高效训练科学文档表征模型？
- **主要贡献**：
  1. 提出基于对比学习理论的 **SciNCL** 框架：用引文图嵌入提供跨模态连续相似度视角，通过受控 kNN 邻域采样同时挖掘难正样本与难负样本，并用**采样诱导间隔（sample-induced margin）**避免正负样本冲突。
  2. 在 SCIDOCS 上刷新 SOTA：在复现 SPECTER 数据（w/ leakage）上平均分达 **81.8**（较 SPECTER 提升 +1.8，12 项指标中 9 项最优）；在无泄露 S2ORC 子集（w/o leakage）上达 **81.1**（较无泄露 SPECTER 提升 +1.7，11/12 项最优）。
  3. 揭示极高的样本与计算效率：仅使用 **1% 训练三元组（6,840 条）**、改用通用领域 **BERT-Base/Large** 初始化，或使用仅更新 0.1% 参数的 **BitFit** 微调，均能全面超越全量训练的 SPECTER。
  4. 开源全部代码、模型与无泄露实验数据构造流程。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **语言模型编码器输入（训练与推理）**：与 SPECTER 完全相同——单篇论文 $d$ 的**标题与摘要**经 `[SEP]` 拼接（`[CLS] + title + [SEP] + abstract`），输入 Transformer（默认 SciBERT）。
- **引文图嵌入模型输入（仅离线样本挖掘阶段）**：来自 **S2ORC**（`20200705v1`）的大规模引文有向图（全图 52.6M 节点、467M 边；含泄露过滤图 52.5M 节点 / 463.7M 边；无泄露过滤图 52.4M 节点 / 447.7M 边），用于离线训练 768 维节点引文嵌入矩阵 $\mathcal{C}$。
- **训练三元组构造与采样策略（§3.3 & §3.4）**：
  - 沿用 SPECTER 的训练规模：每篇查询论文 $d^Q$ 构造 **5 个三元组**（共 **684,100** 条训练三元组，136,820 篇查询论文），包含 $c^+=5$ 个正样本、$c^-_{\text{hard}}=2$ 个难负样本、$c^-_{\text{easy}}=3$ 个简单负样本。
  - 在引文图嵌入空间 $\mathcal{C}$ 中对 $f_c(d^Q)$ 执行一次 kNN 检索得到近邻排序列表 $N = \{n_1, n_2, \dots\}$：
    1. **难正样本（Hard Positives，图 1 绿带）**：选取排名区间 $(k^+ - c^+,\, k^+]$ 的近邻（最优 $k^+=25$，即第 21–25 名近邻），既保持语义相近，又避免与查询过近导致梯度坍缩。
    2. **难负样本（Hard Negatives，图 1 红带）**：选取排名区间 $(k^-_{\text{hard}} - c^-_{\text{hard}},\, k^-_{\text{hard}}]$ 的近邻（最优 $k^-_{\text{hard}}=4000$，即第 3999–4000 名近邻）。
    3. **采样诱导间隔（Sample-induced Margin）**：刻意留空绿带与红带之间的区间（$k^+$ 到 $k^-_{\text{hard}}-c^-_{\text{hard}}$），当 $k^-_{\text{hard}} > 1000$ 时可将训练集中正负样本冲突数压降至 0。
    4. **简单负样本（Easy Negatives）**：采用**过滤随机采样（Filtered Random）**——从语料库随机无放回抽取 $c^-_{\text{easy}}=3$ 篇论文，同时排除所有落在最大 $k$ 近邻内的论文。

### 2.2 整体处理流程（Overall Pipeline）
SciNCL 将跨模态知识迁移解耦为**“离线引文图嵌入与受控邻域采样 + 在线纯文本对比微调”**三个阶段：先用 PyTorch-BigGraph 在 S2ORC 引文图上离线学习连续节点嵌入，再用 FAISS 一次性检索近邻并按环形区间切分出无冲突三元组，最后用这些三元组微调 SciBERT；推理阶段完全脱离引文图，仅靠论文标题与摘要生成文档嵌入。

```mermaid
flowchart LR
    A["S2ORC 大规模引文图 (52M+ 节点 / 447M+ 边)"] --> B["阶段一: PyTorch-BigGraph 离线训练 768维引文图嵌入 C"]
    B --> C["阶段二: FAISS 精确 kNN 检索查询论文近邻 N"]
    C --> D["受控区间采样: 难正 (k+-5, k+] + 留空诱导间隔 + 难负 (k-_hard-2, k-_hard] + 过滤随机易负"]
    D --> E["阶段三: 684K 三元组微调 SciBERT (L2 Triplet Margin Loss)"]
    F["推理输入: 新论文标题 + [SEP] + 摘要 (无需引文)"] --> G["SciNCL 编码器输出末层 [CLS] 向量 (768维)"]
    G --> H["SCIDOCS 下游免微调评测 (分类/用户行为/引文/推荐)"]
```

1. **阶段一：引文图嵌入学习（PyTorch-BigGraph）**
   - 在 S2ORC 引文图上以默认有向边、点积相似度、维度 $d=768$、20 epochs、margin=0.15、lr=0.1 训练节点嵌入（Appendix D 证实点积远优于余弦相似度，且 768 维链路预测 MRR 达 95.12、AUC 达 98.74）。
2. **阶段二：FAISS 受控邻域三元组挖掘**
   - 对每篇查询论文 $d^Q$ 仅执行一次区间 $[0, \max(k^+, k^-_{\text{hard}})]$ 的 FAISS Flat Index 精确检索，直接按预设排名区间切片生成难正样本与难负样本，并配合过滤随机采样补足简单负样本（整个建索引与检索过程耗时 <30 分钟）。
3. **阶段三：语言模型对比微调与免引文推理**
   - 使用 SciBERT 初始化编码器 $f(\cdot)$，取末层 `[CLS]` 隐藏状态作为文档表示 $\mathbf{d} = f(d)$，用上述三元组执行 2 epochs 三元组对比微调（亦支持仅微调 0.1% 偏置参数的 BitFit）。
   - 推理时仅需将单篇论文的标题与摘要送入微调后的 Transformer 即可输出冻结的 768 维文档嵌入，无需引文信息也无需针对下游任务微调。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：输出单篇科学论文的 768 维稠密文档向量 $\mathbf{d} = f(d) = \text{Transformer}(\text{title}\texttt{[SEP]}\text{abstract})_{\texttt{[CLS]}}$，使在引文嵌入空间中邻近的论文在文本表征空间中距离更近，远离的论文保持间隔。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 复用 SPECTER 的**自监督三元组间隔损失（Triplet Margin Loss，§3.1）**：
    $$\mathcal{L} = \max\Big\{\|\mathbf{d}^Q - \mathbf{d}^+\|_2 - \|\mathbf{d}^Q - \mathbf{d}^-\|_2 + \xi,\ 0\Big\}$$
    其中 $\|\cdot\|_2$ 为 L2 欧氏距离，松弛项 $\xi = 1$。
  - 注：作者在 Appendix F.8/F.9 中对比了联合 MLM 损失及以引文图嵌入为 Teacher 的 MSE 蒸馏损失 $\mathcal{L}_{ST}$，发现后者严重过拟合（仅 64.7 分），联合损失（80.5 分）也弱于纯三元组采样迁移（81.8 分）。
- **推理阶段输出方式（Inference）**：
  - 推理时输入单篇新论文的标题与摘要，前向输出冻结的 `[CLS]` 向量，直接送入 SCIDOCS 各任务评测器（线性 SVM 分类、零参数 L2 距离排序、推荐排序特征）。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `Replicated SPECTER (w/ leakage)` | 多学科（SPECTER 映射至 S2ORC `20200705v1`） | 684,100 训练三元组、136,820 查询论文、248,007 唯一论文；引文图 52,526,134 节点 / 463,697,639 边 | 论文标题、摘要及 S2ORC 有向引用图；保留 SPECTER 原有 110,538 篇 SCIDOCS 重叠论文并剔除其余 SCIDOCS 论文 | 用于训练与验证（与 SPECTER 同等三元组数；§6 抽 10% 查询子集做网格调参） |
| `Random S2ORC subset (w/o leakage)` | 多学科（S2ORC `20200705v1` 去泄露子集） | 684,100 训练三元组、136,820 查询论文、680,967 唯一论文；引文图 52,373,977 节点 / 447,697,727 边 | 同上，但从引文图与训练语料中彻底剔除全部成功映射的 98.6% SCIDOCS 论文（潜在不可映射泄露 ≤1.4%） | 严格无泄露训练语料，同设 684,100 三元组以公平对比无泄露 SPECTER |
| `SCIDOCS Benchmark` | 多学科与医学（Cohan et al., 2020） | 4 大类共 7 项任务（共 223,932 篇论文）：MeSH（23K）、MAG（25K）、Co-View/Co-Read/Cite/Co-Cite（各约 30K）、Recomm.（22K 点击） | 冻结文档嵌入作为特征，分别评估分类（11/19 类）、L2 距离排序（每查询 ≤5 正 + 25 负）及点击推荐重排 | 沿用 SCIDOCS 官方验证集（调参）与测试集（报告最终指标） |
| `Oracle SciDocs` | SCIDOCS 金标准构造（上界对照） | 106K 训练三元组 | 直接使用 SCIDOCS 验证集与测试集的金标准标签（同类为正、异类为负、点击为正等）构造三元组，并对分类任务欠采样均衡 | 仅作性能上界参考（使用评估集金标准） |

> 补充说明：在 Appendix D 中，PyTorch-BigGraph 节点嵌入在 S2ORC 引文图上按 **99% 训练 / 1% 测试** 划分以评估链路预测质量；因 SCIDOCS 部分论文无法全部映射至 S2ORC，无法直接用图嵌入评估 SCIDOCS。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `F1` (Macro F1) | ↑ | SCIDOCS 文档分类（MAG、MeSH）的宏平均 F1 分数 | 主题/疾病分类准确性 |
| `MAP` / `nDCG` | ↑ | SCIDOCS 用户行为（Co-View、Co-Read）与引文预测（Cite、Co-Cite）的标准排序指标 | 零参数嵌入检索与排序质量 |
| `nDCG` / `P@1` (Recomm.) | ↑ | SCIDOCS 论文推荐任务的去偏（propensity-adjusted）排序指标 | 下游推荐系统增益 |
| `Avg.` | ↑ | SCIDOCS 全部 7 项任务共 12 项指标的算术平均（SciNCL 报告 10 个随机种子均值 ± $\sigma$） | 科学文档表征综合性能 |
| `Number of Collisions` | ↓ | Figure 4 指标：训练三元组中同一论文对 $(d_q, d_s)$ 同时作为正例与负例出现的次数 | 采样质量与对比标签纯净度 |
| `MRR / Hits@k / AUC` | ↑ | Appendix D Table 5：PyTorch-BigGraph 在 1% S2ORC 留出边上的链路预测指标 | 离线引文图嵌入质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - 通用/领域预训练语言模型：`USE`、`BERT`（bert-base-uncased）、`BioBERT`、`SciBERT`、`CiteBERT`、`DeCLUTR`（无监督对比文本模型）。
  - 引文与图方法：`Citeomatic`（词袋引文三元组）、`SGC`（推理期访问引文图的简化图卷积）、`SPECTER`（最强先前 SOTA，并在无泄露 S2ORC 子集上用相同框架复训对照）。
  - 理论上界：`Oracle SciDocs`。
- **关键实验设置**：
  - 编码器训练：HuggingFace Transformers + SciBERT 初始化，AdamW 优化器，学习率 `2e-5`（BitFit 时 `1e-4`），2 epochs，2×NVIDIA GeForce RTX 6000（24GB）耗时约 24 小时，物理 batch size=8、梯度累积至有效 batch size=32。
  - 图嵌入与检索：PyTorch-BigGraph 在 60 核 Intel Xeon Gold 6230 CPU 上训练约 6 小时；FAISS Flat Index 建索引与三元组检索耗时 <30 分钟。
  - 最优采样超参：$k^+=25$（难正样本取第 21–25 近邻），$k^-_{\text{hard}}=4000$（难负样本取第 3999–4000 近邻），简单负样本用过滤随机采样；结果取 10 个随机种子（`seed ∈ [0, 9]`）均值与标准差。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 1）**：
  - **复现 SPECTER 语料（w/ leakage）**：SciNCL 综合均分达 **81.8**（$\sigma=0.064$），超越 SPECTER（80.0）**+1.8 分**，在 12 项指标中 **9 项领先**，距使用测试集金标准训练的 `Oracle SciDocs` 上界（83.0）仅差 1.2 分。其中用户行为与引文预测提升最为突出：Co-View MAP 85.3（+1.7）、Co-Read MAP 87.5（+3.0）、Direct Cite MAP **93.6** / nDCG **97.3**（不仅超越 SPECTER 的 88.3 / 94.9，更首次全面超越推理期直接读取引文图的 SGC 91.6 / 96.2）、Co-Cite MAP 91.6 / nDCG **96.4**（追平 Oracle SciDocs）。仅 MAG（81.4 vs 82.0）与 Recomm. P@1（19.3 vs 20.0）略低于 SPECTER（注：仅用 1% 数据训练时 SciNCL 的 MAG F1 反而升至 82.2，说明全量训练在分类任务上存在轻微过拟合）。
  - **无泄露 S2ORC 语料（w/o leakage）**：无泄露条件下 SciNCL 综合均分达 **81.1**，稳定领先无泄露 SPECTER（79.4）**+1.7 分**，且在 **11/12 项指标胜出**（另 1 项 MAG 81.3 持平），证明超参与方法对语料依赖度低。
- **样本难度与冲突机制分析（§6, Fig. 2–4）**：
  - **正样本难度 $k^+$（Fig. 2）**：$k^+=5$ 时样本过简单、梯度信息弱；$k^+=25$ 达到最优；$k^+ > 100$ 后因接近负样本区域、诱导间隔缩小而性能持续下降。
  - **难负样本难度 $k^-_{\text{hard}}$（Fig. 3）**：在 $2000 < k^-_{\text{hard}} < 4000$ 形成高性能平台并在 $k^-_{\text{hard}}=4000$ 达峰；大于 4000 后样本不再“足够难”，性能回落。
  - **正负冲突验证（Fig. 4）**：采样诱导间隔越窄冲突越多；当 $k^-_{\text{hard}} > 1000$ 时，训练集中正负样本冲突数降至 **0**。
- **底座替换、样本效率与参数效率消融（Table 2）**：
  - **通用语言模型底座（§7.1）**：将 SciBERT 替换为 `BERT-Base`（81.2, -0.6）、`BERT-Large`（81.4, -0.4）或 `BioBERT`（81.4, -0.4），均仅轻微下降且**全部超越基于 SciBERT 的 SPECTER（80.0）**（BioBERT 在推荐任务上达 37.7 甚至反超 SPECTER 的 36.9），表明优质对比样本挖掘的领域适配效果强于昂贵的领域内 MLM 预训练。
  - **样本效率（§7.2）**：仅用 **1% 训练三元组（6,840 条）** 即获 **80.8**（已超越 100% 数据的 SPECTER 80.0）；10% 数据获 **81.1**；余下 99% 三元组仅额外贡献 +1.0 分。
  - **参数效率（BitFit）**：冻结 99.9% 参数、仅微调 0.1% 偏置项即获 **81.2**（仅降 0.5 分，且 CLS 分类均分 85.8 反超全量微调的 85.0）。
  - **负结果总结（Appendix F）**：引文转无向边（81.7）、相似度阈值采样（81.7）、k-means 易负采样、联合 MLM 损失及 Student-Teacher MSE 蒸馏（64.7，严重过拟合）均不如默认 SciNCL 策略。
- **作者承认的局限性（§9）**：额外计算开销集中在离线训练 S2ORC 引文图嵌入（BigGraph）、FAISS kNN 检索及调优 $k^+, k^-_{\text{hard}}$；未在更小规模引文子图或其他图嵌入模型上测试其对最终 SCIDOCS 性能的敏感度。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：紧承 **Citeomatic（NAACL 2018）** 与 **SPECTER（ACL 2020）**，构成“引文感知科学文档表征演进脉络”的第三篇关键文献——三者共同特点是“推理期仅用标题+摘要”，但监督信号的利用方式从“词袋+动态近邻重排” $\rightarrow$ “SciBERT+离散单向引用三元组” $\rightarrow$ “SciBERT+连续引文图嵌入受控邻域采样”层层递进。
- **可借鉴之处**：
  1. **跨模态知识迁移的“采样即迁移”思想**：相比直接用 MSE 蒸馏对齐文本与图嵌入空间（容易过拟合，仅 64.7 分），先在图空间学出全局连续几何结构、再通过受控邻域采样把结构知识转化为对比三元组喂给语言模型，既避免了模态空间强行对齐的过拟合，又大幅提升了文本侧样本效率（1% 数据即超前作）。
  2. **“难正样本 + 采样诱导间隔 + 难负样本”三要素**：打破了“正样本越近越好、负样本越近越好”的朴素直觉，定量证明在连续空间里留出空白缓冲带消除正负冲突（collisions）是对比学习提分的关键。
  3. **严谨的防泄露审计意识**：主动排查并公开前作（SPECTER）与基准（SCIDOCS）间 40.5% 的数据重叠，建立“含泄露复现 + 无泄露洁净集”双轨评测，非常值得在毕业论文实验设计中效仿。
- **批判性思考与可改进点**：
  1. **固定排名区间 $k^+, k^-_{\text{hard}}$ 的自适应不足**：不同学科子领域和不同被引频次的论文在引文图嵌入空间中的局部密度差异巨大，统一固定取第 21–25 和 3999–4000 近邻（且 Appendix G 显示最优 $k^+, k^-_{\text{hard}}$ 随下游任务不同而变化），难以适配长尾/冷门主题，未来可探索密度自适应的邻域采样。
  2. **离线大引文图依赖与单向量瓶颈**：虽然语言模型微调仅需 1% 文本三元组，但前置的 PyTorch-BigGraph 仍依赖 5,200 万节点全量 S2ORC 引文图；同时仍沿用单一 768 维 `[CLS]` 向量与静态 L2 Triplet Loss，若升级为多任务适配（如 SPECTER2）或 InfoNCE 对比目标仍有进一步提升空间。
