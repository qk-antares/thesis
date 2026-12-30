# SciRepEval: A Multi-Format Benchmark for Scientific Document Representations

> **中文译名**：SciRepEval：面向科学文档表征的多任务格式综合评测基准（及 SPECTER2 模型家族）
> **作者与机构**：Amanpreet Singh (Allen Institute for AI), Mike D'Arcy (Northwestern University), Arman Cohan (Allen Institute for AI; Yale University), Doug Downey (Allen Institute for AI; Northwestern University), Sergey Feldman (Allen Institute for AI)
> **发表会议 / 年份**：EMNLP 2023 (Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 5548–5566)
> **研究标签**：`SciRepEval` `SPECTER2` `Multi-Format Embeddings` `Adapters` `Control Codes` `Multi-Task Learning`
> **代码 / 项目主页**：基准与代码 [https://github.com/allenai/scirepeval](https://github.com/allenai/scirepeval) ｜ SPECTER2 模型 [https://github.com/allenai/SPECTER2](https://github.com/allenai/SPECTER2)
> **一句话总结（TL;DR）**：本文针对既有科学文档表征基准（如 SciDocs）任务单一、缺乏训练集且高相关度等缺陷，提出覆盖 4 大任务格式共 24 项任务的综合基准 **SciRepEval**，并提出按任务格式生成多套专属文档嵌入的 **SPECTER2** 模型家族（宽学科 6.2M 引文底座 + 控制码/适配器），以超 2 个绝对点的优势超越 SPECTER 与 SciNCL，且在多学科引文推荐基准 MDCR 上全面击败 BM25。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 基于引文对比学习的科学文档表征模型（如 SPECTER、SciNCL、ASPIRE）能将论文编码为可离线索引的稠密向量，供下游轻量模型免微调使用。
- 尽管通用文本嵌入已有 MTEB 等综合基准，但实验表明 MTEB 上的强模型（如 E5-base-v2、MPNet）在科学文献任务上迁移表现不佳；而科学领域主流基准 SciDocs 在任务多样性、难度与规模上已显不足。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：既有评测基准 SciDocs 存在四大局限（§3）**：
  1. 四个近邻任务仅区分相关论文与随机负例，过于简单，脱离即席搜索、作者消歧、审稿人匹配等真实学术应用；
  2. 推荐子任务仅 1,000 条点击且经倾向性加权后被少数样本主导，噪声高、区分度差（本文将其剔除）；
  3. 仅用于评测、样本量小，无法支撑多任务训练研究；
  4. 其中 4 个任务间的模型性能相关性高达 **>0.99**（Appendix G Fig. 2），缺乏任务多样性。
- **痛点 2：单向量表征难以跨任务格式泛化，简单多任务反而负迁移**：分类（线性可分）、回归（连续保序）、邻近排序（文档间距离）与即席检索（短查询-长文档匹配）对嵌入空间的几何结构要求截然不同。将文档压缩进单一向量（即便是做多任务训练的 `MTL CLS`）会导致 Out-of-Train 泛化退化（从 73.6 降至 72.1）。
- **痛点 3：先前模型学科覆盖严重偏科**：SPECTER 与 SciNCL 约 **70%** 的训练数据集中在计算机科学与生物医学两个领域（Table 9），导致在多学科引文推荐基准 MDCR 上反而不如传统 BM25。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：（1）如何构建覆盖多任务格式、同时提供标准大规模训练集与多样化未见评测集的科学文档表征综合基准？（2）如何在控制存储与计算开销的前提下，为每篇论文按**任务格式（task format）**学习专门化嵌入（而非一刀切单向量，也非按每个具体任务单独训练），以显著提升跨任务、跨领域泛化？
- **主要贡献**：
  1. 推出 **SciRepEval**：涵盖分类（CLF）、回归（RGN）、邻近排序（PRX）与即席搜索（SRCH）4 大格式共 **24 项真实任务**（8 项全新发布；8 项大型 `In-Train` 任务用于训练，16 项 `Out-of-Train` 任务专用于评测）。
  2. 系统揭示单向量模型（SPECTER、SciNCL、MTL CLS）在跨格式泛化上的瓶颈，并验证按任务格式划分嵌入空间显著优于单向量和随机分组。
  3. 开源 **SPECTER2** 多格式模型家族（覆盖 23 学科 6.2M 引文三元组的 `SPECTER2 Base` + 格式专属 `Adapters` / `Control Codes`），在 SciRepEval 上超现有单向量 SOTA（SciNCL）超 2 个绝对点（最高 71.2 vs 68.8），并在 MDCR 19 学科引文推荐上刷新 SOTA。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **标准文档与查询输入**：除 `Search` 任务外，所有任务均输入论文标题与摘要拼接序列 `title [SEP] abstract`（最大长度 512 tokens）；`Search` 任务额外拼接发表会议/期刊（venue）与发表年份（year）。`Ad-hoc Search` 的查询侧输入短文本查询（如 TREC-COVID 将 title、question、narrative 以 `[SEP]` 拼接）。
- **控制码变体输入格式（Table 6）**：在输入最前端拼接 4 个随机初始化的格式专属特殊 token：
  - 分类：`concat([CLF], doc)`
  - 回归：`concat([RGN], doc)`
  - 邻近排序：`concat([PRX], doc)`
  - 即席搜索：`concat([QRY], query)`（查询侧）与 `concat([PRX], doc)`（候选文档侧）
- **两阶段训练数据构造（§5）**：
  1. **阶段一（`SPECTER2 Base` 引文预训练）**：跨 **23 个学科**构建 **6.2M 训练三元组 + 176K 验证三元组**（较 SPECTER 扩大 10 倍，每篇查询论文最多 10 个三元组：直接引用正例 + 6 个易负例 [4 同学科 + 2 跨学科] + 4 个“引文的引文”难负例，并纳入 SciNCL 三元组子集；5% 样本仅输入标题以增强缺摘要鲁棒性）。
  2. **阶段二（多格式多任务预微调）**：基于 SciRepEval 的 **8 个 `In-Train` 任务**（PRX/SRCH 每查询最多采样 5 个三元组，单任务上限 600K 样本），共 **3.27M 训练样本 + 446K 验证样本**；训练采用任务异构批采样（task-heterogeneous batching，每 batch 从各任务等量采样）。

### 2.2 整体处理流程（Overall Pipeline）
SPECTER2 采用“**宽学科引文底座预训练 + 按任务格式多表征预微调**”两阶段流程：先用 23 学科 6.2M 引文三元组将 SciBERT 升级为 `SPECTER2 Base`，再通过**控制码（Control Codes）**或**格式适配器（Adapters / PALs / Fusion）**在 4 大任务格式上联合预微调，实现给定 `(paper, format)` 即输出对应格式专属的 768 维文档向量。

```mermaid
flowchart LR
    A["23学科 6.2M 引文三元组 (含SciNCL子集)"] --> B["阶段一: SciBERT 继续预训练 -> SPECTER2 Base"]
    B --> C["阶段二: SciRepEval 8个In-Train任务 (3.27M样本, 4大格式)"]
    C --> D["方案A MTL CTRL: 输入前拼 [CLF]/[RGN]/[PRX]/[QRY], 取控制码末层向量"]
    C --> E["方案B Adapters: 冻结Base, 每层挂载格式专属Adapter(1M/格式), 取[CLS]向量"]
    D --> F["多格式损失联合优化: CE/BCE(CLF) + MSE(RGN) + L2 Triplet(PRX/SRCH)"]
    E --> F
    F --> G["推理(丢弃线性头): 按目标任务格式生成专属768维冻结向量(可平均集成)"]
```

1. **阶段一：宽学科引文预训练（`SPECTER2 Base`）**
   - 沿用 SPECTER 的 SciBERT 底座与 L2 三元组损失，但将语料扩展 10 倍至 23 个学科（6.2M 三元组）并融合跨学科负采样与 SciNCL 三元组，消除 CS/BioMed 学科偏科。
2. **阶段二：多格式表征学习（两种核心路线 + 集成）**
   - **控制码（`MTL CTRL`）**：在词表中新增 4 个格式 token 并拼在输入开头，全参数微调 Transformer，取末层对应控制码 token 的输出作为该格式的文档嵌入（每格式仅增 768 维参数，无额外推理开销）。
   - **适配器系列（`Adapters` / `PALs` / `Fusion`）**：在 Transformer 每层为每个任务格式挂载独立适配器模块并取经适配器后的 `[CLS]` 末层向量。其中单 `Adapters` 冻结主干、每格式仅 1M 参数（训练 0.96×、推理 1.05×）；`PALs` 含投影注意力且训全网（2M/格式，推理 1.29×）；`Fusion` 两步法融合所有适配器（22M/格式，推理 1.69×）。
   - **集成（`Adapters + MTL CTRL`）**：将同格式下 Adapter 与 Control Code 输出的两个 768 维向量直接取平均，不增加最终向量维度。
3. **阶段三：免微调下游推理**
   - 训练结束后**丢弃**分类/回归线性头；面对任意已知或未见下游任务，仅需指定其所属任务格式即可生成冻结向量并输入轻量评测器。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：对任意 `(文档/查询, 任务格式)` 对，输出适配该任务格式几何特性的 768 维稠密向量。
- **训练目标与损失函数（Training Objective / Loss，§4.2）**：按任务格式使用 3 类损失联合训练（不做额外损失权重缩放）：
  - **分类（CLF）**：顶层线性头 + **Cross-Entropy Loss**（多分类）或 **Sigmoid + Binary Cross-Entropy Loss**（多标签）。
  - **回归（RGN）**：顶层线性头 + **Mean Squared Error (MSE) Loss**（发表年份标签按引用数均值缩放以对齐量纲）。
  - **邻近排序 & 即席搜索（PRX & SRCH）**：L2 欧氏距离**三元组间隔损失**（Eq. 1，margin $\epsilon=1$）：
    $$L_{\text{triplet}} = \max\big\{d(\mathcal{Q}_E, \mathcal{P}_E^+) - d(\mathcal{Q}_E, \mathcal{P}_E^-) + \epsilon,\ 0\big\}$$
- **推理阶段输出方式（Inference）**：
  - 分类 / 回归：冻结嵌入输入**线性 SVM / 线性 SVR**（网格搜索调正则化参数 $C$，多类/多标签用 one-vs-all）。
  - 邻近排序 / 即席搜索：直接按**欧氏距离**升序排列候选文档（Paper-Reviewer Matching 用余弦相似度取候选人 Top-3 论文均值；S2AND 结合元数据走凝聚层次聚类）。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `SPECTER2 Base 引文语料` | 23 个 MAG 学科（Semantic Scholar） | 6.2M 训练三元组 + 176K 验证三元组（含 SciNCL 子集） | 论文标题+摘要（5% 仅标题）；每查询最多 10 三元组（直接引用正例 + 4 同学科/2 跨学科易负例 + 4 引文的引文难负例） | 独立 Train（6.2M）/ Val（176K） |
| `SciRepEval: In-Train (8 项)` | 多学科、生医（4 大格式） | 总计 3.27M 训练 / 446K 验证（单任务上限 600K）：MeSH(2.33M/259K)、FoS(677K 银/471 金)、CiteCount(203K/30K)、PubYear(219K/30K)、SameAuthor(Q:76K/14K)、HighInfCite(Q:66K/1.2K)、CiteTriplets(820K)、Search(Q:528K/2.6K) | CLF（30 类 MeSH / 23 学科多标签 FoS）；RGN（对数被引数 / 归一化年份）；PRX（同作者/高频引用≥4次/引文三元组）；SRCH（Semantic Scholar 点击日志+venue/year） | 8 项均含 Train+Dev 与独立 Test 留出集（Citation Triplets 仅训练不单测） |
| `SciRepEval: Out-of-Train CLF (4 项)` | 仿生学、生医、多学科 | Biomimicry(10,991)、DRSM(7,520 银 / 955 金)、SciDocs MAG(23,540)、SciDocs MeSH(25,003) | 标题+摘要；二分类（Biomimicry 13% 正例）、罕见病 6 方面（DRSM）、MAG 19 类 / MeSH 11 类；含 few-shot（5/10/16/24/64-shot）与全量评估 | 仅用于零训练评测（线性 SVM 内部按标准切分，文中未详列具体比例） |
| `SciRepEval: Out-of-Train RGN (3 项)` | AI 会议（OpenReview ICLR）、arXiv | Peer Review Score(10,210)、h-Index(8,438)、Tweet Mentions(25,655) | 标题+摘要；连续数值标签分别为 ICLR 审稿均分 [0–10]、作者最高 h-index [0,1]、推特提及与转发归一化总和 | 仅用于零训练评测（线性 SVR 评估，具体划分比例文中未明确说明） |
| `SciRepEval: Out-of-Train PRX (7 项)` | 多学科、生医、CS | S2AND-mini(68,968 簇/10,942 签名对)、Reviewer Matching(Q:107/P:1,729)、RELISH(Q:3,190/P:191K)、SciDocs 4 项(各 Q:1K/P:~30K) | 作者消歧聚类、NeurIPS/ICIP 审稿人 0–3 级匹配、RELISH 生医 0–2 级推荐、SciDocs 4 项近邻排序 | 全部为留出评测集（零训练） |
| `SciRepEval: Out-of-Train SRCH (2 项)` | 营养学、COVID-19 医学 | NFCorpus(Q:323/P:44.6K)、TREC-COVID(Q:50/P:69.3K) | 短文本查询对 PubMed / CORD-19 候选论文做 0–2 级相关性检索 | 全部为留出评测集（零训练） |
| `MDCR (外部基准)` | 19 个 MAG 学科（Medić & Šnajder, 2022） | 多学科大候选池引文推荐（具体文档数见原论文，文中未详列） | 给定查询论文标题+摘要，从大候选池检索其引用文献 | 官方评测集（Table 5 & Table 10 按 19 学科拆解） |

> 补充说明：SciRepEval 训练语料在各学科上的文档规模平均达到 SciDocs（SPECTER 训练三元组）的 **105 倍**（Table 9），大幅缓解了 CS/生医偏科问题。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Macro F1` / `Binary F1` | ↑ | 用于 6 项分类任务（FoS、DRSM、Biomimicry 为各 few-shot 与全量 F1 的均值） | 分类与少样本泛化能力 |
| `Kendall's τ` | ↑ | 用于 5 项回归任务，计算真实值与预测值的等级相关系数（映射至 0–100，避免无界 MSE 扭曲总均值） | 连续属性排序回归能力 |
| `MAP` / `nDCG` / `P@5, P@10` / $B^3$ F1 | ↑ | `pytrec_eval` 计算排序指标；审稿人匹配取软/硬二值化 P@5 与 P@10 四数均值；S2AND 用聚类 $B^3$ F1 | 邻近检索、即席搜索与消歧质量 |
| `Average` (In / Out / All) | ↑ | 全部 0–100 标度单项指标的算术平均（5 种子均值±标准差，ANOVA + Tukey $\alpha=0.05$ 检验） | 跨格式综合表征能力 |
| `Params / Runtime` | ↓ | 每任务格式新增参数量及相对 `MTL CTRL` 的训练（1k 样本）/ 推理（10k 样本）耗时倍数 | 参数与推理部署效率 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：通用文本嵌入 SOTA（`E5-base-v2`、`MPNet`，基于 10 亿+句对训练）、科学预训练模型（`SciBERT`）、科学文档表征（`SPECTER`、`SciNCL`、`ASPIRE` [PRX 子集 Table 7]），以及 MDCR 上的 `BM25`。
- **关键实验设置（Appendix B）**：
  - 硬件与精度：2×48GB NVIDIA Quadro RTX 8000，FP16 混合精度，最大输入 512 tokens，有效 batch size = 256。
  - 优化配置：AdamW（$\epsilon=10^{-8}$），700 步线性 warmup + 逆平方根衰减，峰值学习率 `5e-5`；Base 模型与 PALs 训练 2 epochs，单 Adapter 最多 6 epochs，Fusion 最多 4 epochs；所有训练变体报告 5 个随机种子均值与标准差。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2，SciRepEval Overall / In-Train / Out-of-Train）**：
  - **基线表现**：`SciBERT`（58.0）、`MPNet`（65.3）、`E5-base-v2`（67.0）、`SPECTER`（67.5）、`SciNCL`（68.8），证实通用嵌入模型仍不敌科学领域引文模型。
  - **宽学科底座收益**：`SPECTER2 Base` 达 **69.1**（Out-of-Train 73.6 已反超 SciNCL 73.4）。
  - **单向量多任务失效**：`MTL CLS` 总均分仅 **69.0**——虽然 In-Train 涨至 60.2（+3.9），但 Out-of-Train 反跌至 72.1（-1.5），存在明显负迁移。
  - **多格式表征全面突破**：`MTL CTRL` **70.4**、`PALs` **69.9**、`Adapters` **70.9**（Out-of-Train 73.9）、`Fusion` **70.9**、集成 **`Adapters + MTL CTRL`** 达最高 **71.2**（In-Train 62.9 / Out-of-Train 74.1，较 SciNCL 提升 **+2.4**、较 SPECTER 提升 **+3.7**）。
- **外部基准与跨底座鲁棒性**：
  - **MDCR 多学科引文推荐（Table 5 & Table 10）**：`BM25`（MAP 33.7 / R@5 28.5）曾击败旧神经模型，但 `SPECTER2 Adapters` 达 **38.4 / 33.0** 刷新 SOTA，在 19 个学科中除 Geology 与 History 外全部持平或超越 BM25（而单向量 `MTL CLS` 退化至 34.6 / 24.9）。
  - **PRX 子集对比 ASPIRE（Appendix C Table 7）**：`SPECTER2 Adapters`（83.6）与 `MTL CTRL`（83.3）均超越 `TS/OT ASPIRE`（82.5–82.8）。
  - **跨底座一致性（Appendix D Table 8）**：换用 `SPECTER` 或 `SciNCL` 作为底座，`MTL CTRL` 与 `Adapters` 同样大幅优于 `MTL CLS`（SPECTER: 70.6 vs 68.6；SciNCL: 71.0 vs 68.8）。
- **核心分析与效率权衡**：
  - **格式专门化验证（Table 3）**：用 4 种控制码交叉测试 4 类任务，无论 In-Train 还是 Out-of-Train，**对角线全部最优**；按格式划分比 5 次随机划分平均高出 **>2.7 分**。
  - **效率对比（Table 4）**：`MTL CTRL`（768 参/格式，1×/1×）与 `Adapters`（1M 参/格式，0.96× 训练 / 1.05× 推理）效率极佳，远胜 `Fusion`（22M 参，1.69× 推理）与集成（2.05× 推理），故作者公开发布 `SPECTER2 Base` + 格式 `Adapters` 作为首选方案。
  - **引文目标与任务组合消融（Appendix F & H Table 11）**：移除引文预测目标会使 `SciBERT + MTL CTRL` 的 Out-of-Train 从 57.9 降至 57.5；四格式全量联合训练综合均分最高（70.4）。
- **局限性（§8）**：仍仅依赖标题与摘要（不含全文，缺摘要时虽有 5% 仅标题训练但性能仍可能下降）；暂未涵盖问答、生成等更多格式；尚缺在线 A/B 测试验证离线涨点向真实生产指标的转化。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：作为整个“引文感知科学文档表征”演进脉络（**Citeomatic 2018 → SPECTER 2020 → SciNCL 2022 / ASPIRE 2022 → SPECTER2 & SciRepEval 2023**）的集大成收官之作，非常适合在第二章相关工作收尾处系统梳理，也可将 **SciRepEval** 与 **SPECTER2** 直接作为毕业论文的强基线与核心评测框架。
- **可借鉴之处**：
  1. **“按任务格式分治”的架构直觉**：单向量表征无法兼顾线性可分（分类）、保序（回归）与度量空间距离（检索）的几何冲突；用极低成本的 Adapter（1M 参数/格式）或 Control Code（768 参数/格式）解耦不同格式的嵌入空间，是比强行把一切塞进单一向量更本质的解法。
  2. **基准设计的严谨性**：SciRepEval 明确区分 `In-Train` 与 `Out-of-Train`、披露 SciDocs 4 项任务 >0.99 的高相关性陷阱、用 Kendall's $\tau$ 替代无界 MSE 防止平均分失真，这些评测规范极具参考价值。
  3. **数据规模与学科均衡的价值**：把引文训练语料从 2 学科扩到 23 学科（6.2M 三元组）并纳入 5% 缺摘要样本，直接扭转了神经模型在多学科引文推荐 MDCR 上输给 BM25 的局面。
- **批判性思考与可改进点**：
  1. **多格式 × 多方面（Aspect）的融合空间**：SPECTER2 解决的是“面向不同任务格式的多向量”（如 `[CLF]` vs `[PRX]`），而 ASPIRE 解决的是“面向论文内部不同语义方面的多向量”（如背景/方法/结果），二者完全正交，后续工作可探索在同一框架下同时支持任务格式适配与细粒度句级/段落级对齐。
  2. **仍受限于 512 token 截断与 BERT-base 底座**：SPECTER2 仍基于 SciBERT（110M 参数、512 token 上限），面对现代长上下文编码器或大语言模型（LLM-based embeddings，如指令微调的 E5-Mistral / GritLM 等），如何用自然语言指令替代固定 4 种离散控制码并引入全文信息，是向下一代科学表征演进的直接方向。
