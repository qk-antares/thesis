# LitFM: A Retrieval Augmented Structure-aware Foundation Model For Citation Graphs

> **中文译名**：LitFM：面向引文图的检索增强结构感知文献基座模型
> **作者与机构**：Jiasheng Zhang¹, Ali Maatouk², Jialin Chen², Ngoc Bui², Qianqian Xie², Leandros Tassiulas², Hua Xu², Jie Shao¹*, Rex Ying² (¹ 电子科技大学；² 耶鲁大学)
> **发表会议 / 年份**：KDD '25 (Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2, Aug 3–7, 2025, pp. 3728–3739)
> **研究标签**：`Citation Graph` `Foundation Model` `Graph RAG` `Instruction Tuning` `Related Work Generation`
> **PDF 原文备份**：[2025_KDD_LitFM.pdf](../llm-based-rec-pdf/2025_KDD_LitFM.pdf)
> **代码 / 项目主页**：https://doi.org/10.5281/zenodo.15510767
> **一句话总结（TL;DR）**：针对通用 LLM 在学术文献任务中易产生引文/知识/上下文三类幻觉、且现有图 RAG 检索依赖完整查询并受限于“马太效应”的问题，本文提出首个统一处理六类学术文献任务的文献基座模型 **LitFM**：核心包含带“伪查询重建”与“主题/多样性重排”的自监督图检索器、融合节点与边级 5 类多任务指令微调的知识注入 LLM（LoRA 微调 Vicuna-7B/13B），以及面向相关工作生成的 6 步可控 CoT 推理管线，在自建三大领域百万级引文图基准上全面超越 `GPT-4o`、`DeepSeek-R1` 与 `G-Retriever` 等强基线。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 大语言模型（LLM）显著降低了学术文献调研、引文预测和综述撰写等任务的人力成本，但零样本直接生成往往不可靠。
- 如 Figure 1(a) 所示，现有大模型在学术文献生成中普遍面临三大幻觉：**引文幻觉（Citation hallucination，捏造不存在文献）**、**知识幻觉（Knowledge hallucination，领域事实错误）** 与 **上下文幻觉（Context hallucination，输出偏离用户文本的内容）**。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（单任务微调难以迁移）**：既有微调方法通常只针对单一文献任务（如仅做链接预测或仅做综述生成），忽略跨任务知识迁移，且与真实演化中的引文图脱节。
- **痛点 2（现有图 RAG 检索对不完整查询脆弱且受困于“马太效应”）**：当前 SOTA 图检索方法（如 `G-Retriever`、`GRAG`）高度依赖查询文本的精确性与完整度，面对真实科研中残缺/模糊查询时效果急剧恶化；此外，仅依赖粗粒度语义相似度与图消息传递会触发度偏置（degree bias），导致过度推荐高被引热门文献（即“马太效应 Matthew effect”），挤压细分子领域长尾文献的曝光率。
- **痛点 3（缺乏带精细上下文与综述标识的大规模跨学科基准）**：如 `ogbn-arxiv-TA` 等现有引文图缺乏精确的句子级引用上下文及“是否出现在 Related Work 章节”的标识，且现有复杂生成任务（如相关工作生成）缺乏可个性化定制的主题与引用数量控制机制。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：给定特定学科的引文图 $\mathcal{G} = (V, E)$（节点为论文，边为引用关系）以及用户查询 $x$（对应标题生成、摘要补全、论文推荐、引用链接预测、引用句生成、相关工作生成等 6 类任务），如何统一完成：
  1. 根据用户个性化需求生成差异化检索主题；
  2. 在引文图 $\mathcal{G}$ 上高准度且多样化地检索相关参考论文（含应对不完整查询的伪查询重构）；
  3. 由注入领域与图结构知识的基座 LLM 端到端生成低幻觉输出 $y$（并具备对图外未见新论文的泛化能力）。
- **主要贡献**：
  1. **提出结构感知与多样性增强的图检索器**：引入基于 1 层消息传递的邻居感知候选编码、应对残缺查询的**伪查询嵌入重建（Pseudo-query Embedding）**，以及抑制马太效应的**主题控制检索 + 多样性重排**（检索精度相对 SOTA 提升 28.1%）。
  2. **提出多任务指令微调与 CoT 推理范式**：在节点级（标题生成、摘要补全）和边级（论文推荐、链接预测、引用句生成）共 5 类任务上对 LLM 进行 LoRA 指令微调，构建知识注入基座 `LitFM-7B/13B`，并针对复杂 Related Work 生成设计 6 步可控 CoT 流程（在 6 项任务上平均超越 SOTA 7.52%）。
  3. **构建大规模多领域基准并开源系统**：从 PubMed Central 和 arXiv 分别构建覆盖 **Medicine（210 万节点）、CS（34 万节点）、Physics（5.9 万节点）** 的三套带局部引用上下文与 Related Work 标注的大规模引文图数据集，并开源代码及图形用户界面（GUI）。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：兼具**文本属性引文图 $\mathcal{G}=(V, E)$** 与**自然语言指令 Prompt**。
  - **图检索器输入**：引文图每篇论文节点 $i$ 的标题 $T_i$ 与摘要 $A_i$，先由**冻结的 `BERT-base-uncased`**（最大长度 `512`，输出维度 $d=768$）分别编码并相加得到节点初始特征：$z_i = LM(T_i) + LM(A_i) \in \mathbb{R}^{768}$；在线查询文本 $x$ 同样由冻结 BERT 编码。
  - **LLM 指令微调与推理输入（Figure 7 & Figure 8）**：结构化的 `Human` 指令文本，包含当前目标论文信息（Title / Abstract / 部分 Abstract），以及图检索器召回的 Top-$k$（$k \in \{1, 3, 5, 10\}$）关联论文信息作为 **`Graph Augmentation`** 外部上下文（如邻居论文的标题、摘要或他文引用的例句）。

### 2.2 整体处理流程（Overall Pipeline）
**LitFM** 由四个协同环节构成：首先构建带精细引文上下文的多领域引文图；接着通过自监督对比学习训练具有“伪查询重建”能力的邻居感知图检索器，并在检索期利用 LLM 生成多主题搭配“多样性重排”打破马太效应；随后将检索结果作为上下文注入经过 5 类节点/边级任务 LoRA 微调的知识注入 LLM（`Vicuna-7B/13B`）；最后针对复杂“相关工作生成”任务，采用可由超参 $M$、$L$ 调控的 6 步链式思考（CoT）完成综述写作。

```mermaid
flowchart TB
    A["阶段一: 引文图构建与特征初始化<br/>PubMed / arXiv LaTeX 解析<br/>z_i = BERT(T_i) + BERT(A_i) ∈ R^768"] --> B["阶段二a: 自监督图检索器训练<br/>1-hop 邻域消息传递聚合得 c_j<br/>MLP 重建伪查询 p_j 逼近源论文 z_i (L_re + L_nce)"]
    A --> C["阶段二b: 主题控制检索与多样性重排<br/>LLM 生成 M 个主题描述 D_i^m → 主题查询 z_i^m<br/>结合语义排名与中心偏离多样性排名之和选 Top-k"]
    B --> C
    C -->|"检索 Top-k 参考论文 (Graph Augmentation)"| D["阶段三: 知识注入 LLM (LoRA 微调 Vicuna-7B/13B)<br/>统一多任务指令微调:<br/>• 节点级: 标题生成 / 摘要补全<br/>• 边级: 链接预测 / 引文推荐 / 引用句生成"]
    D --> E{"阶段四: 推理路由"}
    E -->|"一般 5 类任务"| F["直接结合检索增强生成结果 y"]
    E -->|"复杂相关工作生成"| G["6步可控 CoT 推理管线<br/>1.定M个主题 → 2.检索 → 3.选Top-L论文<br/>4.生成引文句 → 5.按主题成段 → 6.连贯整合"]
```

1. **阶段一：带伪查询重建的自监督图检索器（Sec. 3.1）**
   - **查询与候选编码**：给定引文图节点 $i$，查询投影 $q_i = W^q z_i + b^q \in \mathbb{R}^{d_1}$；候选论文 $j$ 通过 1 层消息传递聚合其 1 跳邻居特征（Eq. 1）：
     $$c_j = W^{c1} z_j + \frac{1}{|N(j)|} \sum_{k \in N(j)} W^{c2} z_k + b^c \in \mathbb{R}^{d_1}$$
   - **伪查询重建（应对不完整查询）**：将引文边 $(i, j) \in E$ 视为“源论文 $i$ 是目标论文 $j$ 的理想黄金查询”，用 MLP 从候选嵌入预测伪查询嵌入 $p_j = \text{MLP}(c_j) \in \mathbb{R}^{d_1}$，在训练中令 $p_j$ 重建 $z_i$；
   - **检索匹配（Eq. 4）**：对任意输入查询 $x$，计算 $q_x = W^q LM(x) + b^q$，取增强余弦相似度最高的前 $k$ 篇：$V_k(x) = \text{argtop}_{n \in V} \cos(q_x, c_n + p_n)$。
2. **阶段二：质量-多样性平衡检索（Sec. 3.2）**
   - **主题控制检索**：先让 LLM 提炼目标论文的 $M$ 个研究主题描述 $D_i^m$，生成多视角查询嵌入 $z_i^m = LM(T_i) + LM(A_i) + LM(D_i^m)$（Eq. 5），减少长摘要噪声并支持定向领域筛选；
   - **多样性重排（抑制马太效应）**：对主题 $m$ 的候选集 $\mathcal{T}(m)$ 计算语义中心向量 $C_m = \sum_{n\in\mathcal{T}(m)} (LM(T_n)+LM(A_n))$（Eq. 6），依据 $-\cos(C_m, LM(T_n)+LM(A_n))$ 得到多样性排序（越不落入主流热点中心越靠前），将该多样性排名与原语义相似度排名直接相加，取总和最低的 Top-$k$ 篇。
3. **阶段三：多任务 LoRA 指令微调（Sec. 3.3 & Fig. 7）**
   - 混合节点级任务（`Title Generation`、`Abstract Completion`）与边级任务（`Citation Link Prediction`、`Citation Recommendation`、`Citation Sentence Generation`），在 Prompt 中均嵌入由图检索器或邻域提供的 `Graph Augmentation` 增强文献，使用 8-bit LoRA 微调 `Vicuna-7B/13B`。
4. **阶段四：可控 CoT 相关工作生成（Sec. 3.4 & Fig. 8）**
   - 将端到端综述写作拆解为：**主题总结（超参 $M$/$K$ 控制段落与覆盖面） $\rightarrow$ 主题检索 $\rightarrow$ 候选论文推荐（超参 $L$ 控制引用总数） $\rightarrow$ 逐篇引用句生成 $\rightarrow$ 按主题组织段落 $\rightarrow$ 整合润色为完整 Related Work**。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **图检索器**：预测查询文本 $x$ 与候选节点（及其重建伪查询）之间的增强余弦相似度分数 $\cos(q_x, c_n + p_n)$，输出 Top-$k$ 候选参考论文集合。
  - **知识注入 LLM**：根据不同任务指令分别生成标题文本、补全后的摘要、`YES/NO` 链接判别、推荐候选序号、引用句文本，或分主题的完整 Related Work 章节（带真实引文标号）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **图检索器（自监督联合损失，Eq. 2 & Eq. 3）**：
    - 伪查询 $\ell_1$ 重建正则损失：$\mathcal{L}_{\text{re}} = \sum_{(i,j)\in\mathcal{G}} \|z_i - p_j\|_1$；
    - 增强对比学习 InfoNCE 损失（以 $\text{sim}(i, j) = \cos(q_i, c_j + p_j)$ 为相似度，每个节点采样 10 个负例 $j' \notin N(i)$）：
      $$\mathcal{L}_{\text{nce}} = -\frac{1}{|N(i)|} \sum_{j \in N(i)} \log \frac{\exp(\text{sim}(i, j))}{\sum_{j' \notin N(i)} \exp(\text{sim}(i, j'))}$$
      联合最小化 $\mathcal{L}_{\text{nce}} + \mathcal{L}_{\text{re}}$。
  - **LLM 指令微调**：采用标准自回归交叉熵（Next-Token Prediction）损失，通过 LoRA（`rank=8, alpha=32`，仅更新 `Q, K, V, O` 投影矩阵）微调 `Vicuna-7B/13B`。
- **推理阶段输出方式（Inference）**：
  - 图检索器与推理时实时传入引文图配合使用（支持未见过的新论文即时接入）；LLM 推理统一设置 `temperature = 0.7`、`top_p = 0.95`、`repetition_penalty = 1.15`、`max_new_tokens = 1024`。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

论文自建并公开了覆盖三大领域的引用图基准数据集（Table 9 & Appendix B）：

| 数据集名称 | 领域 / 来源 | 规模（节点 / 边 / 相关工作章节） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `Medicine` | 生物医学（源自 PubMed Central XML） | **2.1M** 论文节点 / **7.4M** 引用边 / **1.5M** Related Work 章节 | 节点含 `Title`、`Abstract`、`Related Work`（如有）；每条边标注 `Sentence`（引用句）、`Preceding/Following Sentence`（前后句局部上下文）以及 `In Related Work` 布尔标志 | **检索器**：边按 `7:1.5:1.5` 划分（早停看 Val P@5）；**下游/LLM 测试**：采样 `2,000` 个节点的连通稠密子图作测试集，其余节点/边抽 `20,000` 节点子图构造多任务指令训练集 |
| `Computer Science (CS)` | 计算机科学（源自 arXiv LaTeX 源码） | **340k** 论文节点 / **3.2M** 引用边 / **188k** Related Work 章节 | 同上（解析 LaTeX 源码与 `.bib`/`.bbl` 映射 arXiv ID，提取标题、摘要、Related Work 与边级引用句+前后句上下文） | 同上：采样 `2,000` 节点稠密子图作测试集，其余区域抽 `20,000` 节点构造指令训练集 |
| `Physics` | 物理学（源自 arXiv LaTeX 源码） | **59k** 论文节点 / **120k** 引用边 / **19k** Related Work 章节 | 同上（节点属性+边级引用句子及局部上下文+是否属于综述引用标签） | 同上：采样 `2,000` 节点稠密子图作测试集，其余区域抽 `20,000` 节点构造指令训练集 |

> 补充说明：在构造多任务指令训练集时，对于链接预测按 1:1 构造正负样本；引文推荐每条边采样 10 个随机负样本构成 11 选 1（注：Sec. 4.2 提到测试阶段候选集固定大小为 `10`，即随机采样负例与候选构成 10 选 1）；摘要补全仅向 LLM 提供摘要前 10% 内容；图增强参考论文数测试范围 $k \in \{1, 3, 5, 10\}$。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Accuracy` | ↑ | 1:1 正负样本对上的二分类准确率 | Citation Link Prediction 准确率 |
| `Hits@1` | ↑ | 10 篇候选论文中模型首位即命中真实引用论文的比例 | Citation Recommendation 首位命中率 |
| `BERTScore` (Precision / F-score) | ↑ | 基于预训练 BERT 上下文嵌入计算生成文本与真值文本的语义相似度 | Title / Abstract / Citation Sentence / Related Work 生成语义质量 |
| `ROUGE-L` | ↑ | 基于最长公共子序列（LCS）的文本重合度 | Related Work 生成内容覆盖率 |
| `Precision@5` (`P@5`) / `P@10` | ↑ | 图检索器返回的前 5 / 前 10 篇文献中真实相关文献的比例 | 图检索器召回准确率 |
| `Distribution` / `Similarity` / `Overlap` | ↓ | `Distribution`：推荐分布与真实引文分布距离；`Similarity`：推荐集合内部语义相似度；`Overlap`：同主题不同论文推荐结果重叠率 | 检索多样性与马太效应抑制效果 |
| `L / NP / NC / RPC` & `Human Eval (Q1–Q6)` | 接近真值 / ↑ | 文本长度 `L`、段落数 `NP`、引文数 `NC`、含引文段落比 `RPC`；人工 1–5 分制评估相关性、多样性、结构清晰度、细节、引文量与领域风格 | Related Work 结构统计对齐度与专家主观质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - 通用开源/闭源 LLM：`Vicuna-7b/13b`、`Mistral-7b`、`Llama3-8b`、`GPT-3.5-turbo`、`GPT-4o`、`DeepSeek-R1`（用于人工评估）。
  - 领域文献/图专用模型：`GAT + BERT`、`SciLitLLM`、`SciRIFF`、`OAG-BERT`。
  - 图检索 RAG 基线：`G-Retriever`、`GRAG`、`BAAI`、`bert-base-uncased`。
- **关键实验设置**：
  - 硬件环境：NVIDIA A40 (48GB) GPU；5 次随机种子运行取均值；
  - 图检索器：Adam，500 epochs（patience=5），`BERT-base-uncased` 冻结，max_len=512，负例数=10，最大邻居数=10；
  - LLM LoRA 微调：8-bit 加载，rank=8, alpha=32, dropout=0.05，AdamW `lr=2e-4`，bs=2，grad_accum=8，max_steps=40,000。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 1 & Table 2，5 项一般任务）**：
  - **链接预测与引文推荐（Table 1）**：`LitFM-13b` 在三个领域全面第一：链接预测准确率在 CS / Physics / Medicine 分别达 **`0.903 / 0.919 / 0.953`**（比次优分别高 `4.3% / 5.5% / 8.0%`）；引文推荐 `Hits@1` 分别达 **`0.906 / 0.915 / 0.908`**（比次优高 `8.2% / 5.6% / 5.9%`），显著超越 `GPT-4o`（Link Prediction 仅 0.728/0.711/0.803）与 `GAT+BERT`（0.865/0.871/0.882）。
  - **3 项文本生成任务（Table 2）**：`LitFM-13b` 在所有 3 个数据集的 `Title Generation`、`Abstract Completion`、`Citation Sentence Generation` 的 BERTScore F-score 上全部取得最高分（且 `LitFM-7b` 在引用句生成上亦超越更大参数的 `Vicuna-13b` 与 `Llama3-8b`），在专业术语密集且图较稀疏的 `Medicine` 数据集上提升尤甚。
- **图检索器与多样性消融（Table 3 & Table 4）**：
  - **检索精度断层领先（Table 3）**：`Graph retriever` 的 P@5 / P@10 在 CS（`0.623 / 0.760`）、Physics（`0.736 / 0.832`）和 Medicine（`0.723 / 0.714`）上全面碾压 `G-Retriever`（CS P@10=0.301）和 `GRAG`（CS P@10=0.343）。消融显示移除伪查询嵌入（w/o pseudo-query）或移除邻居感知聚合（w/o neighbor-aware）均导致精度暴跌（Physics P@10 分别从 `0.832` 跌至 `0.643` 和 **`0.141`**）。
  - **有效缓解马太效应（Table 4）**：加入多样性重排的 `Graph retriever-D*` 将 CS 图上的引文分布距离降至 `123.51`、推荐重叠率降至 `0.093`（远低于基线 BERT 的 `0.246` 与 `G-Retriever` 的 `0.132`）。
  - **检索增强效果优于直接使用真值引文（Fig. 4a & 4b）**：在链接预测任务上，采用 `Graph Retriever` 召回的论文增强（`0.956`）甚至微弱高于使用真值引文增强（`0.95`），因为检索器过滤了关联不紧密的噪声引用；同时增强数量过多会提升引用句生成质量但略微降低引文推荐精确度。
- **Related Work 生成与人工评估（Table 5–8 & Fig. 6）**：
  - `LitFM-13b` 在 CS（BERTScore `0.819`, ROUGE `0.224`）和 Physics（BERTScore `0.766`）上整体超越 `GPT-4o`；去掉 CoT 或去掉 Graph Retriever 会导致 ROUGE 分数大幅下降（Table 7，CS ROUGE 从 `0.224` 分别跌至 `0.204` 和 `0.127`）。
  - **专家人工评测（Table 8）**：在 6 项指标中，`LitFM-13b` 在**多样性（Q2=4.8）、细节深度（Q4=4.6）、引文数量恰当性（Q5=4.8）和领域写作风格契合度（Q6=4.4）**上均显著领先 `GPT-4o`（3.6~4.0）和 `DeepSeek-R1`（3.2~4.0），综合相关工作质量领先；仅在段落结构与英文表达流畅度（Q3=4.2）上因基座参数规模限制略逊于 `GPT-4o`（5.0）和 `DeepSeek-R1`（4.6）。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为“**图检索增强（Graph RAG）与多任务学术文献基座模型**”章节的 SOTA 核心方法参考。与 `2026_WWW_CiteRAG`（纯文本多级对比检索 + ChatML 生成）相比，`LitFM` 在**显式利用引文图拓扑、解决残缺查询的伪查询重构、抑制马太效应的多样性重排、以及可操控的 CoT 综述生成**方面具有鲜明特色。
- **可借鉴之处**：
  1. **伪查询重建（Pseudo-Query Embedding）解决短/模糊查询**：在引文边 $(i, j)$ 上训练候选节点 $j$ 通过邻居聚合向量 $c_j$ 反向重构源论文表示 $z_i$（$\ell_1$ 损失），推理时用 $\cos(q_x, c_n + p_n)$ 匹配——这一思路对解决“用户写作时只给出半句话或模糊想法”的局部引文检索非常有效。
  2. **多样性重排（Diversity-Guided Re-Ranking）公式简单高效**：用同主题召回集合的均值中心向量 $C_m$ 计算负余弦相似度作为多样性排名，并与相关性排名直接相加（Eq. 6），无需复杂 DPP 行列式计算即可显著压低高被引马太效应与重复率。
  3. **多任务协同迁移设计**：将摘要补全、标题生成（节点级）与链接预测、推荐、引用句生成（边级）联合 LoRA 微调，显著增强模型对学科术语与文献关系的内化能力，减少了检索注入时的上下文幻觉。
- **批判性思考与可改进点**：
  1. **评测设定仍偏受限（引文推荐 10 选 1 & 2000 节点小测试子图）**：在 Table 1 的引文推荐评测中，候选集大小固定为 `10`（从随机负例+真值中选 1，Hits@1 高达 `0.906`），这与 `HAtten` / `SymTax` / `CiteRAG` 在几十万~百万级全库中检索并排序（Recall@10/20 常在 `0.07~0.65` 之间）的难度不可直接横向对比。
  2. **缺乏细粒度局部正文位置级的联合评测**：虽然数据集边上抽取了局部上下文（前后句），但在主体 5 个微调任务中（Fig. 7），`Citation Recommendation` 和 `Citation Link Prediction` 的输入仍主要是 Paper A 与 Paper B 的 `Title + Abstract`（篇级而非局部 `[ref]` 占位符级），将局部上下文融入上述多任务框架是很有价值的延伸点。
  3. **图检索器编码底座较弱且偏静态**：节点和查询初始编码使用的是**冻结的 `BERT-base-uncased`**，若替换为科学领域预训练或对比微调过的编码器（如 `SciBERT`、`SPECTER` 或 `CiteRAG` 的 `Qwen3-Embedding`），检索上限有望进一步突破。
