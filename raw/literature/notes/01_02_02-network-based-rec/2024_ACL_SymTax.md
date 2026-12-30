# SymTax: Symbiotic Relationship and Taxonomy Fusion for Effective Citation Recommendation

> **中文译名**：SymTax：融合共生关系与分类体系的有效引文推荐方法
> **作者与机构**：Karan Goyal (IIIT Delhi, India), Mayank Goel (NSUT Delhi, India), Vikram Goyal (IIIT Delhi, India), Mukesh Mohania (IIIT Delhi, India)
> **发表会议 / 年份**：Findings of ACL 2024 (August 11–16, 2024, pp. 8997–9008)
> **研究标签**：`Local Citation Recommendation` `Hyperbolic Space` `Taxonomy Fusion` `Symbiotic Relationship` `Dataset`
> **PDF 原文备份**：[2024_ACL_SymTax.pdf](../network-based-rec-pdf/2024_ACL_SymTax.pdf)
> **代码 / 项目主页**：https://github.com/goyalkaraniit/SymTax
> **一句话总结（TL;DR）**：针对局部引文推荐缺乏人类引用行为建模、孤立上下文语义不足及现有数据集陈旧稀疏的问题，本文提出了三阶段架构 **SymTax**（预取器 Prefetcher + 基于引文图出度邻居“共生关系”的扩充器 Enricher + 结合 arXiv-ACM 分类融合与双曲空间距离的重排器 Reranker），并构建了包含 827 万条引文上下文的大规模数据集 **ArSyTa**，在 5 个数据集上全面大幅超越 SOTA 基线（Recall@5 最高提升 39.25%）。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 引文推荐（Citation Recommendation）旨在帮助学者在快速增长的学术文献中找到恰当的参考文献，主要分为两类：
  - **全局引文推荐（Global）**：给定整篇论文的标题和摘要（或全文），推荐整篇论文的参考列表。
  - **局部引文推荐（Local）**：给定论文中的某一特定文本片段（即引用上下文 Citation Context，如包含 `CitX` 占位符的段落），推荐最契合该具体位置的先驱工作。本文聚焦于更具细粒度且贴近真实写作痛点的**局部引文推荐任务**。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（局部上下文孤立且缺乏人类引用行为建模）**：仅依靠局部引用句往往无法唯一确定目标文献（例如 *"This can have extreme consequences in real-life scenarios such as autonomous cars CitX."* 脱离全局背景难以定位具体论文）。此外，现有方法仅关注文本匹配或全局属性，忽视了学者真实写作时“先找一批高度相关的核心文献，再大量引用这些文献自身所引参考文献”的**共生引用行为（Symbiosis）**。
- **痛点 2（图方法可扩展性差、树状学科关系建模不足）**：此前结合 BERT 与图卷积网络的模型（如 BERT-GCN）因 GNN 计算代价高昂，只能在仅数千条样本的小数据集上运行；同时扁平的学科分类标签（如 arXiv 分类）缺乏泛化、特化与包含等层次语义，在欧氏空间中难以有效表征。
- **痛点 3（现有基准数据集陈旧、规模小或上下文残缺）**：`ACL-200` 与 `FullTextPeerRead` 仅含数千篇论文；`RefSeer` 截至 2014 年已过时；`arXiv(HAtten)` 等均采用机械的 `±200` 字符截断窗口作为上下文，常截断句子且缺少学科分类、章节标题等特征。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：给定查询论文的局部引用上下文、标题、摘要、学科分类以及有向引文网络 $G=(V, E)$，通过高效召回、候选扩充与细粒度重排，预测并返回排名前 $K$ 的最相关被引用文献（Top-K Articles）。
- **主要贡献**：
  1. **数据集贡献（ArSyTa）**：从 474,341 篇计算机科学 arXiv 论文（2007–2023）中抽取构造了 **8,279,214（827 万）条**完整引文上下文，以引用句前后各一句作为完整上下文，并附带节标题与 40 类扁平 arXiv 分类标签，密度和规模远超现有数据集。
  2. **概念创新（Symbiosis 共生关系扩充）**：借鉴生物学“共生关系”（互利共生 mutualism 与寄生共生 parasitism），设计仅在推理阶段使用的 `Enricher` 模块，利用初筛候选论文的 1 跳出度邻居扩充候选池。
  3. **方法创新（Taxonomy Fusion & Hyperbolic Reranker）**：提出将扁平 arXiv 分类映射并融合到层次化 ACM 分类树中（支持向量融合与图融合），再投影到**双曲空间（Hyperbolic Space）**计算查询与候选间的双曲分离度（Hyperbolic Separation）作为隐特征参与重排。
  4. **实证贡献**：在 5 个数据集、6 个指标上全面超越 SOTA（`HAtten`），仅依赖共生扩充模块在 `ACL-200` 和 `RefSeer` 上的 Recall@5 就分别超越 SOTA **26.66%** 和 **39.25%**，完整框架在 `ArSyTa` 上超越 SOTA **22.56%**。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：包含**文本序列**、**离散分类标签**以及**有向引文网络图结构**。
  - **Query（查询端）**：局部引用上下文（Citation Context，在 ArSyTa 中为引用句及其前后相邻完整句子）、引用论文的 `Title` 与 `Abstract`，以及所属的扁平 `arXiv` 分类标签（如 `cs.CV`、`cs.LG`，仅在具备分类属性的数据集如 ArSyTa 上启用）。
  - **Candidate & Graph（候选端与引文网）**：候选论文的 `Title`、`Abstract`（及分类标签），以及全局有向引文网络 $G=(V, E)$（节点为论文及元数据，有向边表示引用关系）。
  - **Reranker 文本拼接输入**：`[CLS] + Citation Context + Title + Abstract + [SEP] + Title + Abstract`（最大序列长度 `512`）。
- **输入构造与预处理**：
  - 使用 **GROBID** 解析 arXiv PDF（成功率 >99.99%，共 474,341 篇）得到结构化 XML；
  - 用 **MinHash LSH** 快速初筛 Top-100 候选标题，再结合阈值 `0.9` 的 **LCS（最长公共子串）**将无 DOI 的引用文本高精度映射回论文库唯一 ID；
  - 将 40 个扁平 arXiv CS 分类依据学科映射规则映射到层次化 **ACM CCS98** 分类树（如 `cs.CV` $\rightarrow$ `I.2.10, I.4, I.5`）。

### 2.2 整体处理流程（Overall Pipeline）
**SymTax** 采用“快召回 → 图扩充 → 精重排”的三阶段流水线架构：先由 `Prefetcher` 基于双塔句/文档嵌入快速召回初始候选列表 $C_L$；再由 `Enricher` 在引文网络中收集 $C_L$ 各节点的 1 跳出度引用邻居形成扩充列表 $E_L$；最后由 `Reranker` 并行计算查询与候选的“文本相关性嵌入”以及“融合分类体系后的双曲空间分离度”，联合打分输出 Top-K 推荐。

```mermaid
flowchart LR
    A["输入 Query<br/>引用上下文 + 标题 + 摘要 + arXiv分类"] --> B["阶段一: Prefetcher<br/>Paragraph Encoder + Document Encoder<br/>余弦相似度初筛 Top-m (m=100)"]
    B -->|"初始候选 C_L"| C["阶段二: Enricher (仅推理)<br/>提取每个候选的 1-hop 出度邻居 N_o(c_i)<br/>结合引文网络 G 扩充候选"]
    D["有向引文网络 G=(V,E)"] --> C
    C -->|"扩充候选 E_L (ArSyTa 取高频 Top-300)"| E["阶段三a: 文本相关性分支<br/>[CLS]+Query+[SEP]+Candidate 输入 LM<br/>得到文本表征 e_tr"]
    A --> E
    A --> F["阶段三b: 分类融合与双曲投影分支<br/>arXiv+ACM 融合 (Vector / GNN)<br/>FFN h_θ 投影至双曲空间计算分离度 s"]
    C --> F
    E --> G["特征拼接与重排打分<br/>R = σ(g_θ(e_tr ⊙ s))<br/>输出 Top-K 推荐"]
    F --> G
```

1. **阶段一：Prefetcher（预取器）**
   - 直接复用 Gu et al. (2022) 的 `HAtten` 预取模块，包含 `Paragraph Encoder`（词嵌入 + 位置编码 + Transformer 层 + 多头池化，对标题、摘要、引用上下文分别编码）和 `Document Encoder`（结合段落类型嵌入矩阵 `Type Emb. Matrix` 的多头池化 Transformer 层）。
   - 通过查询向量与库中所有文档向量的余弦相似度快速检索出初始候选集合 $C_L = \{c_1, c_2, \dots, c_m\}$（实验中取 $m=100$）。
2. **阶段二：Enricher（基于共生关系的候选扩充器，仅推理阶段启用）**
   - 给定引文图 $G=(V, E)$，对 $C_L$ 中每篇候选论文 $c_i \in V$ 提取其**仅包含出度邻居的自我网络（ego network）** $N_o(c_i) \subset V$（排除入度邻居并去重），生成扩充列表：
     $$E_L = \{c_1, \dots, c_m, N_o(c_1), \dots, N_o(c_m)\} = \{c_1, \dots, c_n\}$$
   - 由于 `ArSyTa` 引文网络极为稠密，作者按频次对扩充列表排序，取频次最高的 Top-300 候选送入重排器。该模块模拟人类“互利共生”（引候选及其参考文献）与“寄生共生”（不引候选但引其参考文献）的真实引文习惯，显著扩大有效候选覆盖率。
3. **阶段三：Reranker（分类融合与双曲重排器）**
   - **文本相关性特征**：将拼接后的 Query 文本与 Candidate 文本送入科学语言模型（如 `SciBERT` 或 `SPECTER`），提取联合文本表示 $e_{tr} \in \mathbb{R}^d$。
   - **分类体系融合（Taxonomy Fusion）**：通过 `Fusion Multiplexer` 切换两种融合策略：
     - *Vector-based fusion*：将 arXiv 类映射到的所有 ACM 类别文本送入 LM，在特征空间取均值作为融合表征；
     - *Graph-based fusion*：将 arXiv 类节点注入 ACM 分类树并建立有向边，用 LM 初始化节点嵌入，通过图神经网络（`GAT` 或 `APPNP`，两者性能一致）聚合后取对应 `cs.{}` 节点向量作为融合表征 $e_q^f, e_c^f \in \mathbb{R}^D$（$D=768$）。
   - **双曲分离度（Hyperbolic Separation）**：使用前馈网络 $h_\theta(\cdot)$ 将 $e_q^f, e_c^f$ 映射至双曲空间（庞加莱球 $\mathcal{B}$，$d=512$），即 $e_q = h_\theta(e_q^f), e_c = h_\theta(e_c^f)$，再利用莫比乌斯加法 $\oplus$ 计算双曲距离（分离度）$s$：
     $$s(e_q, e_c) = 2 \tan^{-1}\!\left(\|(-e_c) \oplus e_q\|\right), \quad a \oplus b := \frac{(1 + 2\langle a, b\rangle + \|b\|^2)a + (1 - \|a\|^2)b}{1 + 2\langle a, b\rangle + \|a\|^2\|b\|^2}$$
   - **融合打分**：将 $s$ 与 $e_{tr}$ 拼接（$e_{tr} \odot s$），通过前馈网络 $g_\theta(\cdot)$ 与 Sigmoid 激活输出推荐概率分数 $R = \sigma(g_\theta(e_{tr} \odot s)) \in (0, 1)$。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **Prefetcher**：预测查询上下文与全库候选论文的余弦相似度，输出初始 Top-$m$ 候选列表。
  - **Reranker**：预测每个 Query-Candidate 对的相关性分数 $R(q, c) \in (0, 1)$，用于对扩充候选集 $E_L$ 精排并输出最终 Top-$K$ 推荐论文列表。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **Prefetcher**：按 Gu et al. (2022) 原方案训练（Appendix A.2 中 `lr=1e-4, weight_decay=1e-5`）。
  - **Reranker**：采用 **Triplet Loss（三元组间隔损失）** 进行端到端优化（公式 5）：
    $$\mathcal{L} = \max\left(R(q, c^-) - R(q, c^+) + m, \; 0\right)$$
    其中间隔超参数 $m = 0.1$；正样本 $c^+$ 为上下文真实引用的论文，负样本 $c^-$ 从候选列表中随机采样得到。
- **推理阶段输出方式（Inference）**：
  - 推理时依次执行 `Prefetcher`（取 Top-100）$\rightarrow$ `Enricher`（扩展 1 跳出度邻居，ArSyTa 上按频次截断 Top-300）$\rightarrow$ `Reranker` 计算 $R(q, c)$ 并按得分降序截取 Top-$K$ 作为最终推荐。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `ACL-200` | 计算语言学（ACL 会议，2009–2015） | 49,356 条上下文 / 19,776 篇论文（LCC=0.035, Deg=3.42） | 采用引用占位符前后 `±200` 字符窗口作为上下文，配对被引用论文；无 arXiv 分类标签 | Train: 30,390 / Val: 9,381 / Test: 9,585 |
| `FullTextPeerRead (FTPR)` | 人工智能（PeerRead 顶会投稿与审稿扩展，2007–2017） | 16,669 条上下文 / 4,837 篇论文（LCC=0.036, Deg=2.84） | 采用引用标记前后 `±200` 字符窗口作为上下文，标注对应被引用论文；无 arXiv 分类标签 | Train: 9,363 / Val: 492 / Test: 6,814 |
| `RefSeer` | 多工程学科（截至 2014） | 3,773,086 条上下文 / 624,957 篇论文（LCC=0.033, Deg=4.46） | 采用引用标记前后 `±200` 字符窗口作为上下文，标注对应被引用论文；无 arXiv 分类标签 | Train: 3,521,582 / Val: 124,911 / Test: 126,593 |
| `arXiv (HAtten)` | 多学科 arXiv（源自 S2ORC，1991–2020） | 3,205,210 条上下文 / 1,661,201 篇论文（LCC=0.027, Deg=3.30） | 采用引用标记前后 `±200` 词窗口作为上下文（被引用论文需存在于 arXiv 库中）；无本文新增分类融合标签 | Train: 2,988,030 / Val: 112,779 / Test: 104,401 |
| `ArSyTa`（本文构建） | 计算机科学 40 个子领域（arXiv，2007.04–2023.01） | **8,279,214** 条上下文 / **474,341** 篇论文（LCC=0.051, Deg=9.98） | 有向图组织：节点含标题、摘要、作者、日期、40 类 arXiv 分类等；边含**引用句及其前后各一句完整上下文**和**章节标题** | Train: 8,030,837 / Val: 124,188 / Test: 124,189 |

> 补充说明：`ArSyTa` 从 170 万+ STEM arXiv 论文中精选 475,170 篇 CS 论文，经 GROBID 成功解析 474,341 篇（>99.99%），相比 `RefSeer` 和 `arXiv(HAtten)` 上下文规模分别扩大 2.2 倍和 2.6 倍，网络平均度（9.98）与局部聚类系数（0.051）均为最高。所有消融与组合定量分析均在 `ArSyTa` 随机采样的 10,000 条样本（seed=12）或全集上进行。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Recall@K` ($K \in \{5, 10, 20, 50\}$) | ↑ | Top-K 推荐列表中包含真实被引用论文的百分比（在所有测试查询上取平均） | 召回覆盖率 |
| `NDCG` (`NDCG@10`) | ↑ | 归一化折损累计增益，考虑推荐列表中正确文献的相对排序位置（对所有测试查询取平均） | 排序质量与位置相关性 |
| `MRR` | ↑ | 平均倒数排名，衡量真实被引用论文在推荐列表中的首个命中排名倒数（对所有测试查询取平均） | 首命中排序精度 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - `BM25`：基于 ElasticSearch 实现的高速经典概率稀疏检索。
  - `SciNCL`：基于引用图邻域对比学习与 kNN 索引的科学文献表征模型。
  - `HAtten`（强 SOTA 基线）：层级注意力文本编码器 + SciBERT 重排器的两阶段局部引文推荐框架。
  - **本文变体**：`SymTax (SpecG)`（`SPECTER` + 图分类融合）与 `SymTax (SciV)`（`SciBERT` + 向量分类融合）。（在无 arXiv 分类标签的数据集上，模型展现出模块化退化适配能力，主要发挥 Prefetcher + Enricher + 文本 Reranker 作用。）
- **关键实验设置**：
  - 硬件环境：NVIDIA DGX A100 GPU 集群，训练仅需约 **5GB 显存**，所有主结果取 3 次运行平均。
  - 优化器：Adam（$\beta_1=0.9, \beta_2=0.999$）；Prefetcher `lr=1e-4, wd=1e-5`；Reranker 微调 LM `lr=1e-5, wd=1e-2`；Triplet Loss `m=0.1`；LM 最大长度 `512`；$D=768, d=512$；Prefetcher 召回 Top-100 送入 Enricher。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 2）**：
  - `SymTax` 在全部 5 个数据集的 6 项指标上均显著超越强基线 `HAtten`：在 `ACL-200`、`FullTextPeerRead`、`RefSeer`、`arXiv(HAtten)` 与 `ArSyTa` 上，`Recall@5` 相对 `HAtten` 分别提升 **26.66%**（0.4186→0.5302）、**23.65%**（0.5027→0.6216）、**39.25%**（0.2672→0.3721）、**19.74%**（0.2426→0.2905）和 **22.56%**（0.1567→0.2178）。
  - 除 `arXiv(HAtten)` 上 `SpecG` 在 R@5/10/50/NDCG/MRR 领先（R@20 由 `SciV` 以 0.5317 微弱领先 0.5308）外，`SciV` 在其余 4 个数据集上全指标最优。`ArSyTa` 因跨多种排版来源且包含最新至 2023 年的多样论文，所有模型绝对分数最低（`SymTax SciV` R@5=0.2178，R@50=0.5029），证明了该新数据集的挑战性。
- **消融实验（Table 3 on ArSyTa）**：
  - 分别移除 **Symbiosis（Enricher）**、**Taxonomy 融合**、以及将 **双曲空间** 替换为欧氏空间，三项操作均导致两个变体（`SciBERT_vector` 与 `SPECTER_graph`）全指标下降：
    - 移除 `Symbiosis` 对高 $K$ 召回率冲击最大（`SciBERT_vector` 的 R@50 从 0.5029 降至 0.3105，R@5 降 21.40%，NDCG 降 24.45%）。
    - 移除 `Taxonomy` 对 `SciBERT_vector` 的 R@5（降 34.94%）与 NDCG（降 27.88%）影响最为剧烈。
    - 改为欧氏距离在两个变体上所有指标均出现下滑（如 `SciBERT_vector` R@5 从 0.2178 降至 0.1905），验证了双曲空间对层级分类特征的建模优势。
- **语言模型与分类融合方式组合分析（Table 4 on 10k ArSyTa）**：
  - **`SciBERT + vector`（0.2097）与 `SPECTER + graph`（0.2025）显著优于交叉组合**（`SciBERT + graph` 仅 0.1589，`SPECTER + vector` 仅 0.1552）。原因在于 `SciBERT` 仅在纯文本上预训练，适合向量均值融合；而 `SPECTER` 本身通过引用图 1 跳邻域对比学习预训练，已内嵌图结构知识，与图融合（GNN）契合度更高。
- **附加信号与定性分析（Appendix A.1 Table 6 & Section 6.3 Table 5）**：
  - **章节标题作为特征反而引入噪声**：将 section heading 拼接到重排器输入后，`SciBERT_vector` 各项指标显著下跌（R@5 从 0.2097 降至 0.1556），`SPECTER_graph` 基本持平，说明前后整句构成的引用上下文语义已足够充分。
  - **局限性（Section 9）**：目前仅支持离线模式运行，未来计划扩展为在线实时推荐并融入更多人类引文行为信号。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为“细粒度（局部）引文推荐方法、学术知识结构融合与评测数据集构造”相关章节的核心方法与对比基线（与 `2026_WWW_CiteRAG` 的纯 LLM+RAG 路线形成鲜明互补）。
- **可借鉴之处**：
  1. **引文图 1 跳出度扩充（Enricher）**：不训练复杂庞大的全图 GNN（避免如 BERT-GCN 难以扩展到百万样本的缺陷），仅在推理阶段通过廉价的引文图 1 跳出度邻居扩展候选池，既大幅抬升召回上限（Recall@50 提升极显著），又保持训练显存仅 ~5GB。
  2. **扁平分类向树状分类融合 + 双曲空间度量**：将扁平标签（arXiv）映射到层次树（ACM CCS）并在双曲流形计算分离度的思路，可直接迁移到任何具有层次本体（Ontology/Taxonomy）的检索重排任务中。
  3. **高质量上下文抽取工程范式**：`GROBID + MinHash LSH + LCS(0.9)` 的 PDF 解析与无 DOI 引文对齐流水线，以及“引用句前后各一句”替代机械 `±200` 字符窗口的做法，对自建学术语料库极具工程参考价值。
- **批判性思考与可改进点**：
  1. **出度扩充对“新论文/冷启动论文”与“时间泄露”的潜在约束**：`Enricher` 依赖候选文章的出度引用关系且假设引文图已知；当真实写作场景面临刚发表不久、尚未被现有核心候选引用的最新论文（或引用了跨学科冷门文章）时，1 跳出度扩充可能无法覆盖。此外，高频度筛选（Top-300）可能偏好高被引热门论文而抑制长尾新颖文献。
  2. **与 LLM 时代生成式/RAG 引文预测的结合潜力**：本文主要停留在判别式编码器（SciBERT/SPECTER，max_len=512）重排层面；若将 SymTax 的 `Enricher`（引文网络共生扩充）和双曲分类先验融入像 `CiteRAG` 那样的 LLM RAG 检索/重排阶段，有望进一步解决大模型在学术写作中的“近因偏置”与“领域跨度偏差”问题。
