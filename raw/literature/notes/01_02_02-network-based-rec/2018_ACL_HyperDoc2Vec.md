# hyperdoc2vec: Distributed Representations of Hypertext Documents

> **中文译名**：hyperdoc2vec：超文本文档的分布式表示学习
> **作者与机构**：Jialong Han, Yan Song, Shuming Shi, Haisong Zhang（Tencent AI Lab）；Wayne Xin Zhao（中国人民大学信息学院 / School of Information, Renmin University of China）
> **发表会议 / 年份**：ACL 2018（Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics, Long Papers, pp. 2384–2394）
> **研究标签**：`Hypertext Document Embedding` `Context-Aware Citation Recommendation` `Document Classification` `IN/OUT Dual Embeddings` `Retrofitting`
> **代码 / 项目主页**：文中未提供官方源码仓库链接（基于 Gensim 实现；文中提供了 ParsCit、DeepWalk 及公开数据集链接）
> **一句话总结（TL;DR）**：针对传统 word2vec/doc2vec 将超文本文档降维成纯文本处理时造成的信息损失，本文提出评估超文档嵌入的四项核心准则，并设计通用嵌入模型 hyperdoc2vec，为每篇文档同时学习“作为引用源（IN）”与“作为被引目标（OUT）”两个向量，通过 pv-dm 内容预训练 + 引文三元组负采样微调，在 DBLP/ACL/NIPS 的论文分类与局部上下文引文推荐任务上全面超越 w2v、d2v 变体及 NPM 基线。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 现实中的网页、维基百科条目与学术论文均属于**超文本文档（Hypertext Documents / Hyper-docs）**：文档内部不仅包含普通词语，还嵌入了指向其他文档的超链接或引文标记（如 `[1]`、`(Papineni et al., 2002)`）。
- 分布式表示学习（word2vec、doc2vec）在普通纯文本文档上效果显著，但将超文档用于下游任务（如论文分类、**基于局部上下文的引文推荐**）时，现有做法主要分为两类：（1）直接将超文档降级（downcast）为纯文本后套用 `w2v`/`d2v`；（2）针对单一特定任务设计复杂专用模型（如 NPM 等），通用性不足。

### 1.2 动机与现有方法局限（Motivation & Gap）
本文系统总结了理想超文档嵌入模型应满足的 **4 项准则（Four Criteria）**，并指出传统降级方法无一能够同时满足：
1. **Content aware（内容感知）**：文档表示应由自身正文内容决定；
2. **Context aware（上下文感知）**：被引目标文档表示应吸收他人引用它时周围的上下文词（例如他人引用 *Papineni et al., 2002* 时常伴随 `"BLEU"`）；
3. **Newcomer friendly（新文档友好）**：刚发表、尚未被任何论文引用过的“新文档（newcomers）”也必须能获得高质量嵌入；
4. **Context intent aware（上下文意图感知，针对词向量）**：引文周围的意图词（如 `"evaluate ... by"`）应同时受源文档与目标文档影响，以捕获引用目的/功能（如使用工具、对比方法等）。

- **痛点 1（`w2v` Citation-as-word 转换的缺陷）**：将引文 ID 当作特殊词送入 word2vec，丢弃了源文档自身正文与源文档 ID 的关联（**不满足内容感知**），且从未被引用的新论文根本不会作为“词”出现在语料中（**对新文档极不友好**）。
- **痛点 2（`d2v-nc` 直接去引文的缺陷）**：删掉所有引文标记后跑 doc2vec，完全丢失引用上下文信息（**不满足上下文感知**）。
- **痛点 3（`d2v-cac` Context-as-content 转换的缺陷）**：即使把指向 $d_t$ 的所有引文上下文复制到 $d_t$ 正文中再跑 doc2vec，与 `w2v` 一样，两者都将完整引文三元组 $\langle d_s, C, d_t \rangle$ 降级为 $\langle C, d_t \rangle$，丢失了源文档 $d_s$ 的背景约束，导致意图词（如 `"evaluate"`、`"by"`）被迫去死记目标论文，**无法捕获引用意图**。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：给定超文档语料 $\{H_d\}_{d \in D}$（每篇文档是词表 $W$ 与文档 ID 集合 $D$ 混合的序列，包含若干引文三元组 $\langle d_s, C, d_t \rangle$），同时学习任务无关的文档嵌入矩阵 $\mathbf{D} \in \mathbb{R}^{k \times |D|}$ 与词嵌入矩阵 $\mathbf{W} \in \mathbb{R}^{k \times |W|}$，使之全面满足上述 4 项准则并赋能论文分类与上下文引文推荐。
- **主要贡献**：
  1. **形式化提出超文档嵌入的 4 项评估准则**：Content aware、Context aware、Newcomer friendly、Context intent aware，并系统剖析了现有降级方案的信息损失。
  2. **提出通用超文档嵌入模型 `hyperdoc2vec`（`h-d2v`）**：为每篇文档学习 IN（源文档角色）与 OUT（目标文档角色）双向量，直接建模完整引文三元组 $\langle d_s, C, d_t \rangle$，无需降级超链接。
  3. **在 3 个全文学术数据集（NIPS/ACL/DBLP）上开展系统对比与控制变量实验**：在论文分类、局部上下文引文推荐以及引用功能分类上全面验证了 4 项准则的有效性。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：
  - **超文档语料 $\{H_d\}_{d \in D}$**：每篇学术论文的**全文（Full Text）**经过解析后表示为词与全局文档 ID 交替出现的符号序列（来自 $W \cup D$）。
  - **引文三元组集合 $\mathcal{C} = \{\langle d_s, C, d_t \rangle\}$**：由源论文 ID $d_s \in D$、目标被引论文 ID $d_t \in D$ 以及引文标记前后的**局部上下文词集合** $C \subseteq W$ 构成。
- **输入构造与预处理**：
  - 使用开源工具 **ParsCit** 解析论文全文中的正文引文标记与参考文献列表；将指向同一数据集内论文的引文（如 `[1]` 或 `(Author et al., 2018)`）统一替换为全局文档 ID；
  - 连续多篇引文（如 `[1, 2]`）视作同一上下文位置上的多个真实标签；
  - 参照 He et al. (2010)，截取每个引文标记**前 50 个词 + 后 50 个词**（半窗长 50）作为引文上下文 $C$。

### 2.2 整体处理流程（Overall Pipeline）
`hyperdoc2vec` 为每篇文档维护两套向量——源角色 IN 向量 $\mathbf{d}^I \in \mathbb{R}^k$ 和目标角色 OUT 向量 $\mathbf{d}^O \in \mathbb{R}^k$（同时维护词的 $\mathbf{W}^I, \mathbf{W}^O$）。训练采用高效的**两阶段预训练-微调（Retrofitting）框架**：先用 `pv-dm` 在全文内容上预训练文档与词向量，再以引文三元组 $\langle d_s, C, d_t \rangle$ 为样本，平均源文档与上下文词的 IN 向量去预测目标文档的 OUT 向量；推理时按任务选用文档向量或执行 **IN-for-OUT（I4O）** 点积检索。

```mermaid
flowchart LR
    A["输入: 论文全文语料 + ParsCit 解析的引文三元组 <d_s, C, d_t>"] --> B["阶段1: pv-dm 内容预训练 (5 epochs)"]
    B --> C["初始化内容感知参数 D^I, W^I, W^O"]
    C --> D["阶段2: 引文建模微调 / Retrofitting (100 epochs)"]
    subgraph D ["hyperdoc2vec 引文预测架构 (Fig. 2)"]
        D1["平均源文档 d_s^I 与上下文词 w^I (Eq.2) -> x"] --> D2["多分类 Softmax / 1000 负采样预测目标文档 d_t^O (Eq.3-4)"]
    end
    D --> E["输出四套嵌入: D^I, D^O, W^I, W^O"]
    E --> F1["下游任务1 (论文分类): d^I 或 [d^I; d^O] (+DeepWalk) -> RBF SVM"]
    E --> F2["下游任务2 (局部引文推荐): 平均上下文词 w^I 点积匹配候选 d^O (I4O)"]
```

1. **阶段一：基于 `pv-dm` 的内容预训练（Content Pre-training）**
   - 直接在论文正文词序列上运行 5 轮标准的 `pv-dm`（Distributed Memory 段落向量模型，半窗长 50），利用当前文档 IN 向量与上下文词 IN 向量平均去预测中心词的 OUT 向量。
   - 这一步让所有文档（包括从未被引用过的**新文档**）的 $\mathbf{d}^I$ 充分吸收自身正文内容，满足**内容感知**与**新文档友好**。
2. **阶段二：基于引文三元组的 Retrofitting 微调（Citation Modeling, Eq. 1–4）**
   - 在阶段一初始化参数基础上，遍历所有引文三元组 $\langle d_s, C, d_t \rangle \in \mathcal{C}$，将源文档 IN 向量 $\mathbf{d}_s^I$ 与上下文词 IN 向量求均值得到联合上下文表示 $\mathbf{x}$（Eq. 2）：
     $$\mathbf{x} = \frac{1}{1 + |C|}\left(\mathbf{d}_s^I + \sum_{w \in C} \mathbf{w}^I\right)$$
   - 用 $\mathbf{x}$ 作为输入，在所有目标文档的 OUT 向量 $\mathbf{D}^O$ 上构建多分类器预测目标文档 $d_t$（Eq. 3）：
     $$P(d_t \mid d_s, C) = \frac{\exp(\mathbf{x}^\top \mathbf{d}_t^O)}{\sum_{d \in D} \exp(\mathbf{x}^\top \mathbf{d}^O)}$$
   - 借助该架构：目标文档 $\mathbf{d}_t^O$ 受引用上下文词更新（**上下文感知**）；源文档 $\mathbf{d}_s^I$ 作为背景使意图词 $\mathbf{w}^I$（如 `"evaluate by"`）学会区分引用功能（**上下文意图感知**）；在大负采样数（$n=1000$）下，未被引用过的新文档的 $\mathbf{d}^O$ 也能作为负例获得更新。
3. **阶段三：下游任务推理**
   - **论文分类**：取文档向量 $\mathbf{d}^I$ 或拼接 $[\mathbf{d}^I; \mathbf{d}^O]$（可选再拼接 DeepWalk 向量）训练 RBF 核 SVM。
   - **局部上下文引文推荐**：采用 **IN-for-OUT（I4O）** 策略——将待预测引文位置前后各 50 个上下文词的 **IN 向量**求平均，与所有历史候选论文的 **OUT 向量**做**点积**打分并排序（因为 IN-OUT 相似度刻画共现/适配关系，而 IN-IN 仅刻画同类词替换关系）。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **表示学习阶段**：学习 4 个 $k$ 维（默认 $k=100$）嵌入矩阵 $\mathbf{D}^I, \mathbf{D}^O \in \mathbb{R}^{k \times |D|}$ 与 $\mathbf{W}^I, \mathbf{W}^O \in \mathbb{R}^{k \times |W|}$；引文建模时预测给定源文档 $d_s$ 与引文上下文 $C$ 下被引用目标文档 $d_t$ 的条件概率 $P(d_t \mid d_s, C)$。
  - **下游任务**：（1）论文学科多分类（10 类）；（2）给定局部引文上下文预测 Top-10 应引用的参考文献列表。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 阶段一：`pv-dm` 标准语言模型对数似然目标（5 epochs）。
  - 阶段二：最大化全部引文三元组的平均对数概率（Eq. 1），实际训练中用**负采样目标（Negative Sampling, Eq. 4）**替代全量 Softmax：
    $$\mathcal{J}_{\text{NS}} = \log \sigma(\mathbf{x}^\top \mathbf{d}_t^O) + \sum_{i=1}^{n} \mathbb{E}_{d_i \sim P_N(d)} \log \sigma(-\mathbf{x}^\top \mathbf{d}_i^O)$$
    其中负采样数 $n = 1000$，噪声分布 $P_N(d)$ 采用文档集合 $D$ 上的**均匀分布**（沿用 Huang et al., 2015b），训练 100 epochs。
- **推理阶段输出方式（Inference）**：
  - 引文推荐时计算查询上下文词均值 IN 向量与全体训练候选论文 OUT 向量的点积得分，按降序返回 **Top-10** 候选论文；论文分类时输入 SVM 输出类别预测。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（文档数 / 引文数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `NIPS` | 机器学习 / NIPS 论文全文集（小规模） | 1,740 篇论文、601 条引文 | 论文全文经 ParsCit 解析替换文内引文为全局 ID；每条引文取前后各 50 词作为上下文，指向数据集内论文的真实引文为标签 | 按年份划分：Train（≤1998）1,590 篇 / 512 引文；Test（1999）150 篇 / 89 引文；验证集未单独划分 |
| `ACL Anthology` | 计算语言学 / AAN 2013 版全文集（中规模） | 20,408 篇论文、108,729 条引文 | 同上，完整正文 + 前后各 50 词局部引文上下文 | 按年份划分：Train（≤2012）18,845 篇 / 91,792 引文；Test（2013）1,563 篇 / 16,937 引文；验证集未单独划分 |
| `DBLP` | 计算机科学 / CiteSeer 全文与 DBLP ID 取交集（大规模） | 649,114 篇论文、2,874,303 条引文 | 同上，包含 64.9 万篇全文及 287 万条局部引文上下文 | 按年份划分：Train（≤2009）593,378 篇 / 2,565,625 引文；Test（≥2010）55,736 篇 / 308,678 引文；验证集未单独划分 |
| 辅助标签集：`Cora ∩ DBLP` & `Teufel (2006)` | CS 学科分类 / 引用功能分类 | Cora 交集 **5,975** 篇（10 个一级学科，其中 2,052 篇至少有 1 次被引）；Teufel 标注 **2,824** 条（+后续 1,075 条）引文上下文（12 类引用功能） | Cora 用于论文分类评测；Teufel 用于评估上下文意图感知（引用功能分类） | 论文分类采用 5 折交叉验证；引用功能分类采用 10 折交叉验证 |

> 补充说明：所有三个主数据集均含**论文全文**（区别于仅含标题/摘要的全局引文推荐数据集），支持局部上下文（Context-Aware）引文推荐评测。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Macro-F1` / `Micro-F1` | ↑ | 多类分类任务中按类别宏平均与按样本微平均的 $F_1$ 分数（用于 DBLP 论文分类与 Teufel 引用功能分类） | 节点/上下文表征分类质量 |
| `Recall@10` | ↑ | 局部引文上下文真实被引论文出现在 Top-10 推荐列表中的比例 | Top-10 召回能力 |
| `MAP@10` | ↑ | Top-10 推荐列表上的平均精确率均值（Mean Average Precision） | Top-10 整体排序精确度 |
| `MRR@10` | ↑ | Top-10 中首个命中真实参考文献的倒数排名均值 | 首位命中排序质量 |
| `nDCG@10` | ↑ | Top-10 归一化折损累计增益（Normalized Discounted Cumulative Gain） | 综合位置加权排序质量 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - `w2v`（citation-as-word，基于 CBOW，测试 `I4I` 与 `I4O` 两种打分，分类时对比 `I` 与 `I+O`）；
  - `d2v-nc`（移除所有引文后训练 `pv-dbow`，推荐时先推断上下文向量再与文档 IN 向量算余弦相似度）；
  - `d2v-cac`（context-as-content，将指向 $d_t$ 的所有引文上下文复制到 $d_t$ 后训练 `pv-dbow`）；
  - `DeepWalk`（仅用于论文分类对比及特征拼接，在 DBLP 引用网络上训练）；
  - `NPM`（Huang et al., AAAI 2015，首个基于嵌入的局部上下文引文推荐神经概率模型，复现设负采样 100、100 epochs）；
  - 自身消融：`h-d2v (random init, I4O)`（去掉 `pv-dm` 内容预训练，随机初始化）。
- **关键实验设置**：
  - 统一基于 Gensim 实现，嵌入维度默认 $k = 100$（Fig. 3 在 DBLP 上额外测试了 $k \in [100, 500]$ 及 `w2v` 到 1000），半窗长 50；
  - `w2v`、`d2v` 与 `h-d2v` 第一阶段 `pv-dm` 均跑 5 epochs；`h-d2v` 第二阶段引文微调跑 100 epochs、负采样 $n = 1000$；其余 Gensim 参数默认。硬件环境与运行耗时文中未明确说明。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **任务一：DBLP 论文分类（Table 4 & Table 5）**：
  - 不拼 DeepWalk 时，`h-d2v (I+O)` 取得最高分（Macro-F1 **72.89**、Micro-F1 **78.99**），高于 `d2v-cac`（71.83 / 78.09）、`d2v-nc`（70.62 / 77.86）与 `DeepWalk`（61.67 / 69.89），而 `w2v (I)` 极差（10.83 / 41.84）。
  - 拼接 DeepWalk 后，`h-d2v (I)` 达到最优（Macro-F1 **73.96**、Micro-F1 **79.93**）。
  - 控制变量剔除无被引新文档后（Table 5，仅留 2,052 篇），`w2v` 分数明显回升但仍远低于内容感知方法，解耦验证了**内容感知**与**新文档友好**两项准则的独立贡献。
- **任务二：Top-10 局部上下文引文推荐（Table 6 & Fig. 3）**：
  - **ACL Anthology（$k=100$）**：`h-d2v (pv-dm retrofitting, I4O)` 全面碾压所有基线——Rec@10=**31.93**、MAP=**17.33**、MRR=**17.34**、nDCG=**20.76**（最强基线 `d2v-cac` 为 28.01 / 11.82 / 11.84 / 15.59；`NPM` 仅 12.86 / 5.98 / 5.98 / 7.59）。
  - **DBLP（$k=100$）**：`h-d2v` 取得 Rec@10=**21.32**、MAP=**10.83**、MRR=**10.88**、nDCG=**13.14**（显著超越 `d2v-cac` 的 15.67 / 7.34 / 7.36 / 9.16 与 `w2v (I4O)` 的 13.26 / 7.29 / 7.33 / 8.58）。当维度增至 $k=400$ 时，`h-d2v` 在 DBLP 上 Rec@10 飙升至 **30.37%**（而 `w2v` 即使拉到 $k=1000$ 也仅达 26.63%）。
  - **NIPS（小数据集）**：`h-d2v` 在 Rec@10（**15.73**）与 nDCG（**8.80**）最高（MAP/MRR 6.68 略低于 `w2v (I4O)` 的 6.97，原因在于 NIPS 仅 512 条训练引文，过于稀疏）。
- **消融与四准则验证**：
  - **内容预训练的作用**：去掉 `pv-dm` 改用随机初始化（`h-d2v random init`），NIPS 上 Rec@10 暴跌（15.73 $\to$ 3.93），DBLP 上从 21.32 降至 17.22。
  - **I4O vs. I4I**：`w2v (I4O)` 远超 `w2v (I4I)`（DBLP Rec@10：13.26 vs. 3.01），印证了上下文词 IN 向量与被引论文 OUT 向量的跨空间适配性。
  - **新文档友好性（Table 7，DBLP 63,342 条含新文档真实标签的测试上下文）**：新文档友好方法（`d2v-cac` 8.16、`d2v-nc` 6.48、`h-d2v` 6.41）大幅领先 `w2v`（3.64）与 `NPM`（1.37）。
  - **上下文意图感知（Fig. 4–5 & Table 9）**：在 Teufel 12 类引用功能分类上，`h-d2v` 词向量取得嵌入类最高分（Macro-F1 **54.37**、Micro-F1 **75.39**），逼近手工特征 EMNLP'06 基线（57.00 / 77.00），大幅超越 `w2v`（44.86）与 `d2v-cac`（24.19）；案例分析（Table 9）显示只有 `h-d2v` 识别出 `"evaluate ... by"` 的工具引用意图，在 Top-5 内同时命中 BLEU 与 Moses 两篇正确引文。
- **局限性**：
  - 词与上下文表征采用词袋平均（无词序与深层上下文语义建模）；且训练好的 `OUT` 向量依赖文档 ID 查表，对于训练期之后新加入候选库且从未参与负采样的全新候选论文，仍需增量更新或结合内容映射。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - **第二章相关工作（局部上下文引文推荐 / 浅层神经嵌入代表作）**：与前面读的 **ClusCite（全局异质图聚类）**、**GAN-HBNR（全局异质图对抗嵌入）**、**HGT（现代异质图 Transformer）** 形成鲜明互补——`hyperdoc2vec` 是**局部上下文引文推荐（Local / Context-Aware Citation Recommendation）**方向的经典里程碑工作，直接对应你毕业论文里的 `FullTextPeerRead` 和 `ACL-200` 这类包含正文引文上下文的数据集！
- **可借鉴之处**：
  1. **IN / OUT 双角色解耦思想**：明确区分一篇论文“作为引用者（Source / Query）”和“作为被引用者（Target / Candidate）”两种不对称角色（即 **I4O** 匹配）。这一洞察在现代双塔检索器（Bi-Encoder / Asymmetric Retrieval）中依然完全成立：引文上下文（Query 塔）和候选论文（Document 塔）应当采用非对称编码或双角色空间，而不是简单求对称语义相似。
  2. **四项准则作为论文 Motivation / 评测框架**：Content aware、Context aware、Newcomer friendly（冷启动）、Context intent aware（引用意图）这四个维度极其清晰，非常适合借来组织你毕业论文引言的痛点分析或实验部分的细分场景评测（例如单独切出“零被引新论文子集”测冷启动、按“引用功能/意图”做分桶分析）。
  3. **引文数据预处理标准**：使用前后各 50 词作为局部引文上下文窗口、将 `[1, 2]` 连续多引文拆分为同位置多正例的做法，是局部引文推荐领域的经典范式。
- **批判性思考与可改进点**：
  1. **静态词袋平均 vs. 预训练语言模型**：`hyperdoc2vec` 仅用静态词向量平均表示 100 词的引文上下文（Eq. 2），忽略词序与句法结构；替换为 SciBERT / SPECTER / DeBERTa 等上下文编码器，能更精准地区分引用意图（如否定/对比/使用工具）。
  2. **缺乏显式图拓扑与多跳高阶关系**：`hyperdoc2vec` 虽然建模了一阶直接引用三元组 $\langle d_s, C, d_t \rangle$，但在论文分类实验中拼接 DeepWalk 仍能涨点，说明它未能捕获共引（Co-citation）、文献耦合及作者/会议等异质高阶结构——将其“局部引文上下文 + 双角色建模”与 **HGT** 这类异质图神经网络结合，正是一个极具价值的毕业论文创新切入点。
  3. **局部推理时丢弃了源文档信息**：注意 Sec. 5.3 中 `h-d2v` 在局部引文推荐推理时仅平均了上下文词的 IN 向量（未融入测试手稿自身的全局内容向量），如果同时融合测试手稿的全局标题/摘要表示（类似全球+局部联合建模），有望进一步抑制局部上下文歧义。
