# CiteBART: Learning to Generate Citations for Local Citation Recommendation

> **中文译名**：CiteBART：通过生成式预训练学习面向局部引文推荐的引文生成
> **作者与机构**：Ege Yiğit Çelik, Selma Tekir (Department of Computer Engineering, Izmir Institute of Technology)
> **发表会议 / 年份**：EMNLP 2025 (Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pp. 1703–1719, Nov 4–9, 2025)
> **研究标签**：`Local Citation Recommendation` `Generative Pre-training` `BART` `Hallucination Analysis` `End-to-End`
> **PDF 原文备份**：[2025_EMNLP_CiteBART.pdf](../llm-based-rec-pdf/2025_EMNLP_CiteBART.pdf)
> **代码 / 项目主页**：https://github.com/eyclk/CiteBART （另含 Google Drive 数据集与预训练模型权重链接）
> **一句话总结（TL;DR）**：打破传统局部引文推荐“预取+重排”及依赖候选文献元数据的两阶段范式，本文提出端到端生成式框架 **CiteBART**，通过对 `BART-base` 进行掩码“作者-年份”引文词元的持续预训练（并在 Global 版本中拼接引用论文标题与摘要），在无需目标论文标题摘要的情况下在大规模基准 `ACL-200`、`Refseer` 与 `Arxiv` 上刷新 SOTA，并构建了系统的引文幻觉分类与评估指标体系（Top-3 宏观幻觉率约 4%）。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 引文预测（Citation Prediction）通常分为两步：第一步确定句子中何处需要插入引用，第二步是在给定包含引用占位符的局部文本上下文（Local Textual Context）后，推荐最适合该位置的先驱文献——即**局部引文推荐（Local Citation Recommendation, LCR）**。
- 近年来，LCR 领域的主流方案（如 `DualEnh`、`HAtten`、`SymTax`）普遍采用“先从海量文献库中快速预取（Pre-fetching）候选集合，再结合候选论文标题/摘要进行精排（Re-ranking）”的两阶段流水线。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（强依赖目标文献元数据与两阶段复杂度）**：现有两阶段方法高度依赖预取索引以及候选（被引用）论文的标题和摘要；同时，通用大语言模型（LLM）在 LCR 上受限于候选池规模巨大（哪怕最小的数据集也有 2,043 个唯一引用，RefSeer/ArXiv 超过 35 万个），将候选元数据全部塞入 Prompt 会突破上下文长度上限，逐个打分又极其缓慢且常失效。
- **痛点 2（纯编码器模型难以直接生成结构化引文）**：如 RoBERTa 等仅采用 Encoder 的 MLM 模型无法直接把多词元的“作者-年份”括号引文（如 `Yao and Zweig, 2015`）作为一个整体纳入词表进行自回归生成，而 Encoder-Decoder 模型（如 BART）具备将连续 $k$ 个词元掩码为单个 `<mask>` 并自回归生成多词元序列的能力。
- **痛点 3（缺乏局部与引用论文全局语义的端到端联合训练，及幻觉定量分析缺失）**：仅靠局部上下文往往信号不足，而生成式引文模型必然面临幻觉问题，但此前研究尚未建立针对局部引文推荐的幻觉分类体系与统计量化基准。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：在**完全不使用目标（被引用）论文标题、摘要或外部预取重排器**的前提下，如何通过端到端生成式持续预训练，仅根据局部引用上下文（`CiteBART-Base`）或联合引用论文自身的标题与摘要（`CiteBART-Global`），直接生成准确的括号“作者-年份”引文列表？
- **主要贡献**：
  1. **端到端生成式 LCR 范式（CiteBART）**：提出面向引文的自定义掩码持续预训练策略，将括号“作者-年份”引文替换为 `<mask>` 并由 `BART-base` 直接生成重建。
  2. **全局信号增强机制（CiteBART-Global）**：受 `REALM` 启发，在局部上下文后拼接引用论文自身的标题与摘要（以 `</s>` 分隔），使梯度反向传播贯穿全局信息，在大规模基准（`ACL-200`、`Refseer`、`Arxiv`）上取得 SOTA（在较小规模的 `PeerRead` 上也取得最高 MRR）。
  3. **跨数据集泛化与 LLM 局限实证**：定性分析验证了模型跨语料迁移能力，并对比实验揭示通用 LLM（如 `Llama-2-70b-chat` 与 BM25+LLM）在候选选择与幻觉控制上的显著瓶颈。
  4. **引文幻觉分类体系与指标（MaHR 细分）**：提出涵盖 5 类错误形态的引文幻觉分类法与扩展指标（`MaHR-partial`、`top-k-match-MaHR`、`exact-match-MaHR`），证实模型在 Top-3 幻觉率仅约 4%，且命中真实引文时伴随幻觉显著下降。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：纯文本序列（采用 `BART-base` 分词器编码为 Token 序列），不依赖图结构或候选论文元数据。
- **两种输入变体（Table 1 & Figure 1）**：
  - **`CiteBART-Base`**：仅包含局部引用上下文，且目标引文位置被单个 `<mask>` 占位符替代（如 `... reported results <mask> . Unlike prior work ...`）。
  - **`CiteBART-Global`**：在带 `<mask>` 的局部上下文后，使用 BART 预训练词表中的分隔符 `</s>` 依次拼接**当前引用论文（Citing Paper）的标题与摘要**：
    $$\text{Input}_{\text{Global}} = \text{Local Context (with } \texttt{<mask>} \text{)} \;\texttt{</s>}\; \text{Citing Title} \;\texttt{</s>}\; \text{Citing Abstract}$$
- **输入构造与预处理（Section 3.2 & Appendix A）**：
  - 将原数据集中的 `TARGETCIT` 占位符统一替换为 `<mask>`，并移除上下文中的所有非目标引用干扰标记；
  - 清洗 `ACL-200`（剔除 403 条）和 `RefSeer`（剔除 39,577 条）中作者重音符号不一致、双作者顺序颠倒、空作者或错误引文；
  - **Token 长度截断与对齐（Table 9）**：确保 `<mask>` 处于分词后的序列中部。`Base` 模式按数据集设置最大长度（ACL-200 / PeerRead `400`，Refseer `200`，Arxiv `300`）；`Global` 模式统一总长限制为 `350` tokens，其中局部上下文限 `100` tokens（保证 `<mask>` 左右各有 `50` tokens），摘要限 `200` tokens。

### 2.2 整体处理流程（Overall Pipeline）
**CiteBART** 完全省去传统的“预取 + 重排”两阶段管线，基于标准的 `BART-base`（Encoder-Decoder 架构）执行两阶段操作：在预训练阶段，编码器接收掩盖了括号引文标记的文本（可选附带引用论文的标题和摘要），解码器通过自回归去噪重建包含真实“作者-年份”引文的完整文本；在推理阶段，模型直接面向 `<mask>` 位置利用分组束搜索（Grouped Beam Search）生成多样化的括号“作者-年份”候选引文排序列表。

```mermaid
flowchart LR
    A["原始语料预处理<br/>TARGETCIT → &lt;mask&gt;<br/>清理非目标引用与作者冲突"] --> B{"输入构造模式"}
    B -->|"Base 模式"| C["仅局部上下文<br/>(200~400 tokens)"]
    B -->|"Global 模式"| D["局部上下文(100) + &lt;/s&gt;<br/>+ 引用论文标题 + &lt;/s&gt; + 摘要(200)"]
    C --> E["BART-base 持续预训练<br/>Encoder 编码上下文<br/>Decoder 重建含真实引文的原文"]
    D --> E
    E -->|"Cross-Entropy 重建损失"| E
    E --> F["推理阶段 (Grouped Beam Search)<br/>beams=20, diversity_penalty=1.5<br/>max_tokens=25"]
    F --> G["输出 Top-K 括号引文列表<br/>(如 Yao and Zweig, 2015)"]
```

1. **阶段一：数据清洗与引用掩码构造**
   - 把括号格式（parenthetical author-date style）的真实引文跨度（包含多个词元）统一替换为单个 `<mask>` 词元，同时清理影响一致性的非目标引用与噪声条目。
2. **阶段二：基于 BART 的引文持续预训练（Continual Pre-training）**
   - 直接沿用标准 `BART-base` 模型结构（未改动网络结构），利用 BART 独有的跨度掩码（Span Masking，原 BART 中文本填充跨度服从 $\lambda=3$ 泊松分布）特性，使单个 `<mask>` 对应多词元的作者-年份序列；在 `Global` 模式下，拼接的引用论文标题和摘要使得反向传播能够在参数空间中将局部语境、文章全局主题与整个训练语料库的引文池建立关联。
3. **阶段三：分组束搜索生成与引文推荐（Inference）**
   - 测试时输入结构与预训练一致（含 `<mask>` 及可选的引用论文标题/摘要），解码器生成不超过 25 个 token 的候选引文序列，通过分组束搜索（Grouped Beam Search）产出一组多样化的 Top-$k$（如 Top-10）推荐结果。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **预训练阶段**：解码器输出**完整的原始文本序列**，还原出输入中被 `<mask>` 掩盖的括号“作者-年份”引文词元序列（如 `Kingma and Ba, 2014`、`Yao and Zweig, 2015`）。
  - **推理阶段**：针对测试文本中的 `<mask>` 占位符，直接输出排名前 $k$（如 Top-10）的括号“作者-年份”引文字符串列表（Figure 1 下半部分）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - 采用标准 BART 去噪自编码的**序列重建交叉熵损失（Cross-Entropy Loss）**（Section 3.1：*"optimizes a reconstruction loss, the cross-entropy between the original document and the decoder's outputs"*），未引入额外对比损失或排序损失。
- **推理阶段输出方式（Inference）**：
  - 使用 **Grouped Beam Search**：设置束宽 `beams = 20`，多样性惩罚 `diversity penalty = 1.5`，最大生成长度 `max_new_tokens = 25`（因为正常“作者-年份”引文长度不超过 25 tokens），以在保证准确性的同时生成多样化的 Top-10 候选引文。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

论文基于 4 个经典 LCR 基准进行清洗与 80%/20% 划分（Table 2 为原基准统计，Table 3 为本文预处理后的实际训练/测试集）：

| 数据集名称 | 领域 / 来源 | 原始规模（Table 2） | 预处理后规模（Table 3） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（本文实际 Train / Test） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ACL-200` | 计算语言学 / NLP（ACL 论文，2009–2015） | Train 30,390 / Val 9,381 / Test 9,585（19,776 篇论文） | **63,365** 条上下文（移除 403 条），**5,266** 个唯一引用 | 上下文以字符窗口截取（含 `<mask>` 在中部），Global 版附带引用论文标题与摘要；标注为单个括号“作者-年份”目标引文 | Train: **50,692** / Test: **12,673** |
| `PeerRead` (`FullTextPeerRead`) | AI 顶会论文与审稿（2007–2017） | Train 9,363 / Val 492 / Test 6,184（4,837 篇论文） | **16,669** 条上下文（移除 0），**2,043** 个唯一引用 | 同上（局部上下文含 `<mask>` + Global 版附带引用论文标题与摘要），标注为单个目标引文 | Train: **13,335** / Test: **3,334** |
| `Refseer` | 多工程学科（-2014） | Train 3,521,582 / Val 124,911 / Test 126,593（624,957 篇论文） | **3,739,189** 条上下文（移除 39,577 条），**351,896** 个唯一引用 | 同上（局部上下文含 `<mask>` + Global 版附带引用论文标题与摘要），标注为单个目标引文 | Train: **2,991,351** / Test: **747,838** |
| `Arxiv` | 多学科 arXiv（1991–2020） | Train 2,988,030 / Val 112,779 / Test 104,401（1,661,201 篇论文） | **3,205,210** 条上下文（移除 0），**368,284** 个唯一引用 | 同上（局部上下文含 `<mask>` + Global 版附带引用论文标题与摘要），标注为单个目标引文 | Train: **2,564,168** / Test: **641,042** |

> 补充说明：原始基准均在每条上下文正中间仅标注 1 个真实目标引用（`TARGETCIT`），非目标引文均被移除；由于存在字符级窗口截断，上下文首尾可能存在不完整单词。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Recall@10` (`R@10`) | ↑ | Top-10 生成引文中命中真实目标引文的比例（因每条上下文只有 1 个目标，等价于 Top-10 命中率） | 推荐召回率 |
| `MRR` ($k=10$) | ↑ | $\frac{1}{U}\sum_{u=1}^U \frac{1}{\text{rank}_i}$，衡量真实引文在 Top-10 排序列表中的倒数排名均值 | 排序精确度 |
| `Exact Match` (`EM`) | ↑ | 模型生成的第 1 条预测与真实目标引文完全一致的比例（即 Top-1 准确率） | 首条命中率 |
| `MaHR` / `MiHR` | ↓ | 宏观/微观幻觉率：$\frac{\text{Count(hallucinatory citations)}}{k \times n}$（因每条样本固定取 Top-$k$ 个生成结果，二者在 LCR 中数值完全相等；凡不在数据集及输入上下文引文列表中的生成结果均判定为幻觉） | 生成可靠性与防捏造能力 |
| `MaHR-partial` | — | `all-names-GT + one-name-GT + year-GT` 之和，衡量作者全对年份错、对一半作者、或年份对作者错等“部分正确幻觉”比例（`MaHR = MaHR-partial + wrong-format + other-hal`） | 细粒度幻觉构成 |
| `top-k-match-MaHR` / `exact-match-MaHR` | ↓ | 仅在模型 Top-$k$ 或 Top-1 命中真实引文的样本子集上计算的其余预测幻觉率 | 命中真值时的幻觉抑制能力 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - `BM25`：快速 TF-IDF 稀疏检索基线。
  - `BERT-GCN`：BERT + 引文网络 GCN（仅报告了剔除被引用少于 5 次论文后的 PeerRead 结果）。
  - `DualEnh-ws`：利用引用与候选标题摘要的 BiLSTM+Attention 两阶段模型。
  - `HAtten`：层级注意力预取 + SciBERT 重排两阶段模型（在全量测试集而非原论文 10k 子集上重测对比）。
  - `SymTax (SciV)`：基于预取-共生扩充-分类融合双曲重排的三阶段 SOTA 模型。
  - 大模型对比（Section 4.5 & Appendix F）：BM25+LLM（Jiang et al., 2025）、直接 Prompt 100 候选、以及 `Llama-2-70b-chat` 上下文学习（200 候选）。
- **关键实验设置**：
  - 硬件环境：`NVIDIA RTX6000 Ada GPU`（Global 模式训练与全部推理评测）和 `NVIDIA V100 GPU`（Base 模式训练）。
  - 训练超参：`epochs = 15`（仅 `PeerRead Global` 为 `30`），`lr = 2e-5`，`attention dropout = 0.12`。
  - 训练/推理耗时（Appendix B）：Global 模式下 PeerRead / ACL-200 分别需 `2h` / `6h`，Arxiv / Refseer 需 `8–9 天`；Base 模式下在 V100 上小数据集需 `8–20h`，大数据集需 `14–15 天`；推理阶段生成 Top-10 在大数据集上耗时最高达 `2 天`。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（Table 4 & Table 10）**：
  - **`CiteBART-Global` 在 3 个主流基准上大幅超越现有 SOTA**：
    - `ACL-200`：R@10 = **`0.739`**、MRR = **`0.513`**（`SymTax SciV` 为 0.653 / 0.296；`DualEnh-ws` 为 0.703 / 0.366）；
    - `Refseer`：R@10 = **`0.652`**、MRR = **`0.479`**（`SymTax SciV` 为 0.485 / 0.199；`DualEnh-ws` 为 0.534 / 0.280）；
    - `Arxiv`：R@10 = **`0.502`**、MRR = **`0.305`**（`SymTax SciV` 为 0.399 / 0.128）。
  - **在最小数据集 `PeerRead` 上的表现**：由于 PeerRead 仅有 1.3 万条训练样本，不足以充分发挥生成式预训练威力，`CiteBART-Global` 的 R@10 为 `0.669`（低于 `SymTax SciV` 的 `0.751`），但 **MRR 高达 `0.502`**，仍大幅领先 `SymTax`（`0.350`）与 `BERT-GCN`（`0.418`）。
  - **`CiteBART-Base` 也是极强基线**：仅靠局部上下文，在 `Refseer`（R@10=0.606, MRR=0.449）和 `ACL-200`（R@10=0.686, MRR=0.504）上依然超越或持平依赖目标文献信息的 `SymTax` 和 `HAtten`。
  - **首条精确匹配（EM，Table 10）**：`CiteBART-Global` 在 ACL-200 / PeerRead / Refseer / Arxiv 上的 EM 分别达 `0.417`、`0.430`、`0.404`、`0.230`。
- **消融实验（Table 5 on ACL-200 Global）**：
  - **局部上下文具有决定性作用**：移除局部上下文（仅输入引用论文标题+摘要）导致 R@10 从 `0.739` 暴跌至 `0.588`，EM 从 `0.417` 腰斩至 `0.205`；而单独去掉标题或摘要仅引起轻微下降（R@10 分别为 `0.731` 和 `0.712`）。
  - **训练期加入“被引用论文元数据”反而崩溃（#4 All-including）**：在预训练阶段将目标被引用论文的标题和摘要也拼接进来（但推理阶段不可用），R@10 剧降至 **`0.111`**、EM 降至 `0.039`，说明训练-推理输入分布失配会使模型过度依赖测试时缺失的目标论文信息。
- **幻觉分析与跨库泛化（Table 6、Table 7 & Table 11）**：
  - **Top-3 幻觉率低且“接近真值”**：Global 模型在 Top-3 下的 `MaHR` 在 `ACL-200`、`Arxiv`、`Refseer`、`PeerRead` 上分别为 `4.12%`、`4.64%`、`5.28%`、`8.02%`；其中 `MaHR-partial`（作者或年份部分命中真值）在 Top-3 幻觉中占近一半（如 ACL-200 为 `1.89% / 4.12%`）。
  - **命中真值显著抑制伴生幻觉**：当模型成功在 Top-$k$ 或 Top-1 命中真实引文时，其余预测的幻觉率显著下降（$p<0.001$），例如 `Arxiv Global` Top-3 的 `exact-match-MaHR` 从 `4.64%` 降至 **`1.48%`**（Top-10 从 `13.35%` 降至 `3.95%`）。
  - **跨库泛化与局限（Limitations）**：在 `Arxiv Global` 上预训练的模型能够泛化预测出 `PeerRead` 测试集中的新上下文引文（只要该被引论文曾在预训练语料中出现）；但作者也指出四大局限：（1）假设上下文必然需要引用；（2）无法推荐从未在训练语料出现过的新论文；（3）目前仅支持单引文占位符预测，暂不支持同一处同时推荐多篇文献；（4）联合学习可能产生对特定高频引用论文的偏置。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：可作为“生成式引文推荐（Generative Citation Recommendation）与引文幻觉评测”章节的核心代表作，与 `SymTax`（判别式预取+图扩充+双曲重排）和 `CiteRAG`（基于外部检索的现代大语言模型 RAG）构成**三条清晰的技术演进路线对比**。
- **可借鉴之处**：
  1. **参数化记忆 vs. 检索增强的实验设计启示**：CiteBART 证明了无需在推理阶段检索候选论文全文/摘要，仅靠 Encoder-Decoder 对“局部上下文 + 引用论文全局信息”做 Span 掩码持续预训练，就能把庞大的文献池内化进模型参数并取得极高的 MRR（`0.479~0.513`）；同时 Table 5 的 `#4` 消融实验揭示了“训练和推理信息不对称会导致崩溃”的重要规律。
  2. **引文幻觉分类学（`MaHR-partial` + `top-k-match-MaHR`）**：将幻觉细分出“作者全对年份错”“对单作者”“格式错误”等类别，并检验“模型答对真值时是否更少胡编”，这一评测粒度非常精细，可直接迁移用于评估我方模型或 RAG 系统的引文幻觉。
- **批判性思考与可改进点**：
  1. **闭源库约束与“作者-年份”重名歧义**：CiteBART 直接生成文本形式的 `Author et al., Year` 字符串而非唯一论文 ID（DOI/arXiv ID），不仅在遇到同名作者同年多篇论文时存在歧义，而且一旦有未进入训练集的新论文发表，模型就无法召回（只能产生幻觉）。将 CiteBART 与生成式检索（Generative IR，如分配语义文档 ID）或混合 RAG（如 `CiteRAG`）结合是极自然的后续研究方向（作者在结论中也提及此方向）。
  2. **训练/推理算力与时间成本较高**：在大数据集（Refseer / Arxiv）上持续预训练需 8~15 天，Grouped Beam Search（`beams=20`）测试全集需 2 天，实际部署中如何在生成延迟与召回多样性之间做蒸馏或加速仍有很大优化空间。
  3. **多引用上下文与新文献适应性**：当前仅针对孤立的单个 `<mask>` 预测单一 GT，而真实学术写作中一句话常并列引用多篇文献（如 `(A, 2020; B, 2021)`），后续可结合包含完整多引用标注的数据集（如 `ArSyTa` 或扩展版）做序列级多引文生成。
