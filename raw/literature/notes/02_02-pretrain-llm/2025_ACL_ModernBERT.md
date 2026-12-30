# Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference

> **中文译名**：更智能、更好、更快、更长：面向快速、内存高效及长上下文微调与推理的现代双向编码器
> **作者与机构**：Benjamin Warner、Antoine Chaffin、Benjamin Clavié（三位核心作者）、Orion Weller、Oskar Hallström、Said Taghadouini、Alexis Gallagher、Raja Biswas、Faisal Ladhak、Tom Aarsen、Nathan Cooper、Griffin Adams、Jeremy Howard、Iacopo Poli。机构包括 Answer.AI、LightOn、Johns Hopkins University、NVIDIA、Hugging Face；Faisal Ladhak 的工作在 Answer.AI 期间完成。
> **发表会议 / 年份**：ACL 2025，Volume 1: Long Papers，pp. 2526–2547。
> **研究标签**：`双向编码器` `MLM预训练` `长上下文` `局部全局交替注意力` `Unpadding` `单向量检索` `多向量检索`
> **PDF 原文备份**：[2025_ACL_ModernBERT.pdf](../pdfs/2025_ACL_ModernBERT.pdf)
> **代码 / 项目主页**：[AnswerDotAI/ModernBERT](https://github.com/AnswerDotAI/ModernBERT)（原文首页提供，未在线核验当前状态）。附录 H 声明模型结构、权重与训练代码采用 Apache 2.0。
> **一句话总结（TL;DR）**：ModernBERT 将现代 Transformer、硬件友好设计和大规模混合语料训练引入双向编码器，以 149M/395M 两种规模支持 8,192 token，在受测分类、检索及代码检索任务上取得较好的质量—效率折中，但长文本单向量迁移和部分单项并非最优。

**来源与阅读范围**：依据所给 22 页 PDF 全文与附录整理；页码均指 PDF 页序。已直接核对主表 1/2、训练表 3、结构表 4、GLUE 表 5/6、合成数据与运行时间表 10/11，以及训练 loss 曲线；BEIR 逐项数值来自附录表 7/8。下文将原文设置、解释性符号和个人建议区分；模型/库版本只描述论文历史实验，不作为当前软件说明。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景

- BERT 类 encoder-only 模型仍广泛用于分类、文档编码和检索。相对大规模 decoder-only 模型，它们通常更适合批量处理语料和判别任务，也可作为 RAG 中的召回器。
- 许多生产应用仍受旧编码器的 512 token 限制、较窄的训练语料、缺少代码数据和不理想的 GPU 利用率影响。
- 既有现代化工作往往偏重快速训练，或偏重长文本检索；本文尝试同时提升自然语言理解、单/多向量检索、代码处理、推理速度和内存效率。

### 1.2 动机与现有方法局限（Motivation & Gap）

- **痛点 1：编码器没有充分吸收现代模型经验。** RoPE、GLU、pre-norm、高效 attention、数据扩展等已用于其他模型，却未形成全面平衡的编码器方案。
- **痛点 2：长文本与高吞吐并非自然兼得。** 全局注意力成本高，padding 浪费计算，层间反复 unpad/repad 又增加带宽开销。
- **痛点 3：仅看参数量不能预测速度。** 层深、矩阵宽度、GPU tensor core tiling、不同显卡的 streaming multiprocessor 利用率均影响实际表现。
- **痛点 4：文本理解高分不等于检索或代码能力强。** 需同时评测不同表示格式和任务；训练数据、tokenizer 与检索微调同样重要。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）

- **核心研究问题**：能否通过模型结构、数据与训练、实现及硬件协同设计，在维持小型双向编码器实用性的同时，提高长上下文能力和多类下游任务表现？
- **主要贡献**：
  1. 发布 ModernBERT-base（149M）与 ModernBERT-large（395M），结合 RoPE、GeGLU、pre-norm 和局部/全局交替注意力。
  2. 以主要为英文、包括网页、代码、科学文献的约 2T tokens 训练，并经专门阶段将上下文由 1,024 扩展到 8,192。
  3. 全模型 unpadding、序列独立 packing、FlashAttention 与编译优化，提高实际吞吐和可容纳 batch。
  4. 覆盖 GLUE、BEIR、长文本 MLDR、代码检索及 RTX 4090 效率评测；发布可实验的 FlexBERT 框架和中间 checkpoint。

**范围限定**：这是通用预训练双向编码器及其评测方案，不是一个自回归聊天模型，也没有提出新的引文推荐或生成引用算法。预训练 checkpoint 的输出表示需要按具体任务进一步微调/适配，不能把所有表中结果理解为直接使用裸模型的零样本能力。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）

- **输入类型**：单句、句对、一般文档及代码文本。预训练使用 token 序列；检索时编码 query 与 document，分类时将任务文本交给相应 head。
- **分词与模板**：使用修改后的 OLMo BPE tokenizer，词表 **50,368**，含 **83 个 unused tokens**；保留原 BERT 的 `[CLS]`、`[SEP]` 等特殊 token 与模板，兼顾代码及向后使用习惯。不是继续使用原 BERT WordPiece 词表。
- **维度（结合表 4 的解释性结构记法）**：原始 batch 可写为 $B\times L$ 个 token ID，经编码得到 $B\times L\times d$ 的 token 表示；base 的 $d=768$，large 的 $d=1024$。此张量写法用于说明，非原文编号公式。
- **MLM 样本构造**：随机选择 **30%** 的位置参与掩码语言建模，预测原 token；移除 Next-Sentence Prediction。具体 mask/random/unchanged 替换比例和动态采样细则**文中未明确说明**，不能默认套用 BERT 的完整配方。
- **Unpadding**：在 embedding 前去掉 padding，保留各序列边界，将实际 token 连起来处理；按需要为特定输出 head repad。可用解释性形态 $(\sum_b L_b)\times d$ 理解其中间表示。
- **Packing**：在线 greedy best-fit 算法提升序列打包利用率至超过 99%，并利用变长 attention 的边界控制保持序列独立。物理拼接**不等于不同文档能互相注意**；不能把跨文档污染当成实现长上下文的方式。

### 2.2 整体处理流程（Overall Pipeline）

先构建硬件友好的现代双向 Transformer，以 MLM 完成主要短上下文预训练，再扩展 RoPE 与序列长度进行长上下文训练和高质量数据退火。随后针对分类、单向量检索或多向量检索微调，而不是用同一输出形式直接完成全部任务。

```mermaid
flowchart TD
    D["网页 + 代码 + 科学文献等英文混合文本"] --> T["现代 BPE；30% MLM；序列独立 packing"]
    T --> U["embedding 前 unpadding；维护序列边界"]
    U --> E["双向编码器：RoPE + Pre-Norm + GeGLU"]
    E --> A["每三层一次全局注意力；其余局部窗口注意力"]
    A --> P["1,024 token 预训练"]
    P --> C["扩展至 8,192；长文本训练 + 高质量源退火"]
    C --> G["GLUE 分类/相似度任务微调"]
    C --> S["单向量检索：对比学习"]
    C --> M["多向量检索：教师分数 KL 蒸馏"]
    G --> O["标签或相似度"]
    S --> V["文档/查询向量；相似度排序"]
    M --> R["token 向量；MaxSim 排序"]
```

1. **现代双向 Transformer（§2.1.1）**
   - 用 RoPE 取代绝对位置 embedding；使用 pre-norm LayerNorm，embedding 后加 LayerNorm，并移除首个 attention 层中重复的第一处 LayerNorm。
   - 使用 GeGLU；去掉线性层 bias（最终 MLM decoder 线性层除外）及 LayerNorm bias。
2. **局部与全局注意力交替（§2.1.2）**
   - 每三层使用一次全局注意力，其余采用原文所称 **128 token 局部窗口**；具体左右窗口分配不在正文展开。
   - 最终模型全局 RoPE theta 为 160,000，局部为 10,000；全局注意力限于各自有效序列，不跨越 packing 边界。
   - H100 训练实现用 FlashAttention 3 做全局、FlashAttention 2 做局部；兼容模块使用 `torch.compile`。这是论文当时的实现选择，其他 GPU 的具体后端可能不同。
3. **硬件友好设计**
   - 在下游效果与速度间选择相对 deep & narrow 的结构，并考虑矩阵维度、tensor core tiling 及多个目标 GPU 的利用率；目标包括 T4、A10、L4、RTX 3090/4090、A100、H100，优先考虑推理 GPU。

   | 配置 | Base | Large |
   | :--- | ---: | ---: |
   | 参数量 | 149M | 395M |
   | Transformer 层数 | 22 | 28 |
   | Hidden size | 768 | 1,024 |
   | Attention heads | 12 | 16 |
   | 表 4 Intermediate size | 1,152 | 2,624 |
   | GLU expansion | 2,304 | 5,248 |
   | 最大序列长度 | 8,192 | 8,192 |

4. **预训练、初始化与上下文扩展（§2.2、附录 A/C）**
   - Base 用 Megatron 随机初始化；Large 从 Base 权重通过 center tiling、wraparound 和 Gopher layer scaling 初始化，不是独立从随机权重起步。
   - 主要阶段约 1.7T tokens 在长度 1,024 上训练；表 3 的精确阶段计数为 **1.719T**。正文称该阶段 RoPE theta=10,000。
   - 扩展到 8,192：将全局 theta 提高到 160,000，先在相应采样混合上训练 **250B tokens**，再上采样高质量来源，以 $1-\sqrt{\cdot}$ 型 LR decay 退火 **50B tokens**。
   - 因而“native 8,192”指最终模型经过该长度训练，**不是约 2T tokens 全部都使用 8,192 长度**。按表 3 相加为 2.019T，摘要以约 2T 概括。
   - Base 最终使用退火 checkpoint 的平均；Large 使用表现最好的单个退火 checkpoint。两种最终选择策略不同。
5. **下游适配**
   - GLUE：各任务独立调参；RTE、MRPC、STS-B 从 MNLI checkpoint 继续训练。
   - 单向量：MS MARCO 对比学习，用 mined hard negatives，使 query 与相关 document 表示接近。
   - 多向量：沿用 JaColBERTv2.5 的训练思路，以 BGE-M3 教师分数做 KL 蒸馏；保留各 token 表示，用 MaxSim 聚合。

### 2.3 预测目标是什么（Prediction Target & Objective）

- **预训练输出与目标**：恢复被掩码位置的原词表 token，属于双向 MLM，未采用 NSP 或 RTD。解释性写法为 $\mathcal L_{MLM}=-\sum_{i\in M}\log P_\theta(x_i\mid\widetilde x)$；这不是论文编号公式，原文未写出求和/平均实现与各特殊 token 的处理规则。
- **分类/相似度输出**：对应 GLUE 的类别或句对相似度；原文未逐任务展开分类/回归 head、损失、阈值和归一化实现，不补常见默认值。
- **单向量检索**：query 与 document 各输出一个向量，通过距离/相似度排序。论文举例 cosine similarity，并说明使用对比学习，但没有明确给出最终 pooling、温度、每例负样本数或完整损失公式。
- **多向量检索**：每个 query/document 保留多个 token 向量；对每个 query token 取最相似的 document token，再求和。其说明性写法为 $s(q,d)=\sum_i\max_j\operatorname{sim}(q_i,d_j)$，对应原文 MaxSim 脚注，不是新增模型层。
- **多向量训练目标**：最小化归一化教师与学生分数分布之间的 KL divergence；教师为 BGE-M3。KL 方向、温度、候选数和各项权重**文中未明确说明**，不擅自补为某个完整 ColBERT 配方。
- **推理**：编码输入后做分类或向量相似度检索；不同于生成一串候选 ID 的 listwise LLM reranker，也不自动输出自然语言答案。MLM 可以预测 mask，但本文没有训练长序列自回归生成。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

**A. 预训练、检索训练与长文本/代码评测**

| 数据集 / 语料 | 来源与领域 | 规模（原文披露） | 输入与标签/目标的形态 | 划分与用途 |
| :--- | :--- | :--- | :--- | :--- |
| ModernBERT 预训练混合 | 主要英文，网页、代码、科学文献等 | 约 2T tokens；表 3 为 1.719T+250B+50B | 无标注 token 序列 → MLM 掩码位置的原 token | 数据集完整名单、各来源比例、唯一文档量、去重及切分规则未披露；退火阶段提高高质量来源占比 |
| 预训练监控样本 | 从源语料随机抽取 | 附录 A 原文写 **500 million randomly sampled sequences** | 用于 validation loss、token accuracy；另以 MNLI 做实时监控 | 单位为原文记述，不自行改写为 tokens；具体划分关系未展开 |
| MS MARCO：DPR 设置 | query—passage 检索训练数据 | **1.25M 训练样本** | 查询、相关文档和 mined hard negatives → 对比学习 | 各 backbone 按同类协议微调；独立训练/dev 样本数及负样本构造细节未列出 |
| MS MARCO：ColBERT 设置 | 同源检索数据，BGE-M3 教师分数 | **810K 训练样本** | 查询、候选文档及教师归一化得分 → KL 蒸馏 | 使用 PyLate；与 DPR 的训练量及目标不同，不能把二者差异只归因于向量数量 |
| MLDR 英文子集 | 长上下文文档检索 | 原文称 MLDR 含 **超过 200K 长文档**，未分别列出英文子集/训练/评测规模 | 查询 → 从长文档库检索相关文档；具体 query/label 样例与等级未展开 | DPR OOD：只用短文本 MS MARCO 训练；DPR ID：再用 MLDR training set 微调；ColBERT OOD：不额外用 MLDR 训练 |
| CodeSearchNet（CSN） | 代码与文本对应的检索任务 | 本文未披露样本数、语言子集或切分规模 | 按本文描述：给定 code block，识别相关 docstring/comments，属于 code-to-text | CoIR 框架、单向量评测，复用检索阶段最佳超参；代码任务额外训练数据和规模未独立说明 |
| StackOverflow-QA（SQA/StackQA） | StackOverflow 问题—回答检索，文本与代码混合 | query/doc 平均约 **1,400/1,200 words**，平均 token 数超过 2,000；样本数未披露 | 问题文本（可含代码） → 相关回复，文档也含文本与代码 | CoIR、单向量评测；具体 Train/Dev/Test 规模未说明 |

**B. GLUE：八项任务，报告 dev set 分数（表 5）**

| 任务 | 原文给出的任务分组 | 样本具体形态 | 规模与切分 |
| :--- | :--- | :--- | :--- |
| CoLA | Single Sentence | 单句 → 任务标签；标签列表未在本文展开 | Train/Dev/Test 数量文中未明确说明；结果为 dev 分数 |
| SST-2 | Single Sentence | 单句情感理解 → 任务标签 | 同上 |
| MRPC | Paraphrase and Similarity | 句对 → 释义关系标签；细则未展开 | 同上；从 MNLI checkpoint 继续微调 |
| STS-B | Paraphrase and Similarity | 句对 → 相似度目标；取值范围未展开 | 同上；从 MNLI checkpoint 继续微调 |
| QQP | Paraphrase and Similarity | 句对 → 任务标签；具体标签列表未展开 | 同上 |
| MNLI | Natural Language Inference | 句对 → 推断关系标签；具体清单未在本文重述 | 同上；用于部分其他任务的初始化，也用于预训练实时监控 |
| QNLI | Natural Language Inference | 句对 → 任务标签；模板未展开 | 同上 |
| RTE | Natural Language Inference | 句对 → 推断关系标签 | 同上；从 MNLI checkpoint 继续微调 |

**C. BEIR：15 个子集（附录表 7/8）**

所有子集均以“query 文本、document 文本、基准相关性标注”评估排序。本文给出下列名称与逐项分数，但没有分别介绍题目样例、语料规模、相关性等级和 Train/Dev/Test 数量；不从其他论文搬用默认版本统计。

| 子集 | 本文可确认的数据/评测说明 | 规模与划分 |
| :--- | :--- | :--- |
| NFCorpus | 文本检索子集；同时参与检索 LR/最终模型选择 | 各项规模、细分领域与标签细则文中未明确说明 |
| SciFact | 同上；另给逐项 nDCG@10 | 同上 |
| TREC-Covid | 疫情相关检索；同时参与 LR/模型选择，作者特别讨论其对均值的影响 | 同上 |
| FiQA | 文本检索子集；同时参与 LR/模型选择 | 同上 |
| ArguAna | 提供 query/document 相关性排序评测，未重述细分领域与样例 | 同上 |
| Climate-FEVER | 同上 | 同上 |
| DBPedia | 同上 | 同上 |
| FEVER | 同上 | 同上 |
| HotpotQA | 同上；此处使用检索评测，不是本文生成答案评测 | 同上 |
| MSMARCO | BEIR 汇总中的评测列，需与前述 1.25M/810K 训练样本区分 | 同上 |
| NQ | 提供 query/document 相关性排序评测；查询与文档样例未重述 | 同上 |
| Quora | 同上 | 同上 |
| SciDocs | 同上；本文只报告该检索子集分数，未展开其他 SciDocs 任务 | 同上 |
| Touche2020 | 同上 | 同上 |
| CQADupstack | 同上；内部论坛划分与聚合未详述 | 同上 |

> “检索 OOD”不表示所有评测子集完全未参与任何选择：NFCorpus/SciFact/TREC-Covid/FiQA 被用于选 LR/最终 checkpoint，需与完全独立、一次性盲测区分。

**D. 合成效率数据：四组各 8,192 序列（表 10）**

| 设置 | 总 tokens | 平均长度 / 标准差 | 最短 / 最长 | 形态与用途 |
| :--- | ---: | :--- | :--- | :--- |
| Short Fixed | 4,194,304 | 512 / 0 | 512 / 512 | 合成定长 token 序列，无语义标签，测编码吞吐与最大 batch |
| Short Variable | 2,096,510 | 256 / 64 | 32 / 476 | 合成变长序列，衡量 padding/unpadding 影响 |
| Long Fixed | 67,108,864 | 8,192 / 0 | 8,192 / 8,192 | 同上，长上下文 |
| Long Variable | 33,604,913 | 4,102 / 1,024 | 171 / 7,624 | 同上；生成分布中心为 4,096，表列实际均值为 4,102 |

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径与含义 | 衡量维度 |
| :--- | :--- | :--- | :--- |
| nDCG@10 | ↑ | BEIR 主指标；相关性增益按位置折损，累积前 10 项并对理想排序归一化。本文未展开 gain 变换/标注等级；MLDR 的多向量讨论也明确使用 NDCG@10 | 顶部检索质量 |
| BEIR Avg | ↑ | 15 个子集分数的汇总平均；不等同单个领域质量、全库召回率或全部 query 合并准确率 | 跨任务总体检索表现 |
| GLUE dev score / Avg | ↑ | 表 5 给八项任务分数，表 1 给平均；本文未逐项重述 accuracy/F1/相关系数的计算和组合规则，不能把所有列都称为 accuracy | 句子与句对理解 |
| CodeSearchNet / StackQA score | ↑ | 表 1 的 CoIR 单向量检索得分；该段未独立重述具体指标与取样细则，不自行改称代码生成准确率或 pass@k | 代码—文本及代码混合文本检索 |
| MLM validation loss / token accuracy | ↓ / ↑ | 训练中监控掩码预测损失和 token 正确率；抽样、聚合细节未展开 | 训练拟合与稳定性，不替代下游分数 |
| Throughput（k tokens/s） | ↑ | RTX 4090 上处理每秒 token 数，表 2 以“千 tokens/s”为单位，十次运行平均 | 编码吞吐；不能读成 queries/s |
| Inference runtime | ↓ | 表 11 为完整合成集合的运行时间，十次重复的均值与 SD；不能当成单条文档延迟 | 与数据总量对应的时间成本 |
| Maximum batch size（BS） | ↑ | 同硬件与输入长度下可容纳的最大 batch，作为内存效率代理 | 容量指标，不是 GPU 峰值字节数，也不是下游训练 batch |
| Packing/token utilization | ↑ | 有效 token 利用率约 60%→超过 99%；衡量减少空白占位的程度 | 训练数据装填效率，不是任务正确率 |
| GPU hours | ↓（同效果预算下） | 表 3 区分各阶段 Total Time 与 Training Time，单位沿原表为 GPU hours | 训练资源；不直接等同 wall-clock 小时 |

效果表未报告统一的多种子方差或显著性检验；效率十次重复只反映运行测量波动，不能当成下游效果的置信区间。不同 tokenizer 的 token 单位也可能不同，真实文本服务吞吐还应结合分词效率与实际长度分布理解。

### 3.3 对比基线与实验设置（Baselines & Setup）

- **模型基线**：BERT、RoBERTa、DeBERTa-v3、NomicBERT、GTE-en-MLM 的相应 base/large 版本。GLUE 附录还列 MosaicBERT-128；并非所有基线的 GLUE 数值都由本文重训，表 5 明确给文献来源。
- **GTE GLUE 处理**：作者最初使用同样的超参搜索得到不一致结果，为避免低估 GTE，采用其报告值。检索则按本文指定协议对各 backbone 适配；不能说全部任务是统一同流程重测。
- **预训练共同配置（表 3）**：8×H100，BF16 mixed precision + DistributedDataParallel；StableAdamW，betas=(0.90,0.98)，epsilon=1e-6；attention output dropout 0.1，其他层 0；bias 与 normalization 不做 weight decay，并采用 fully decoupled weight decay。
- **历史软件配置**：PyTorch 2.4.0、CUDA 12.4.0、Composer 0.24.1、FlashAttention 2.6.3 与论文给定 FA3 commit；这是复现实验环境，不意味着当前推荐版本。

主要训练阶段（表 3，Base/Large 并列）：

| 阶段 | Tokens | 最大长度 | Batch size：B / L | Microbatch：B / L | LR：B / L |
| :--- | :--- | ---: | :--- | :--- | :--- |
| 主要预训练 | 1.719T | 1,024 | 4,608 / 4,928 | 96 / 56 | 8e-4 / 5e-4 后回退至 5e-5 |
| Context extension | 250B | 8,192 | 72 / 77 | 12 / 7 | 3e-4 / 5e-5 |
| 高质量数据退火 | 50B | 8,192 | 72 / 78 | 12 / 6 | 从 3e-4 / 5e-5 按 1-sqrt 衰减 |

- Base 的 LR warmup 为 3B tokens，Large 为 2B；batch warmup 分别为 768→4,608、448→4,928，跨 50B/10B tokens。
- Large 在高 LR 下出现平台，正文描述约 900B 后回退，余下约 800B 以 5e-5 训练，同时 weight decay 从 1e-5 降至 1e-6。Base 使用 1e-5。不能把 Large 过程概括为全程固定 LR。
- Total GPU hours（按原表分三阶段）：Base 为 1,553/319/92，Large 为 3,402/645/173；这些数不包含“所有消融成本已统一统计”的保证。

**检索微调（附录 E.2、表 9）**：

- 各模型 LR 搜索 [1e-5,2e-5,3e-5,5e-5,8e-5,1e-4]，5% 训练作为 LR warmup；以 NFCorpus、SciFact、TREC-Covid、FiQA 的平均选择最终设置。
- ModernBERT 的 DPR 最佳 LR：base 8e-5、large 1e-4；ColBERT：base 1e-4、large 3e-5。
- DPR batch：base 64、large 16，gradient accumulation 为 8/32；ColBERT batch 为 8/4，accumulation 为 2/4。二者训练样本和目标也不同，不能仅凭分数差证明表示形式的独立因果优势。

**GLUE 微调（表 6）**：batch 64，逐任务调参并 early stopping；下表记 LR / WD / epochs。

| 任务 | Base | Large |
| :--- | :--- | :--- |
| CoLA | 8e-5 / 1e-6 / 5 | 3e-5 / 8e-6 / 5 |
| MNLI | 5e-5 / 5e-6 / 1 | 3e-5 / 1e-5 / 1 |
| MRPC | 5e-5 / 5e-6 / 10 | 8e-5 / 5e-6 / 2 |
| QNLI | 8e-5 / 5e-6 / 2 | 3e-5 / 5e-6 / 2 |
| QQP | 5e-5 / 5e-6 / 10 | 5e-5 / 8e-6 / 2 |
| RTE | 5e-5 / 1e-5 / 3 | 5e-5 / 8e-6 / 3 |
| SST-2 | 8e-5 / 1e-5 / 2 | 1e-5 / 1e-6 / 3 |
| STS-B | 8e-5 / 5e-6 / 10 | 8e-5 / 1e-5 / 10 |

### 3.4 主要实验结论与消融分析（Main Results & Ablations）

**A. 跨任务主表（表 1）**

下表保留与 ModernBERT 最相关的同组比较。DPR/ColBERT 的 BEIR 是 15 子集平均；ID/OOD 仅按 MLDR 的训练协议定义，不是模型是否曾见任意相关领域文本的保证。

| 模型 | DPR BEIR | DPR MLDR OOD | DPR MLDR ID | ColBERT BEIR | ColBERT MLDR OOD | GLUE | CSN | SQA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoBERTa-base | 37.7 | 22.9 | 32.8 | 48.7 | 28.2 | 86.4 | 44.3 | 59.6 |
| DeBERTa-v3-base | 20.2 | 5.4 | 13.4 | 47.1 | 21.9 | 88.1 | 17.5 | 18.6 |
| GTE-en-MLM-base | 41.4 | **34.3** | **44.4** | 48.2 | 69.3 | 85.6 | 44.9 | 71.4 |
| ModernBERT-base | **41.6** | 27.4 | 44.0 | **51.3** | **80.2** | **88.4** | **56.4** | **73.6** |
| RoBERTa-large | 41.4 | 22.6 | 36.1 | 49.8 | 28.8 | 88.9 | 47.3 | 68.1 |
| DeBERTa-v3-large | 25.6 | 7.1 | 19.2 | 46.7 | 23.0 | **91.4** | 21.2 | 19.7 |
| GTE-en-MLM-large | 42.5 | **36.4** | **48.9** | 50.7 | 71.3 | 87.6 | 40.5 | 66.9 |
| ModernBERT-large | **44.0** | 34.3 | 48.6 | **52.4** | **80.4** | 90.4 | **59.5** | **83.9** |

- **总体折中改善，但非每项最强**：ModernBERT 在表中明显优于同组 BERT/RoBERTa 的汇总类别，在 BEIR 单/多向量、代码检索上整体较强；large 的 GLUE 仍低于 DeBERTa-v3-large。
- **长文本单向量 OOD 是明确短板**：base 比 GTE 低 6.9 分，large 低 2.1 分；在 MLDR training set 微调后，差距收窄至 0.4/0.3 分。说明能处理 8,192 token 不等于不经目标训练就能得到最强长文档单向量。
- **长文本多向量最突出**：ModernBERT-base/large 的 MLDR OOD 为 80.2/80.4，比 GTE 的 69.3/71.3 高 **10.9/9.1 分**。作者推测局部注意力与 MaxSim、充分 token 训练可能有协同作用，但尚未通过独立消融解释全部原因。
- **代码检索**：CSN base 为 56.4，高于 GTE 的 44.9；large 为 59.5，高于 RoBERTa 的 47.3。SQA base 的 73.6 相对 GTE 71.4 只高 2.2，large 的 83.9 相对 RoBERTa 68.1 高 15.8。这些差为表内分数点，不能泛称全部代码任务至少提高同一个百分比。

**B. GLUE 逐项结果（表 5，dev scores）**

| 模型 | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ModernBERT-base | 65.1 | **96.0** | **92.2** | **91.8** | 92.1 | 89.1 | 93.9 | **87.4** |
| DeBERTa-v3-base | **69.2** | 95.6 | 89.5 | 91.6 | **92.4** | **90.0** | **94.0** | 83.8 |
| ModernBERT-large | 71.4 | **97.1** | 91.7 | 92.8 | 92.7 | 90.8 | 95.2 | 92.1 |
| DeBERTa-v3-large | **75.3** | 96.9 | **92.2** | **93.0** | **93.3** | **91.8** | **96.0** | **92.7** |

- Base 的平均 88.4 高于 DeBERTa 的 88.1，但并非八项全胜；large 平均 90.4 低于 91.4，却在 SST-2 上略高。
- “MLM 模型首次在平均分上超过 DeBERTa-base”是原文强调的经验结论，不应外推为 MLM 在所有规模、所有任务或相同训练预算下优于 RTD。

**C. BEIR 均值与领域差异（附录表 7/8）**

| 模型 / 检索方式 | SciFact | TREC-Covid | SciDocs | BEIR Avg |
| :--- | ---: | ---: | ---: | ---: |
| ModernBERT-base / DPR | **57.0** | **72.1** | 12.5 | **41.6** |
| GTE-base / DPR | 54.1 | 49.7 | **14.1** | 41.4 |
| ModernBERT-large / DPR | **60.4** | **74.1** | 13.8 | **44.0** |
| GTE-large / DPR | 57.6 | 48.4 | **15.6** | 42.5 |
| ModernBERT-base / ColBERT | **73.0** | **80.5** | **16.0** | **51.3** |
| GTE-base / ColBERT | 71.5 | 69.4 | 15.0 | 48.2 |
| ModernBERT-large / ColBERT | **73.2** | **81.3** | **16.9** | **52.4** |
| GTE-large / ColBERT | 72.4 | 67.2 | 15.9 | 50.7 |

- TREC-Covid 对平均优势贡献很大，作者也明确提醒这一点。新语料知识覆盖可能参与作用，但 Nomic/GTE 也更新过数据，不能把差异只归因于知识截止日期。
- **BEIR 平均领先不保证科学文献场景都领先**：单向量 SciDocs 的两种 ModernBERT 均低于 GTE，而多向量更高。若用于毕业论文的科学检索任务，应检验自己的目标任务和表示格式。
- 其他例外同样存在，如 DPR-large 的 Climate-FEVER 为 ModernBERT 20.5、GTE 24.0；ColBERT-large 的 NQ 为 59.9 对 60.1。不能根据总均值改写成逐子集一致提升。

**D. 效率与内存（表 2/11，RTX 4090）**

吞吐单位为 **千 tokens/s**，最大 batch size 与 throughput 是不同指标；横杠表示不支持该长上下文配置。

| 模型 | 短最大 BS | 短定长吞吐 | 短变长吞吐 | 长最大 BS | 长定长吞吐 | 长变长吞吐 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BERT-base | 1,096 | **180.4** | 90.2 | — | — | — |
| GTE-base + xformers | 640 | 122.5 | 128.6 | 38 | 47.5 | 67.3 |
| ModernBERT-base | **1,604** | 148.1 | **147.3** | **98** | **123.7** | **133.8** |
| BERT-large | **792** | **54.4** | 27.2 | — | — | — |
| GTE-large + xformers | 472 | 38.5 | 40.4 | 28 | 16.5 | 22.8 |
| ModernBERT-large | 770 | 52.3 | **52.9** | **48** | **46.8** | **49.8** |

- **固定短输入并非最快**：原始 BERT-base 180.4 高于 ModernBERT-base 148.1；BERT-large 54.4 高于 ModernBERT-large 52.3。参数规模、层深和实现不同，不能只凭“现代”二字推断所有设置都更快。
- **变长与长输入优势明显**：全模型 unpadding 避免反复去/加 padding；交替局部注意力降低长序列成本。长变长吞吐相对 GTE+xformers 约为 2.0 倍（base）、2.2 倍（large），由表中四舍五入数值计算，仅限该硬件/输入。
- **容量优势有边界**：base 长输入最大 BS 98 对 GTE 的 38；large 48 对 28。但 ModernBERT-large 短输入 770 低于 BERT-large 792，不能宣称所有情况下内存最好；base 1,604 相对 BERT 1,096 也不是两倍。
- **运行时间与单样本延迟区分**：对 8,192 个长定长合成序列，ModernBERT-base 总 runtime 为 542.4 ± 0.20，large 为 1,433.9 ± 0.99；对应 GTE+xformers 为 1,412.6 ± 3.19、4,059.1 ± 4.55（表 11，按完整集合计时，非毫秒/查询）。
- 这是编码器计算基准，没有把 ColBERT 索引体积、MaxSim 全库检索、ANN 召回或 RAG 生成纳入；不能将编码吞吐直接当成端到端检索 QPS。

**E. 架构、实现与训练消融（附录 D）**

除特别说明外，消融多在 **150M 或更小模型、8–20B tokens** 规模进行，与最终约 2T 训练并不完全等价；多数仅给定性总结，未给完整逐配置分数。

- **GeGLU vs SwiGLU**：几乎无差异，选择 GeGLU；不支持“GeGLU 明显优于全部 GLU”的强说法。
- **LayerNorm vs RMSNorm**：效果相近；选择 LayerNorm 兼顾当时 PyTorch 默认实现效率，不代表对当前库后端的永久结论。
- **交替 attention**：每三层全局、其余 128 窗口，在作者称达到 100B tokens 的对照中与全局 attention 效果相近且更快；没有给全部最终任务与长文本条件下的严格一项因素表。
- **部分 RoPE 维度**：50%/75% 略优于 100%，但差距小、消融规模小，最终保留全维 RoPE。
- **Parallel attention**：在目标规模/长度下速度收益小、下游退化，未采用；softcapping 因兼容性未采用。
- **Tokenizer**：修改 OLMo tokenizer 的总体结果最好；旧 BERT/RoBERTa tokenizer 在 MNLI 可有竞争力，但代码覆盖受限；LLaMA-2 tokenizer 在作者实验中明显退化。
- **StableAdamW vs AdamW**：前者初期略弱，数十亿 tokens 后效果接近，loss spikes 更少；最终选择主要是稳定性，而非已证明所有下游指标显著更强。
- **LR、batch、EMA**：trapezoidal 与比较的 cosine/inverse-square-root 调度退火后结果接近，选择前者便于继续训练；4K–5K batch 为当时折中；EMA 的 1K/5K windows 没有改善。Large 的实际回退说明恒定 LR 也可能造成平台。
- **Unpadding、packing、compile**：原文将全模型 unpadding 关联到约 10%–20% 训练加速；序列独立 packing 将 token 利用率约 60% 提升至 >99%，另称约 10% 训练提升；compile 另称约 10% throughput 改善。这些数字不能简单相加成最终总加速。
- **上下文扩展策略**：先长文本训练再高质量退火，取得更平衡的检索/分类表现；只用其中一种常损失某类任务，但原文未提供完整数值以量化每项独立贡献。

**F. 限制与复现核查**

- 主要为英文，不能据此推断中文或低资源语言有同样收益；训练语料中的偏见也可能进入表示。MLM+RTD、其他语言及更多参数规模是未来方向，非本文已验证方案。
- 主文预训练 RoPE theta=10,000，但附录 D.1 描述消融选择时写 unified 2K；最终结构表全局/局部为 160,000/10,000。复现应核对 checkpoint 配置，不能把三处说法混成无歧义的同一阶段设置。
- 表 4 的 Activation Function 写 GeLU，同时列 GLU expansion；主文明确为 GeGLU，可理解为门控结构内使用 GeLU，不能仅凭该表字段说没有 GLU。
- 预训练语料没有给完整名单、比例、去重规则与独立验证划分；“公开权重和代码”不等于全文已给出可完整重建的数据配方。
- 效率表 2 与表 11 的 variable 栏展示方式不同：部分模型在表 2 有变长吞吐、表 11 对应 runtime 为横杠；原文未完整解释两表对这些条目的填报区别。不把表 11 的横杠一律理解成模型完全不能接收变长输入。
- GTE-large 参数量在不同表中有 434M/435M 的记法；GLUE 的 Nomic 条目特标 NomicBERT-2048，而检索/效率使用长上下文版本。引用时保留对应实验版本，不假定所有表的标签代表完全同一 checkpoint。
- 作者发现超大数据随机采样可能有顺序偏差，改用 NumPy PCG64DXSM；脚注明确未做严格统计界定。这里只记录其训练经验，不能据此断言所有 PyTorch 当前版本均有相同问题。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

以下是结合当前文献库中科学文档表示、引文推荐与检索的个人分析，不是 ModernBERT 论文已完成的毕业论文任务实验。

- **毕业论文对应位置**：可作为“文本编码器与科学文献表示”“长文档检索”相关工作，或作为替换传统 BERT/SciBERT 的通用编码骨干基线；具体章号取决于尚未提供的论文提纲。
- **与 [SciBERT](2019_EMNLP_SciBERT.md)、[DAPT/TAPT](2020_ACL_DAPT.md) 的关系**：ModernBERT 同时更新结构、tokenizer 与数据规模，而领域适配侧重目标语料分布。科学文献包含于其预训练混合并不代表它已接受专门的引文推荐监督，也不代表不需要科学领域继续训练。
- **与 [SPECTER](2020_ACL_SPECTER.md)、[SciNCL](2022_EMNLP_SciNCL.md)、[ASPIRE](2022_NAACL_ASPIRE.md) 的关系**：这些工作分别利用引文或细粒度文本监督定义论文相似性；ModernBERT 可作新的底层文本编码器，但单靠替换 backbone 不会自动获得引文邻域或侧面相关性。
- **可借鉴之处**：
  1. 按实际任务比较 single-vector 与 multi-vector，不只看一个总均值；长科学文档可能需要保留多个 token/段落表示，但也要量化索引和检索成本。
  2. 对标题+摘要、较长引文上下文、完整论文章节分别测效果；控制截断长度、pooling、监督与候选集合，避免把最大上下文长度当作已实现的收益。
  3. 用与真实论文长度相近的变长 workload 测吞吐和峰值内存，并纳入 tokenizer、索引与查询阶段，不能仅报告合成定长 token/s。
  4. 若对目标任务继续预训练，应保持 sequence packing 的跨样本隔离，记录 mask 比例与数据来源；物理合批不应无意引入样本间注意力。
- **批判性思考与可改进点**：
  - 约 2T 预训练、现代代码数据、架构和实现共同变化，无法把所有提升只归因于某一局部 attention 或 MLM 设置；后续可在自身预算内做受控组合消融。
  - BEIR 单向量 SciDocs 不领先，说明总体榜单不能直接代表学术文献相似性；应使用毕业论文的目标检索/推荐指标和时间切分验证。
  - 四个 BEIR 子集参与了检索调参；更严格的泛化实验应预留独立选型集及未参与模型选择的评测集，并明确报告选择过程。
  - 长上下文 ColBERT 的编码优势不等于较低全库索引成本；single-vector 更便宜但可能损失细粒度信息，需要按文献库规模和查询形式取舍。
  - ModernBERT-base 与 large 的初始化和 checkpoint 选择不同；若研究模型规模规律，不能把二者当成除参数量外所有训练因素都相同的对照。
- **可用于综述的表述**：Warner 等提出 ModernBERT，通过现代双向 Transformer 结构、局部与全局交替注意力、全模型 unpadding 和大规模混合语料预训练，获得支持 8,192 token 的高效编码器。其受测表现覆盖自然语言理解、单/多向量文本检索及代码检索，其中长文档多向量检索和变长输入效率优势明显；但长文档单向量迁移与部分领域指标仍有局限。
