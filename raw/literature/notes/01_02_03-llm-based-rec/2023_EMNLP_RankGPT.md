# Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents

> **中文译名**：ChatGPT 擅长搜索吗？探索大语言模型作为重排智能体
> **作者与机构**：Weiwei Sun\* (Shandong University; work done at Baidu), Lingyong Yan (Baidu Inc.), Xinyu Ma (Baidu Inc.), Shuaiqiang Wang (Baidu Inc.), Pengjie Ren (Shandong University), Zhumin Chen (Shandong University), Dawei Yin† (Baidu Inc.), Zhaochun Ren† (Leiden University)
> **发表会议 / 年份**：EMNLP 2023（Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 14918–14937, Dec 2023）
> **研究标签**：`LLM Reranking` `Listwise Ranking` `Sliding Window` `Permutation Distillation` `Information Retrieval`
> **代码 / 项目主页**：https://github.com/sunnweiwei/RankGPT
> **一句话总结（TL;DR）**：本文首次系统评估了 ChatGPT 与 GPT-4 的零样本段落重排能力，提出无需输出对数概率的“指令式排列生成 + 从后向前滑动窗口”范式（RankGPT），构建防数据污染基准 NovelEval，并提出基于 RankNet 的排列蒸馏方法，使 435M 参数的小型交叉编码器在 BEIR 基准上超越 3B 参数的监督模型 monoT5。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 现代信息检索（IR）系统普遍采用“第一阶段召回（如 BM25 / 稠密检索）+ 第二阶段重排（Re-ranking）”的多阶段流水线，传统神经重排模型（如 monoBERT、monoT5）高度依赖大规模人工相关性标注（如 MS MARCO），标注成本高且跨域泛化能力弱。
- 以 ChatGPT 和 GPT-4 为代表的指令微调大语言模型（LLMs）展现出强大的零样本语言理解与推理能力，但早期 IR 结合 LLM 的研究多聚焦于**内容生成**（如生成伪查询 InPars、生成伪文档 HyDE 或直接生成答案），而非直接作为重排智能体对候选文档集合进行相关性排序。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1（既有 LLM 重排指令依赖 Log-Probability 且缺乏全局比较）**：先前的零样本 LLM 重排方法——包括查询生成（Query Generation, UPR）和相关性生成（Relevance Generation, HELM）——均属于逐点打分（Pointwise），不仅无法显式对比多篇候选文档之间的细微差异，还强依赖模型输出 token 的对数概率（log-probability）；而 ChatGPT/GPT-4 等新一代闭源 Chat API 在当时并不开放 log-probability 接口，导致旧范式无法适用。
- **痛点 2（上下文窗口受限与数据污染隐忧）**：LLM 的上下文长度限制使其无法一次性排完第一阶段召回的全部 100 篇文档；此外，TREC、BEIR 等主流基准发布较早，存在被闭源 LLM 预训练语料污染的风险，难以区分模型是“真正在理解并重排”还是“记住了旧知识”。
- **痛点 3（商用 LLM 线上部署代价过高）**：直接调用 GPT-4 进行重排存在高昂的 API 费用、显著的响应延迟以及生成格式不稳定（重复、遗漏或拒答）等问题，难以直接落地到真实搜索引擎中。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题**：
  - **RQ1**：ChatGPT 与 GPT-4 在各类段落重排任务（含跨域、多语言及未知新知识场景）上的零样本表现如何？如何设计不依赖对数概率的有效提示策略？
  - **RQ2**：如何将 ChatGPT 的重排能力高效迁移（蒸馏）到更小、更稳定、适合实际部署的专门化重排模型中？
  - **形式化定义**：给定查询 $q$ 与第一阶段检索返回的 $M$ 篇候选段落 $(p_1, \dots, p_M)$，重排智能体 $f(\cdot)$ 需输出排序结果 $R = (r_1, \dots, r_M)$，其中 $r_i \in \{1, 2, \dots, M\}$ 表示段落 $p_i$ 的排名。
- **主要贡献**：
  1. **提出指令式排列生成与滑动窗口策略（RankGPT）**：直接指令 LLM 按相关性降序输出文档编号排列（`[2] > [3] > [1] > ...`），不依赖输出概率，并设计从后向前的滑动窗口突破上下文长度限制。
  2. **全面评测与防污染新基准 NovelEval-2306**：在 TREC、BEIR、Mr.TyDi 三大基准上系统评估 ChatGPT/GPT-4，并收集发布于 GPT-4 之后的 21 个新问题构建 NovelEval-2306，验证 LLM 对未知知识的真实重排能力。
  3. **提出排列蒸馏（Permutation Distillation）**：以 ChatGPT 在 10K MS MARCO 查询上生成的 20 篇排列作为监督信号，用 RankNet 损失蒸馏出专门化模型；435M 的 DeBERTa-v3-Large 在 BEIR 上取得 53.03 nDCG@10，超越 3B 监督模型 monoT5（51.36）并反超教师模型 ChatGPT（49.37）。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **零样本 LLM 重排阶段输入**：
  - **数据类型与形态**：纯文本自然语言查询 $q$ 与 $M$ 篇候选段落 $(p_1, \dots, p_M)$（主流基准中由 BM25 召回 $M=100$；NovelEval 中为 Google 检索的 $M=20$ 篇并随机打乱）。
  - **构造与预处理**：为每篇段落分配唯一编号标识符 $a_i$（如 `[1]`, `[2]`），拼接得到 $p'_i = \text{Concat}(a_i, p_i)$。针对补全式模型（`text-davinci-003`）构造单段文本指令（Appendix A.4）；针对对话式模型（`gpt-3.5-turbo`、`gpt-4`）构造**多轮对话 Prompt**（Appendix A.5）：`system` 设定 RankGPT 角色，随后每轮 `user` 传入一篇 `[i] {{passage_i}}`、`assistant` 确认 `Received passage [i]`，最后由 `user` 给出查询并要求仅输出 `[] > []` 格式的排序结果。
- **排列蒸馏阶段（学生模型）输入**：
  - **训练数据构造**：从 MS MARCO 训练集随机采样 10,000 条查询，每条用 BM25 召回 $M=20$ 篇候选段落，通过 `gpt-3.5-turbo` 排列生成获得教师排序 $R = (r_1, \dots, r_{20})$（API 成本约 \$40）。
  - **学生模型输入形态**：将列表拆解为逐对的 $(q, p_i)$ 输入：
    - **BERT-like 模型（DeBERTa-v3）**：拼接为 `[CLS] Query [SEP] Passage`；
    - **GPT-like 模型（LLaMA-7B）**：使用零样本相关性生成指令（Appendix A.3）包装 `Passage: {{passage}} / Query: {{query}} / Does the passage answer the query? / Answer:`。

### 2.2 整体处理流程（Overall Pipeline）
论文包含两条紧密衔接的主线：第一条线通过**指令式排列生成 + 滑动窗口**实现 LLM 零样本重排（RankGPT）；第二条线通过**排列蒸馏**将 ChatGPT 在 20 篇候选集上的排序偏好迁移到轻量级交叉编码器或开源 7B 模型中。

```mermaid
flowchart LR
    A["输入: 查询 q + BM25 候选段落 Top-M"] --> B["编号封装: 构造 p'_i = Concat(a_i, p_i)"]
    B --> C["零样本重排: 指令式排列生成 + 从后向前滑动窗口 (w=20, s=10)"]
    C --> D["输出 1: LLM 零样本重排结果 Perm"]
    C --> E["蒸馏数据构造: 10K MS MARCO 查询 x Top-20 教师排列 R"]
    E --> F["排列蒸馏: RankNet 成对损失优化专门化学生模型"]
    F --> G["输出 2: 轻量级重排器 (DeBERTa-Large / LLaMA-7B) 标量打分排序"]
```

1. **阶段一：指令式排列生成（Instructional Permutation Generation，§3.1）**
   - 将一组带唯一标识符的段落（如 20 篇）同时输入 LLM，直接要求模型按与查询 $q$ 的相关性从高到低输出编号序列 `[2] > [3] > [1] > ...`，无需输出中间相关性分数。
   - **设计原因**：既绕过了闭源 Chat API 缺乏 log-probability 的限制，又让 LLM 能在同一上下文中显式比较多个候选段落、捕捉互补信息与细微相关性差异。
2. **阶段二：从后向前的滑动窗口策略（Sliding Window Strategy，§3.2）**
   - 当候选文档数 $M=100$ 超出窗口容量时，设定窗口大小 $w=20$、步长 $s=10$，从列表末尾向开头滑动：首次重排第 $(M-w)$ 至第 $M$ 篇，随后每次向前滑动 $s$ 篇重排 $[M-w-s, M-s]$，直至覆盖列表开头。
   - **设计原因**：相邻窗口保留 $w-s=10$ 篇重叠区，使靠后位置的高相关文档能够逐窗“冒泡”晋级至列表顶部，仅需一轮（约 9–10 次调用）即可在有限上下文内产出高质量 Top-10。
3. **阶段三：排列蒸馏专门化（Specialization by Permutation Distillation，§4）**
   - 离线用 `gpt-3.5-turbo` 对 10K 条 MS MARCO 查询的 BM25 Top-20 段落生成排列 $R$，不额外引入一致性过滤或 log-probability 操作，直接利用排列诱导出的全部 $M(M-1)/2$ 个文档对顺序，用 RankNet 损失训练专门化学生模型（BERT-like 的 DeBERTa-v3-Large 435M 交叉编码器，或 GPT-like 的 LLaMA-7B）。
   - **设计原因**：将大模型的列表式比较知识压缩进低延迟、稳定且可本地部署的小模型中，消除商用 API 成本与生成不稳定问题。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：
  - **零样本 LLM 重排**：直接自回归生成降序排列的文档标识符文本序列 $\text{Perm} = f(q, p'_1, \dots, p'_M)$（格式如 `[2] > [3] > [1]`）。
  - **蒸馏专门化模型**：输出每个查询-段落对 $(q, p_i)$ 的标量相关性分数 $s_i = f_\theta(q, p_i)$（DeBERTa 通过 `[CLS]` 向量接线性头输出；LLaMA-7B 通过生成相关性 token `"Yes"` / `"No"` 的概率定义分数）。
- **训练目标与损失函数（Training Objective / Loss）**：
  - **零样本重排**：免训练（Training-free），直接调用预训练/指令微调 LLM 推理。
  - **排列蒸馏**：给定教师排列 $R = (r_1, \dots, r_M)$（$r_i$ 越小表示越相关），采用 **RankNet** 成对排序损失（构造全部 $M(M-1)/2 = 190$ 个有序对）：
    $$\mathcal{L}_{\text{RankNet}} = \sum_{i=1}^{M} \sum_{j=1}^{M} \mathbb{1}_{r_i < r_j} \log\big(1 + \exp(s_i - s_j)\big)$$
    > 注：上式忠实摘自原文 §4.2 及 Appendix D.2；标准 RankNet 在 $r_i < r_j$（$p_i$ 优于 $p_j$）时通常最小化 $\log(1+\exp(s_j - s_i))$，原文公式可能存在正负号排版笔误。附录 D.2 同时对比了 Listwise CE、LambdaLoss 与 Pointwise BCE，实验表明 RankNet 综合表现最优。
- **推理阶段输出方式（Inference）**：
  - **零样本重排**：解析 LLM 生成的编号序列映射回原段落；若输出中存在遗漏的段落 ID，则按其原始输入顺序追加到重排列表末尾（Appendix F 脚注 9）。在 BEIR 与 Mr.TyDi 上为节省成本，采用两级级联：先用 `gpt-3.5-turbo` 对 BM25 Top-100 滑窗重排，再用 `gpt-4` 仅对前 30 篇单次重排。
  - **蒸馏专门化模型**：对所有候选段落独立前向打分 $s_i = f_\theta(q, p_i)$，直接按 $s_i$ 降序排列输出，无需滑动窗口或自回归解码。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `TREC-DL19` / `TREC-DL20` | 开放域网页检索（MS MARCO 段落库） | DL19 共 43 条查询；DL20 共 54 条查询（每条重排 BM25 Top-100） | 英文自然语言查询 + 100 篇候选段落；人工多级相关性标注 | 仅作测试集（官方 2019/2020 评测集） |
| `BEIR`（8 个子集） | 跨域零样本检索（生物医学、事实验证、辩论、新闻、推特、实体等） | 包含 Covid、NFCorpus、Touche、DBPedia、SciFact、Signal、News、Robust04 共 8 个任务（每条重排 BM25 Top-100；各子集具体查询数文中未明确说明） | 异构领域英文查询（如新闻标题、科学论断、医学问题）+ 对应领域候选段落；相关性标注 | 仅作零样本测试集 |
| `Mr.TyDi` | 多语言低资源段落检索（维基百科） | 10 种语言（阿、孟、芬、印尼、日、韩、俄、斯瓦希里、泰卢固、泰），每种语言取前 100 条测试查询（共 1,000 条） | 非英语低资源语言问答查询 + 同语言候选段落（BM25 Top-100）；相关性标注 | 取官方测试集前 100 条/语言 |
| `NovelEval-2306` | 本文自建防数据污染测试集（Sport / Tech / Movie / Other 四领域） | 21 条新问题，共 420 篇段落（每题 20 篇，平均长度 149 词） | GPT-4 发布后（2023 年春夏）的新事件问题 + Google 检索收集并随机打乱的 20 篇段落；双轮人工标注 0/1/2 三级相关性（0 分 290、1 分 40、2 分 90） | 仅作测试集（确认 GPT-4 无检索问答准确率 0%） |
| `MS MARCO`（蒸馏用） | 开放域网页问答检索 | 随机采样 10,000 条训练查询 × 20 篇 BM25 候选段落 | 查询 + 20 篇段落；分别使用 ChatGPT 生成的排列 $R$ 与原始 MS MARCO 稀疏人工标签作为训练监督 | 从官方训练集随机采样 10K（无独立验证集说明，文中未明确说明） |

> 补充说明：在 `NovelEval-2306` 构造中，为防止 Google 检索返回的 20 篇全含答案，作者同时使用原问题与问题中的实体词作为检索词以引入“主题相关但不含答案”的干扰段落；所有候选检索在基准测试中统一使用 Pyserini 的 BM25 获取 Top-100。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `nDCG@1 / 5 / 10` | ↑ | 归一化折损累计增益，主表统一报告 `nDCG@10`，NovelEval、指令对比与消融实验补充报告 `nDCG@1/5/10` | 重排准确性（头部相关性质量） |
| `Repetition` / `Missing` / `Rejection` | ↓ | 模型输出排列中重复编号次数、遗漏编号次数、拒绝执行排序的次数（在 TREC 97 条查询上统计） | 生成格式稳定性与可靠性 |
| `RBO`（Rank Biased Overlap） | ↑ | 同一组文档在相邻滑动窗口中被重复排序两次时，两次排序结果的一致性得分 | 排序一致性 |
| `Tokens` / `Requests` / `\$USD` / `Latency` | ↓ | 单条查询平均消耗 Token 数、API 请求次数、美元费用及端到端平均运行秒数 | 推理成本与效率 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - **传统检索基线**：`BM25`（Pyserini）。
  - **有监督重排基线**：`monoBERT (340M)`、`monoT5 (220M / 3B)`、`Cohere Rerank-v2`（商用 API）、`mmarcoCE`（12 层 mMiniLM-v2，多语言基线）。
  - **无监督 / 零样本基线**：`UPR (FLAN-T5-XL)`、`InPars (monoT5-3B)`、`Promptagator++ (110M, few-shot)`，以及不同指令范式（QG / RG）和跨厂商 LLM（`text-davinci-003`、`Claude-2`、`Claude-instant-1`、`PaLM/text-bison-001`、`Bard`、`FLAN-T5-XXL`、`ChatGLM-6B`、`Vicuna-13B`）。
- **关键实验设置**：
  - **零样本滑动窗口**：$w=20, s=10$，重排 BM25 Top-100；BEIR 与 Mr.TyDi 上的 `gpt-4` 仅重排 `gpt-3.5-turbo` 输出的 Top-30（成本降为全量 GPT-4 的 1/5，实验总 GPT-4 花费约 \$556）。
  - **排列蒸馏训练**：在 8× A100-40GB GPU 上训练；`DeBERTa-v3`（含 xsmall 70M / small 142M / base 184M / large 435M，主实验为 Large 435M；注：Appendix D.1 正文笔误写为 base）采用 batch size 32、AdamW、恒定学习率 $5 \times 10^{-5}$、训练 2 epochs；`LLaMA-7B` 采用相同学习率、bf16 混合精度与 DeepSpeed ZeRO-3（batch size 与 epoch 数文中未明确说明）。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（零样本 LLM 重排）**：
  - **TREC & BEIR（Table 1）**：配备排列生成的 `gpt-4` 在 DL19（**75.59**）、DL20（**70.56**）和 BEIR 8 数据集均值（**53.68**）全面刷新 SOTA，相比最强有监督基线 `monoT5 (3B)`（71.83 / 68.89 / 51.36）在 TREC 平均提升 **+2.7**、BEIR 平均提升 **+2.3**；`gpt-3.5-turbo`（BEIR 均值 49.37）亦超过多数有监督基线（如 monoBERT 47.16、monoT5-220M 49.07）。
  - **多语言 Mr.TyDi（Table 2）**：`gpt-3.5 + gpt-4` 10 语言均值达 **62.93**，领先监督基线 `mmarcoCE`（60.28）**+2.65**；但在孟加拉语、泰卢固语、泰语上弱于 `mmarcoCE`，原因在于低资源语言分词消耗过多 token 导致段落被过度截断。
  - **防污染 NovelEval（Table 3）**：在所有 LLM 无检索问答准确率均为 0% 的新知识上，`gpt-4` 取得 **90.45** nDCG@10，大幅领先 `monoT5 (3B)`（84.62），证明 LLM 的重排能力源自文本理解与推理而非记忆背诵。
- **主实验结果（排列蒸馏专门化，Table 7 & Table 13）**：
  - 仅 435M 参数的 `DeBERTa-v3-Large` 经 ChatGPT 排列蒸馏后，在 BEIR 均值达到 **53.03**（DL19 70.66，DL20 67.15），不仅比同架构用 MS MARCO 原标签训练（42.64）高出 **+10.39**，还反超教师模型 ChatGPT（49.37）**+3.66**，并击败 7 倍参数量的监督 SOTA `monoT5 (3B)`（51.36，**+1.67**）。
  - **缩放规律（Figure 4 & Table 13）**：即使只用 **1K** 条查询蒸馏，DeBERTa-Large 在 BEIR 上即达 51.26（3K 时达 **53.07**）；增大模型参数量（70M $\rightarrow$ 435M）带来的收益大于继续扩增训练查询数（1K $\rightarrow$ 10K）。
- **消融实验（Ablation Study）**：
  - **指令范式对比（Table 4）**：排列生成（PG）在所有 OpenAI 模型上全面优于查询生成（QG）与相关性生成（RG），例如在 `text-davinci-003` 上 DL19 nDCG@10 从 45.37（QG）/ 50.58（RG）跃升至 **61.50（PG）**。
  - **初始顺序高度敏感（Table 5）**：将 BM25 初始排序改为随机顺序或倒序后，`gpt-3.5-turbo` 的 DL19 nDCG@10 从 **65.80** 暴跌至 **25.17** 和 **32.77**，说明单轮滑窗严重依赖第一阶段召回提供的初始顺序。
  - **重排轮数与窗口大小（Table 5 & Table 12）**：对同一列表重复滑窗 2–3 次可微幅提升 nDCG@10（65.80 $\rightarrow$ 66.97），但会损伤 nDCG@1（82.17 $\rightarrow$ 78.29）；固定步长为窗宽一半时，$w=20, s=10$ 在 nDCG@10 最优（67.05），$w=40, s=20$ 在 nDCG@1/5 最优。
  - **蒸馏损失对比（Table 13）**：使用 ChatGPT 排列标签时，RankNet（BEIR 50.53）优于 LambdaLoss（49.77）与 Listwise CE（47.74）。
- **稳定性、效率与局限性分析**：
  - **稳定性（Table 10）**：`gpt-4` 最稳定（0 重复、1 遗漏、RBO 82.08）；`gpt-3.5-turbo` 出现 14 次重复、153 次遗漏（RBO 81.49），这也是为什么蒸馏后的确定性小模型能反超 ChatGPT。
  - **API 成本与延迟（Table 11）**：单条查询全量滑窗（10 次调用）`gpt-3.5-turbo` 约需 \$0.040 / 11s，`gpt-4` 高达 \$0.596 / 32s（仅重排 Top-30 降至 \$0.098）。
  - **局限性**：开源大模型（FLAN-T5-XXL、ChatGLM-6B、Vicuna-13B）零样本排列生成显著落后于 ChatGPT；重排上限受制于第一阶段召回率，且对初始文档顺序高度敏感。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：第二章相关工作（“神经信息检索与大语言模型重排”小节）的核心奠基文献，与后续的 `2025_ACL_FullRanking` 构成清晰的演进脉络（RankGPT 提出滑窗排列生成与 Pointwise 蒸馏 $\rightarrow$ FullRanking 突破滑窗走向单轮全量重排蒸馏）；也可作为引文推荐系统中“二阶段精排（Re-ranking）”模块的强基线设计参考。
- **可借鉴之处**：
  1. **廉价蒸馏替代昂贵线上推理**：在引文推荐场景（如 `ACL-200`、`FullTextPeerRead`、`DBLP`、`PubMed`）中，若直接用闭源 LLM 对候选论文重排成本过高，完全可以借鉴本文思路：用强 LLM 对少量引用上下文（1K–3K 条）生成 Top-20 候选论文的排序排列，再用 RankNet 损失蒸馏到基于科学领域预训练编码器（如 `SciBERT`、`SPECTER` 或 `ModernBERT`）的轻量级交叉编码器中，既利用了 LLM 对深层学术语义的推理能力，又保留了极低的推理延迟。
  2. **构建时序防污染评测集**：借鉴 `NovelEval-2306` 的思想，在毕业论文评测涉及 LLM 的引文推荐方法时，优先选取晚于基座 LLM 知识截止日期的近期论文子集做时间切分验证，避免“LLM 早已背过某篇经典论文引用关系”的审稿质疑。
- **批判性思考与可改进点**：
  1. **排列蒸馏丢失了“列表级全局交互”**：本文蒸馏出的 DeBERTa 学生模型本质仍是 Pointwise 交叉编码器（每次只看一对 query-passage），在推理时丧失了教师模型同时对比多篇候选论文的能力；结合引文推荐中“多篇候选文献之间存在互补/替代关系（以及引用图拓扑结构）”的特点，未来可尝试将排列蒸馏与图神经网络（如异构图 GNN 表示）或长上下文全量重排结合。
  2. **对初始顺序极度敏感的隐患**：Table 5 显示随机打乱初始顺序会导致滑窗效果腰斩（65.80 $\rightarrow$ 25.17），在引文推荐这种长尾、稀疏检索初排质量不如 BM25 网页搜索的场景下，若第一阶段召回排序较差，直接套用单轮滑窗风险很大，需先靠稠密/图检索提供高质量初排，或改用 Full Ranking / 蒸馏小模型全量打分。
