# CiteGuard: Faithful Citation Attribution for LLMs via Retrieval-Augmented Validation

> **中文译名**：CiteGuard：基于检索增强验证的大语言模型忠实引文归因智能体
> **作者与机构**：Yee Man Choi（University of Waterloo）, Xuehang Guo（College of William and Mary）, Yi R. (May) Fung（University of Illinois Urbana-Champaign）, Qingyun Wang（College of William and Mary）
> **发表会议 / 年份**：ACL 2026（Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics, Volume 1: Long Papers, pp. 6241–6257）
> **研究标签**：`Citation Attribution` `LLM Agents` `Retrieval-Augmented Validation` `Scientific Writing` `Hallucination Mitigation`
> **代码 / 项目主页**：[github.com/KathCYM/CiteGuard](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FKathCYM%2FCiteGuard)
> **一句话总结（TL;DR）**：针对 `LLM-as-a-Judge` 验证引文召回率极低（仅 16%–38%）以及前代智能体 `CiteAgent` 过度依赖易失败的 PDF 全文读取、缺乏语境追问与全文片段检索的痛点，本文提出检索感知智能体 **CiteGuard**（新增 `find_in_text`、`ask_for_more_context`、`search_text_snippet` 及迭代排除检索机制），在 CiteME 上将同底座 GPT-4o 准确率提升约 10 个百分点（35.4% $\rightarrow$ 45.1%），搭配 DeepSeek-R1 更达 **68.1%**（逼近人类 69.2%，单次成本仅 \$0.005），并能发掘高质量替代引文及泛化至跨学科长段落场景。

---

## 一、背景、动机与研究问题（Background, Motivation & Problem）

### 1.1 研究背景
- 大语言模型（LLMs）与 LLM 智能体正被广泛用于辅助科研写作与文献综述，但**引文幻觉**问题极其严重（已有研究指出 LLM 可生成高达 78%–90% 的捏造引文，近期甚至在 300 篇 ICLR 2026 投稿中检出超过 50 处引文幻觉）。
- 为缓解幻觉并规模化评估生成文本的引文忠实度，当前主流做法依赖 RAG 与 `LLM-as-a-Judge`（如 OpenScholar 用其过滤合成训练数据与评估输出）。

### 1.2 动机与现有方法局限（Motivation & Gap）
- **痛点 1：单独使用 `LLM-as-a-Judge` 进行引文验证并不可靠，召回率极低**。作者在 CiteME 上对 ChatGPT-4o 进行实证检验（表 1）：尽管其精确率（Precision）为 1.0，但仅看摘要时召回率（Recall）低至 **16%–17%**（F1 仅 0.27–0.29），即便提供论文全文，召回率也仅 **36%–38%**（F1 0.53–0.55）。由于缺乏领域深度知识或对微小术语差异敏感（如图 13 中将 *Variational Information Maximization* 与 *A variational approach to Information Maximization* 误判为无法推断），LLM 经常错误拒绝正确的引文；此外，`LLM-as-a-Judge` 默认待核验的参考片段已经就绪，无法处理需要主动跨源检索的场景。
- **痛点 2：前代引文归因智能体 `CiteAgent` 的检索动作存在严重瓶颈**。`CiteAgent`（Press et al., 2024）仅支持标题/摘要检索与整篇 PDF 下载解析（`read`），在真实场景中极易因 Semantic Scholar 缺少开放获取 PDF 或解析失败而报错（图 1），且整篇读入消耗 2–4 倍 Token；同时当初始摘录语境不足时，智能体无法主动获取源论文周边上下文。
- **痛点 3：单一“标准答案”假设脱离真实写作场景，且基准覆盖面窄**。CiteME 假设每条摘录仅对应唯一一篇正确引文，忽略了同等有效甚至证据更强的**替代引文（Alternative Citations）**，且样本局限于计算机科学短摘录，缺乏生物医学、物理/数学及长多引文段落的评测。

### 1.3 研究问题与核心贡献（Research Problem & Contributions）
- **核心研究问题（形式化定义）**：将引文评估重新建模为**引文归因对齐（Citation Attribution Alignment）**问题——给定 $N$ 条含缺失引文的摘录 $x_1, \dots, x_N$ 与候选论文池 $r_1, \dots, r_n$，构建智能体映射函数 $f_\theta$，既能精准匹配原论文标注的唯一标准引文 $y(x_i) = r^*$，也能命中人类专家标注的合理替代引文集合 $\hat{y}(x_i) = \{\hat{r}_1^*, \dots, \hat{r}_k^*\}$：
  $$\text{Acc}(f_\theta) = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[f_\theta(x_i) = y(x_i)], \quad \text{Agree}(f_\theta) = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[f_\theta(x_i) \cap \hat{y}(x_i) \neq \emptyset]$$
- **主要贡献**：
  1. **提出 `CiteGuard` 检索感知验证智能体**：扩展 3 个高效检索与语境获取动作（`find_in_text`、`ask_for_more_context`、`search_text_snippet`）并设计**迭代排除检索（Iterative Retrieval）**机制，突破 PDF 访问限制、大幅降低 Token 开销，并支持输出多篇合理替代引文。
  2. **补充人类替代引文标注与跨领域基准 `CiteMulti`**：对 CiteME 收集专家双人独立标注的替代引文真值（标注一致率 72.7%），并新建含 50 条样本的 **CiteMulti** 基准（涵盖 CS 长多引文段落、PubMed 生物医学、arXiv 物理与数学）。
  3. **逼近人类水平且具备极高性价比**：在 CiteME 上同底座 GPT-4o 较 CiteAgent 提升约 **+10pp**（45.1% vs 35.4%），搭配 DeepSeek-R1 达 **68.1%**（人类 69.2%），单条引文 API 成本仅 **\$0.005**；在跨领域、对比 AI2 Paper Finder 以及迁移至 arXiv 后端时均展现出良好鲁棒性与可移植性。

---

## 二、方法详解（Methodology）

### 2.1 输入是什么（Input）
- **输入数据类型与形态**：纯文本多轮 ReAct 交互序列，包括：
  1. **系统提示（System Prompt，图 5）**：任务说明、6 种工具动作的定义与 JSON 格式约束（`reason` + `action`）、检索优化启发式策略（如聚焦紧邻 `[CITATION]` 前的局部概念、使用约 3 个基础词形的精简关键词、常规检索失败时切换全文片段检索），以及新增动作的 Few-shot 示范（图 6–8）。
  2. **目标论断摘录 $x_i$**：含 `[CITATION]` 占位符的论文片段，及所属源论文 $S$ 的元信息（供 `ask_for_more_context` 调用）。
  3. **动态环境观测（Observation）**：每轮调用 Semantic Scholar API（或迁移实验中的 arXiv API）返回的论文列表、正文匹配片段或源论文扩展段落。
- **输入构造与预处理**：
  - 在离线评测中，调用 `ask_for_more_context` 时系统自动返回源论文 $S$ 中包含该摘录的完整段落窗口 $\{q_{i-3}, \dots, q_{i+3}\}$（并保持目标引文处于掩码状态，防泄露）；在实际写作辅助场景下则由人类作者补充上下文。
  - 在迭代多轮检索中，已选定论文集合 $E_k$ 会被动态从检索库 $D$ 中排除（$D_k = D \setminus E_{k-1}$）。

### 2.2 整体处理流程（Overall Pipeline）
CiteGuard 延续 ReAct“思考（Thought）$\rightarrow$ 单一 JSON 动作（Action）$\rightarrow$ 观测（Observation）”的闭环范式，以 6 种细粒度检索动作替代 CiteAgent 笨重的整篇 PDF 读取，并在外层套用迭代排除循环以推荐多篇互补或替代引文。

```mermaid
flowchart LR
    A["输入: 系统提示 + 含 CITATION 摘录 + 源论文索引"] --> B["LLM 推理生成: Thought + JSON Action"]
    B --> C{"选择 6 类动作之一"}
    C -- "语境不足" --> D["ask_for_more_context: 获取源论文周边段落"]
    C -- "标题/摘要检索" --> E["search_relevance / search_citation_count (排除已选集 E)"]
    C -- "绕过 PDF 搜正文" --> F["search_text_snippet: 全库论文正文片段检索"]
    C -- "指定论文定位" --> G["find_in_text: 指定论文全文内关键词检索"]
    D --> B
    E --> B
    F --> B
    G --> B
    C -- "证据充分" --> H["select(paper_id): 输出本轮推荐论文 P(k)"]
    H --> I{"是否继续迭代推荐替代引文?"}
    I -- "是: 更新排除集 E <- E U {P(k)}" --> B
    I -- "否 / 达动作上限拒答" --> J["输出最终最佳匹配与候选替代引文列表"]
```

1. **阶段一：语境澄清与多策略检索（Context Elicitation & Search）**
   - 继承 CiteAgent 的 `search_citation_count`（按引用量排序）与 `search_relevance`（按相关性排序），在标题与摘要字段检索。
   - **新增 `ask_for_more_context`**：当原始摘录过短或存在指代歧义时，主动拉取源论文周边上下文 $\{q_{i-3}, \dots, q_{i+3}\}$ 以明确引文指向对象。
   - **新增 `search_text_snippet`**：直接在数据库 $D$ 所有论文的正文片段中检索关键词。其两大核心优势在于：（1）能命中标题和摘要中未显式提及的方法/实验细节；（2）**无需下载和解析 PDF**，彻底绕过 Semantic Scholar 开放获取 PDF 缺失或解析报错问题。
2. **阶段二：轻量级文内精定位（Targeted In-Paper Verification）**
   - **新增 `find_in_text(q, P)`**：在指定候选论文 $P$ 的全文中按关键词检索最相关片段，取代 CiteAgent 直接把整篇论文塞入上下文的 `read` 动作，在大幅节省 2×–4× Token 的同时完成精准证据核验。
3. **阶段三：选定与迭代排除检索（Selection & Iterative Retrieval）**
   - 确认证据后执行 `select(P)` 结束本轮，将选中论文 $P^{(k)}$ 加入排除集 $E_k \leftarrow E_{k-1} \cup \{P^{(k)}\}$。
   - 若需发掘多篇替代引文，下一轮所有检索动作均在过滤后的数据库 $D_k = D \setminus E_{k-1}$ 上执行（$\text{Search}_c^{\neg E}, \text{Search}_r^{\neg E}, \text{Search}_{\text{sni}}^{\neg E}$）；若无更多合理文献，智能体在达到动作上限后主动拒绝推荐。

### 2.3 预测目标是什么（Prediction Target & Objective）
- **模型预测目标（Prediction Target / Output）**：单轮运行输出最匹配摘录论断的**唯一论文 ID**（`paper_id`）；多轮迭代运行输出由主推荐与多篇**合理替代引文**构成的候选集合 $\{P^{(1)}, \dots, P^{(k)}\}$。
- **训练目标与损失函数（Training Objective / Loss）**：**免训练（Training-free）智能体框架**。直接基于现成的闭源与开源大语言模型（非推理与推理模型均可）结合工具调用接口与 Prompt 工程实现，不进行模型参数微调，无训练损失函数。
- **推理阶段输出方式（Inference）**：沿用 CiteAgent 的超参数设定（如相同 temperature），每轮自回归生成包含思考与单步动作的 JSON 响应并交由检索后端执行，直至触发 `select` 或达到动作步数上限；CiteME 报告 5 次独立运行均值与标准差，CiteMulti 报告 3 次独立运行均值。

---

## 三、实验设计与结果分析（Experiments）

### 3.1 数据集详情（Datasets）

| 数据集名称 | 领域 / 来源 | 规模（样本/节点/文档数） | 数据形态（具体长什么样子：输入与标注形式） | 划分方式（Train / Val / Test） |
| :--- | :--- | :--- | :--- | :--- |
| `CiteME`（Press et al., 2024 + 本文新增难度分级与替代引文标注） | 计算机科学（CV、NLP、算法、理论） | **130 条**摘录；按 5 模型单次运行共识划分为 4 个难度层：Easy (22)、Medium (46)、Medium-Hard (39)、Hard (23) | 每条含 1 个 `[CITATION]` 的短摘录；原标注为唯一标准引文 $r^*$；本文额外邀请 $\ge 2$ 名 CS 研究生专家从相关性与充分性两维度独立标注合理替代引文集 $\hat{y}(x_i)$（标注者一致率 **72.7%**） | 纯测试基准（无 Train/Val 划分） |
| `CiteMulti`（本文新构建） | 跨领域（CS 长段落 + 生物医学 + 物理与数学），源自 CS 论文、PubMed 与 arXiv | 共 **50 条**样本：10 条 CS 长多引文段落 + 20 条生物医学（癌症、流行病学、微生物组等，均人工核验 Semantic Scholar 可检索性）+ 20 条物理与数学摘录 | 生物医学与物理/数学为单缺失引文摘录；CS 长段落包含多处引文上下文，检验长语境与跨学科鲁棒性 | 纯测试基准（无 Train/Val 划分） |

> 补充说明：为排除数据污染（模型凭记忆直接背出答案）的疑虑，作者在附录 B 手工核查了成功短轨迹（图 9、10），确认智能体并非提前知道目标标题，而是从摘录中抽取技术实体（如 `"transductive bandits"`）构造通用检索词后从结果中筛选。

### 3.2 评估指标（Evaluation Metrics）

| 指标名称 | 方向（↑/↓） | 计算口径 / 具体含义 | 评估维度 |
| :--- | :---: | :--- | :--- |
| `Accuracy / Oracle-in-Set@1 (%)` | ↑ | 单轮输出精确命中基准原始标注引文的比例（CiteME 取 5 次运行均值 $\pm\sigma$，CiteMulti 取 3 次均值） | 原始引文归因准确性 |
| `Oracle-in-Set@k (%)` | ↑ | 多次运行生成的 Top-$k$（如 @5、@10）推荐集合中包含原始标准引文的比例 | 候选召回覆盖率 |
| `Agreement@1 / Agreement@5 (%)` | ↑ | 智能体推荐结果与人类专家标注的“合理替代引文集 $\hat{y}(x_i)$”存在交集的比例（公式 2） | 人类对齐度与替代引文质量 |
| `Bayesian Paired Comparison` | $\Delta > 0, P \to 1$ | 基于单次运行逐样本正误结果计算的贝叶斯配对准确率差 $\Delta$ Acc、后验概率 $P(\Delta>0)$ 与 95% 置信区间 | 模型间优势的统计显著性 |
| `Avg. Tokens & Avg. Cost / Sample ($)` | ↓ | 单条引文平均输入/输出 Token 数及对应 API 调用费用（美元） | 推理效率与经济可行性 |

### 3.3 对比基线与实验设置（Baselines & Setup）
- **对比基线（Baselines）**：
  - `CiteAgent + GPT-4o`（Press et al., 2024，本文在相同设定下复现 5 次运行均值为 **35.4% ± 2.3%**）。
  - `AI2 Paper Finder (2025)`（学术文献检索排序引擎，Top-1 准确率 38.5%，Top-10 准确率 60.0%）。
  - `Human`（CiteME 人类专家基线，表 2 记 69.2%）。
  - `ChatGPT-4o LLM-as-a-Judge`（引言动机审计，表 1）。
- **测试模型底座（闭源 + 开源、非推理 + 推理）**：`GPT-4o`（OpenAI）、`Gemini-2.0-Flash`（Google 免费层）、`Kimi-K2`（1T/30B，Together AI）、`Qwen3`（235B/22B，Together AI）与推理模型 `DeepSeek-R1`（671B/37B，DeepSeek API）。
- **检索后端与算力**：默认使用 Semantic Scholar API，另在 §5.8 迁移至 arXiv API（因接口限制关闭引用量排序与片段检索）；算力依托 API 调用及 William & Mary Research Computing / NCSA DeltaAI。

### 3.4 主要实验结论与消融分析（Main Results & Ablations）
- **主实验结果（CiteME，表 2、表 3、表 5）**：
  - **同底座大幅超越 CiteAgent**：在均使用 GPT-4o 时，CiteGuard 达 **45.1% ± 2.7%**，较 CiteAgent（35.4% ± 2.3%）绝对提升 **+9.7pp**（贝叶斯配对 $\Delta=+8.46\%, P(\Delta>0)=0.98$）。
  - **开源强模型逼近人类水平**：`CiteGuard + DeepSeek-R1` 达到 **68.1% ± 5.8%**，几乎追平人类专家 **69.2%**（在 Easy/Medium/Med-Hard 难度上分别达 95.5% / 87.0% / 71.8%，后验概率 $P(\Delta>0) \ge 0.99$ 显著优于其余所有模型）；`Kimi-K2` 达 **59.7% ± 2.1%**，`Qwen3` 达 **53.1% ± 3.5%**，`Gemini-2.0-Flash` 为 **34.2% ± 2.7%**。
  - **高质量替代引文推荐（表 5）**：在人类专家对齐指标上，`Kimi-K2` 取得最高的 **Agreement@5 = 87.8%**（Agreement@1 = **71.6%**），`DeepSeek-R1` 达 **Agreement@1 = 71.6% / Agreement@5 = 82.6%**（Oracle-in-Set@5 = **76.9%**）；人工分析表明 CiteGuard 具备传统检索系统缺乏的**回溯推理（Backward Reasoning，追踪同作者更早期基础工作）**与**横向推理（Lateral Reasoning，发掘等价相关工作）**能力。
  - **跨领域与长段落泛化（CiteMulti，表 4，Kimi-K2）**：CiteGuard 总体达 **42.6%** 优于 CiteAgent 的 **39.6%**（生物医学 28.3% vs 26.6%、CS 长段落 46.6% vs 40.0%、物理与数学 55.0% vs 52.5%）。
  - **碾压专业检索器（表 10）**：`CiteGuard + DeepSeek-R1` 的 **Top-1（65.4%）** 甚至比 `AI2 Paper Finder` 的 **Top-10（60.0%）** 还高出 5.4 个百分点，Top-10 更达 **84.6%**。
- **消融实验与成本分析**：
  - **新增动作消融（表 7、表 9，Kimi-K2）**：CiteAgent 基线 36.2% $\rightarrow$ 仅加 `ask_for_more_context` 升至 **53.1%** $\rightarrow$ 仅加 `search_text_snippet` 升至 **57.7%**（单项增益最大）$\rightarrow$ 两者同时启用达 **59.7%**，证实两动作高度互补；从完整版中移除 `ask_for_more_context` 掉点 2%（59.7% $\rightarrow$ 57.7%）。
  - **多轮迭代增益（表 6，Kimi-K2）**：迭代次数从 1 $\rightarrow$ 2 $\rightarrow$ 3 时，准确率依次跃升 **60.0% $\rightarrow$ 70.0% (+10.0%) $\rightarrow$ 75.4% (+5.4%)**。
  - **文内检索 vs 整篇阅读（表 8，Kimi-K2）**：用整篇 `read` 替换 `find_in_text`，准确率虽小幅提升 **+3.07%**（60.0% $\rightarrow$ 63.1%），但平均 Token 消耗翻倍以上（**15,451 $\rightarrow$ 33,545**，在 GPT-4o 个案中甚至达 4 倍：19,182 vs 75,900），凸显了 `find_in_text` 在预算受限场景下的高性价比。
  - **推理 vs 非推理模型（§5.5，图 4）**：推理模型（DeepSeek-R1）倾向于不断自我质疑并拆解论断细节，非推理模型（Kimi-K2）决策更果断；两者均能输出经人类认可的有效引文，说明 CiteGuard 并不强依赖推理模型。
  - **API 成本极低（表 11）**：性能最强的 `DeepSeek-R1` 平均每条引文仅耗 15,005 输入 + 1,771 输出 Token，API 费用约 **\$0.005/条**（远低于 GPT-4o 的 **\$0.12/条**，相较前代 CiteAgent 的 ~\$1.2/条实现数量级降本）。
  - **检索后端可移植性（表 12）**：将后端从 Semantic Scholar 换为功能受限的 arXiv API（DeepSeek-R1）后，总体准确率从 68.1% 降至 **43.1%**（但在 Hard 难度上 arXiv 反而以 21.7% 高于 Semantic Scholar 的 15.2%），证明动作空间可跨库迁移但受限于底层检索 API 能力。
- **作者承认的局限性**：当前实现强绑定 Semantic Scholar API 的收录范围与检索管线；尚未在超小参数开源模型（<1B）上验证；仍可能继承 LLM 固有的地理与语言偏见（对低引或非英语文献覆盖不足）。

---

## 四、个人思考与毕业论文关联（Thesis Relevance）

- **毕业论文对应位置**：
  - **第二章（相关工作 / 基于 LLM 智能体的引文推荐与忠实归因演进）**：与此前精读的 *CiteME*（NeurIPS 2024）构成完美的**两代演进脉络**——从 `CiteAgent`（GPT-4o 35.4%，耗时 ~83s、成本 ~\$1.2/条）到 `CiteGuard`（DeepSeek-R1 68.1% 逼近人类 69.2%，成本降至 \$0.005/条），直观展示了“动作空间工程（全文片段检索 + 文内关键词定位 + 语境追问）+ 开源推理模型”在开放式引文归因上的巨大飞跃。
  - **实验评测与多候选合理性讨论**：本文对 `CiteME` “单一真值假设”的反思（提出 `Agreement@k` 与合理替代引文集）以及对 `LLM-as-a-Judge` 低召回缺陷的实证（表 1），非常适合在毕业论文的评测指标设计或误差分析章节引用。
- **可借鉴之处**：
  1. **用“正文片段检索 + 文内关键词检索”替代“整篇长文本塞入”**：这一工程洞察极其扎实——既绕过了 PDF 解析失败的顽疾，又把 Token 成本砍掉一半以上，同时显著提升了准确率。在设计任何涉及学术全文核验的 RAG 或重排系统时，都应优先采用 snippet-level / chunk-level 精准检索而非暴力长上下文。
  2. **迭代排除检索（Exclusion Set $E_k$）生成多候选推荐**：传统单步 Top-1 Agent 难以满足写作时的多文献参考需求，通过动态维护排除集 $D_k = D \setminus E_{k-1}$ 实现多轮发掘替代引文，可作为连接“精准溯源 Agent”与“Top-K 引文推荐”的优雅桥梁。
  3. **从“精确匹配单一标签”拓展到“等价证据对齐（Agreement）”**：在引文推荐数据集（如 `ACL-200`、`FullTextPeerRead`）中，模型推荐出与原作者所引论文**功能等价甚至更新/更权威的替代文献**，在传统离线 Recall@K 下会被误判为错例；本文的“相关性 + 充分性”双轴人工评估口径为论文的 Case Study 提供了很好的论证框架。
- **批判性思考与可改进点**：
  1. **仍高度依赖外部黑盒检索 API 的召回上限**：当底层从 Semantic Scholar 切换为 arXiv 时，同一模型准确率骤降 25 个百分点（68.1% $\rightarrow$ 43.1%），说明 CiteGuard 的上限仍被底层搜索引擎锁死；若能将学术专用稠密检索器（如 *SPECTER2*、*SemCSE-Multi*）与引文图结构（如异构图 GNN 捕获的共引/引用链关系）封装为智能体的内置工具，有望在 Hard 样本（目前仅 15.2%）上取得进一步突破。
  2. **评估时 `ask_for_more_context` 的理想化设定**：离线评测直接无损返回源论文的周边段落，在真实写作草稿场景下用户可能尚未写出完整上下文，且论文未统计多轮迭代检索的端到端延迟（Wall-clock latency），实时交互体验仍有待验证。
  3. **与 *Authority Bias*（EMNLP 2026）的交叉警示**：CiteGuard 默认保留了 `search_citation_count` 按引用量排序的动作，且其回溯/横向推理容易倾向高引经典论文；结合此前精读的 *Authority Bias* 结论，未来在设计引文验证智能体时需警惕高引偏见对新兴论文（Emerging Papers）的抑制。
