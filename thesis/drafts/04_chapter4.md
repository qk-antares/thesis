## 第 4 章 引用意图引导的学术文献推荐模型

第 3 章提出的 TNPR 模型将静态文本语义与连续时间动态引文网络演化融为一体，产出兼具内容判别力与时间因果性的文献表示 $\mathbf{z}_n(t)$。以此动态表示作为文献库候选底座，本章进一步面向科研写作过程中的实际文献检索需求，构建支持局部精确引用与全局多元参考的推荐模型。在真实学术写作中，科研人员选引文献不仅关注主题词与语义近似度，还高度依赖“由核心关键工作顺藤摸瓜追溯参考文献”的引文探索习惯，以及当前写作位置的特定引用目的。为此，本章提出一种**引用意图引导的学术文献推荐模型（Intent-Guided Paper Recommendation，简称 IGPR）**。模型构建“层次化向量召回—意图引导图搜索扩充—证据增强大模型编号重排”三阶段流水线：通过统一查询编码与伪查询重建完成跨任务种子筛选，依据局部单意图与全局多意图分流在因果受限引文子图上扩充候选并绑定历史施引证据，最终借助 LoRA 微调大语言模型对有限候选编号执行列表式精排。本章以下阐述研究动机（4.1 节）、形式化定义与总体架构（4.2 节）及三阶段核心模块设计（4.3 节），实验分析将在 4.4 节给出。

### 4.1 研究动机

文献推荐按写作粒度可分为面向特定引文占位符的局部文献推荐（Local Citation Recommendation）与面向整篇待写文稿的全局文献推荐（Global Citation Recommendation）[@He2010ContextAware;@Dai2018GlobalCitation]。以 HAtten 为代表的双塔局部预取-精排框架[@Gu2022HAtten]以及依托预训练表示做稠密检索的方法，均可在向量空间内快速匹配主题近似文献；近年的生成式检索增强工作（如 CiteBART[@Celik2025CiteBART] 和 CiteRAG[@Zheng2026CiteRAG]）则进一步利用语言模型直接生成或整合推荐列表。然而，将现有推荐范式直接部署于大规模时序演化的真实引文网络时，仍面临两方面深层制约：

（1）**现有推荐范式忽视学者真实写作中的共生引用规律与细粒度引用意图。** 学者撰写论文时往往呈现“先锁定少数高相关核心文献，再集中浏览并引用这些核心文献自身所引重要参考文献”的共生引用行为（Symbiosis）[@Goyal2024SymTax]。仅依赖单阶段双塔余弦匹配容易漏掉大量虽与局部引文句用词不全重叠、但处于核心文献引用链关键位置的基石研究；即便部分工作尝试引入图传播或邻域扩充，如 SymTax 直接按 1 跳出度共引频次展开候选集[@Goyal2024SymTax]，或 HippoRAG 借助个性化 PageRank（PPR）在知识图谱上做无偏拓扑扩散[@JimenezGutierrez2024HippoRAG]，均忽略了每条引文边所承载的具体施引语境与学术功能区分。实证表明，无关系语义约束的拓扑扩散会引入大量无关邻接噪声[@JimenezGutierrez2024HippoRAG;@JimenezGutierrez2025HippoRAG2]；历史施引原句则能为判断文献实际用途提供高价值可解释依据[@GhoshRoy2024ILCiteR]。另一方面，局部推荐在特定上下文句中通常承载单一明确的引用目的（如补充理论背景、指明采用方法或对比实验结果），而仅输入标题与摘要的全局推荐则隐含涵盖全篇背景梳理、方法借鉴与基线比较的多元参考需求。若缺失显式的单/多意图区分机制，全局检索扩充极易向某一局部高密度引用簇塌缩，失去文献综述与基线对照的完备性。

（2）**大模型直接生成文献标题易产生引文幻觉，且传统重排缺失图结构施引证据支撑。** 随着大语言模型在学术检索中的应用深化，端到端序列生成方法尝试由模型直接自回归输出推荐论文标题[@Celik2025CiteBART;@Zheng2026CiteRAG]。但在单卡受限参数规模下（如 4B–8B 量级），直接从开放词表中自由生成较长学术论文标题极易出现作者年份张冠李戴、标题拼写失真甚至虚构不存在文献等“引文幻觉”问题[@Zheng2026CiteRAG;@Press2024CiteME]。此外，传统基于 Cross-Encoder 的重排器或仅喂入摘要文本的微调大模型，往往只审视查询与候选摘要的字面相关性，缺乏“候选文献是通过哪条引文路径被发现、其他学者此前在何种语境下引用了它”的图检索证据支撑，难以准确裁决语义相近但学术角色迥异的候选文献（如提出原算法的论文与仅使用该算法的实证论文）[@Choi2026CiteGuard]。

围绕上述痛点，本章设计提出 IGPR 推荐模型：在召回层以统一层次化编码器适配局部/全局两种查询输入并复用第 3 章输出向量 $\mathbf{z}_n(t_q)$，借伪查询重建补齐引文向量的指向性；在扩充层结合 `SciCite` 引用意图分布与历史施引句语义执行时间因果受限图搜索，并为局部与全局任务分别设计精确单意图扩散与显式多意图分流机制；在重排层将搜索路径与匹配施引原句注入微调大语言模型 Prompt 中执行受限编号列表重排，在消除标题幻觉的同时实现细粒度可解释排序。

### 4.2 问题描述与模型架构

#### 4.2.1 问题描述

延续第 3 章对连续时间动态引文网络 $\mathcal{G} = \{x_i^t\} \cup \{e_{ij}^t\}$ 及时刻 $t_q$ 融合文献表示 $\mathbf{z}_n(t_q) \in \mathbb{R}^d$ 的定义，本章对统一查询推荐任务给出如下形式化表述。

> **定义 4.1（意图引导的统一文献推荐）** 给定在查询时刻 $t_q$ 提交的学术写作查询 $x$ 与截止时刻 $t_q$ 前可见的历史引文网络 $\mathcal{G}_{\mathrm{cite}}^{< t_q} = (\mathcal{V}_{< t_q}, \mathcal{E}_{< t_q})$（其中每条已知有向引文边 $e=(u, v) \in \mathcal{E}_{< t_q}$ 附带历史施引句 $c_{u\to v}$ 及施引发生时间 $t_u < t_q$）。查询输入依推荐模式采取统一结构 $x = (T_x, A_x[, C_x])$：
> - **局部文献推荐模式**：$x_{\text{local}} = (T_x, A_x, C_x)$，同时包含待写稿件的标题 $T_x$、摘要 $A_x$ 以及待插引用标记 `[ref]` 所在的局部上下文句段 $C_x$；
> - **全局文献推荐模式**：$x_{\text{global}} = (T_x, A_x)$，仅包含待写稿件的标题 $T_x$ 与摘要 $A_x$。
>
> 模型旨在从历史候选文献全集 $\mathcal{V}_{< t_q}$ 中检索、扩充并排序生成长度为 $K$ 的有序推荐文献列表 $\hat{\mathcal{Y}}(x) = (v_1, v_2, \dots, v_K) \subseteq \mathcal{V}_{< t_q}$，并在不构造虚构条目的前提下，使高相关性且契合当前单意图或多意图需求的真实文献尽可能靠前排列：
> $$
> \hat{\mathcal{Y}}(x) = g_{\Phi}\bigl(x,\,\{\mathbf{z}_n(t_q)\}_{n\in\mathcal{V}_{< t_q}},\,\mathcal{G}_{\mathrm{cite}}^{< t_q};\, t_q\bigr).
> \tag{4-1}
> $$
> 其中，$\Phi$ 为本章三阶段推荐架构的全部可学习参数。

表 4-1 汇总了本章所用核心数学符号及其含义（第 3 章沿用符号保持原有定义不变）。

**表 4-1 第 4 章核心数学符号及含义**

| 符号 | 含义说明 |
| :--- | :--- |
| $x = (T_x, A_x[, C_x])$ | 统一文献推荐查询样本（局部模式含上下文 $C_x$，全局模式仅含标题与摘要） |
| $\mathbf{u}_x^{(T)},\ \mathbf{u}_x^{(A)},\ \mathbf{u}_x^{(C)}$ | 查询端冻结段落编码器提取的标题、摘要与局部上下文 768 维字段向量 |
| $\mathbf{h}_x \in \mathbb{R}^d,\ \mathbf{q}_x \in \mathbb{R}^{d_1}$ | 查询文档级层级融合表征与投影至向量召回空间的查询向量 |
| $\mathbf{c}_n,\ \mathbf{p}_n \in \mathbb{R}^{d_1}$ | 第 3 章融合表示 $\mathbf{z}_n(t_q)$ 经线性映射的候选向量与伪查询重建向量 |
| $V_{K_1}(x),\ E_{K_2}(x)$ | 阶段一召回 Top-$K_1$ 种子文献集与阶段二图扩充剪枝保留的 Top-$K_2$ 候选集 |
| $\mathbf{I}_e \in \Delta^3,\ \mathbf{e}_{\text{cite}}(e)$ | 离线预计算的历史引文边 $e$ 的 3 类软引用意图概率分布与施引句向量 |
| $\mathbf{I}_q,\ \{\mathbf{I}_q^{(m)}\}_{m=1}^M$ | 局部查询单意图分布向量与全局模式构造的 $M$ 个互补引用意图原型向量 |
| $w(q, e),\ S_{\mathrm{exp}}(v)$ | 意图与语义联合驱动的边搜索权重与图扩充融合排序得分 |
| $p_{\text{path}},\ c_{\text{cite}}$ | 阶段二为候选文献绑定的最优引文搜索路径与匹配历史施引句证据 |
| $\mathcal{L}_{\mathrm{recall}},\ \mathcal{L}_{\mathrm{rank}}$ | 阶段一对比-重建联合召回损失与阶段三基于编号序列的大模型列表重排损失 |

#### 4.2.2 模型架构

围绕统一处理局部与全局查询并充分发挥引文网络多跳证据价值，本章设计如图 4-1 所示的 IGPR 三阶段渐进式推荐架构：

![IGPR 整体模型架构](figures/fig_4_1_igpr_architecture.drawio.png)

*图 4-1 IGPR 整体模型架构*

（1）**阶段一：层次化查询编码与伪查询向量召回**。查询侧采用与第 3 章同构的“冻结 SciBERT 段落级编码—可训练文档级层级融合”结构，统一吸收 3 字段局部查询或 2 字段全局查询并投影至召回向量 $\mathbf{q}_x$；候选侧直接消费第 3 章生成的时序融合向量 $\mathbf{z}_n(t_q)$（不再重复执行类似 LitFM 原版的 1 层邻域均值聚合，以消除跨章节双重邻域平滑与时序混淆）[@Zhang2025LitFM]，通过候选线性映射 $\mathbf{c}_n$ 与伪查询重建头 $\mathbf{p}_n$ 构建定向相似度检索，联合 InfoNCE 对比损失与 $\ell_1$ 重建损失优化后筛出 Top-$K_1$ 种子集合 $V_{K_1}(x)$。

（2）**阶段二：引用意图引导的图搜索扩充**。离线阶段采用微调后的 SciBERT 引用意图分类器预先为历史引文网络每条边标注 3 类软意图分布 $\mathbf{I}_e$ 与施引句语义向量 $\mathbf{e}_{\text{cite}}(e)$[@Cohan2019SciCite]；在线检索时以 $V_{K_1}(x)$ 为起点在仅含 $t_u < t_q$ 因果合法边的局部引文子图上开展 1–2 跳扩散。针对局部查询实时预测唯一意图 $\mathbf{I}_q$ 执行精确单路扩充；针对全局查询则显式构造多类互补意图原型 $\{\mathbf{I}_q^{(1)}, \dots, \mathbf{I}_q^{(M)}\}$ 分流扩散后归并去重，最终剪枝输出 Top-$K_2$（$K_2=20$）候选集 $E_{K_2}(x)$ 及绑定路径与施引句证据。

（3）**阶段三：证据增强的大模型编号重排**。将查询文本、意图引导信息与 Top-$K_2$ 候选的编号、标题、摘要、搜索路径及匹配历史施引句共同组装为结构化 Prompt，输入经 QLoRA/LoRA 列表式指令微调的 Qwen2.5-7B 大语言模型，输出严格限定在给定候选序号集内的 JSON 排序结果，并在推理端对偶发遗漏编号按阶段二得分顺延补齐，从输出空间上彻底消除论文标题幻觉。

### 4.3 引用意图引导的学术文献推荐

#### 4.3.1 层次化查询编码与向量召回

阶段一负责从百万级动态文献库中以毫秒级延迟定位初始高质量种子集 $V_{K_1}(x)$。针对局部输入（包含短核心标题、较长摘要及聚焦特定引用的局部上下文句）与全局输入（仅含标题和摘要）在字段粒度与数量上的差异，查询侧沿用与第 3 章 3.3.1 节兼容的分层注意力文档编码范式[@Gu2022HAtten]，避免简短上下文句被长篇摘要文本掩盖，并在共享投影空间下与第 3 章输出的候选表示 $\mathbf{z}_n(t_q)$ 实现精准检索对齐。

**（1）多粒度查询侧层次化编码**

设查询 $x$ 对应的有效字段集合在局部模式下为 $\mathcal{F}(x_{\text{local}}) = \{T_x, A_x, C_x\}$（$|\mathcal{F}| = 3$），在全局模式下为 $\mathcal{F}(x_{\text{global}}) = \{T_x, A_x\}$（$|\mathcal{F}| = 2$）。对于任一查询字段 $F_k \in \mathcal{F}(x)$，首先送入与第 3 章共享权重的冻结 SciBERT 段落级编码器提取词元末层隐状态并做掩码平均池化[@Beltagy2019SciBERT]：

$$
\mathbf{u}_x^{(k)} = \frac{1}{|F_k|}\sum_{r=1}^{|F_k|} \operatorname{SciBERT}(F_k)_r \in \mathbb{R}^{768},\qquad k \in \mathcal{F}(x).
\tag{4-2}
$$

随后为每个存在字段叠加可学习的查询字段类型嵌入 $\mathbf{e}_{q,\text{type}}^{(k)} \in \mathbb{R}^{768}$（区分“标题”“摘要”与“局部引用上下文”三类功能位置），堆叠为变长字段序列矩阵 $\mathbf{U}_x^{(0)}$ 并经可训练单层文档级 Transformer 与多头注意力池化输出查询文档表征 $\mathbf{h}_x \in \mathbb{R}^d$：

$$
\tilde{\mathbf{u}}_x^{(k)} = \mathbf{u}_x^{(k)} + \mathbf{e}_{q,\text{type}}^{(k)},\qquad
\mathbf{U}_x^{(0)} = \Bigl[\tilde{\mathbf{u}}_x^{(k)}\Bigr]_{k\in\mathcal{F}(x)} \in \mathbb{R}^{|\mathcal{F}(x)|\times 768},
\tag{4-3}
$$

$$
\mathbf{h}_x = \mathbf{W}_{\text{pool}}^{q} \operatorname{MultiHeadPool}\Bigl(\operatorname{TransformerLayer}\bigl(\mathbf{U}_x^{(0)}\bigr)\Bigr) + \mathbf{b}_{\text{pool}}^{q} \in \mathbb{R}^{d},\qquad
\mathbf{q}_x = \mathbf{W}^{q}\mathbf{h}_x + \mathbf{b}^{q} \in \mathbb{R}^{d_1}.
\tag{4-4}
$$

其中，$\mathbf{W}_{\text{pool}}^q, \mathbf{b}_{\text{pool}}^q$ 与 $\mathbf{W}^q \in \mathbb{R}^{d_1 \times d}, \mathbf{b}^q \in \mathbb{R}^{d_1}$ 分别为查询池化与召回空间投影参数矩阵与偏置，$d_1$ 为向量检索子空间维度。局部上下文在输入长度动态变化时直接通过字段序列长度 $|\mathcal{F}(x)| \in \{2, 3\}$ 无缝切换，无需为局部与全局任务分别维护两套独立参数模型。

**（2）候选投影、伪查询重建与联合对比训练**

传统的双塔语义检索假设施引查询与被引文献处于对称相似空间，然而在真实引文关系中，“施引论文提出的查询诉求”与“被引论文自身摘要陈述”存在显著的表达视角不对称（Asymmetry）[@Zhang2025LitFM]。LitFM 通过对候选表示追加邻域聚合与伪查询重建网络（Pseudo-Query Reconstruction）显著缓解了这一检索鸿沟。由于本章输入候选 $\mathbf{z}_n(t_q)$ 已在第 3 章经历完整的双向消息传递、GRU 记忆演进与多层时序图注意力汇聚，本身即融合了内容语义与时序结构邻域，因此本章直接对 $\mathbf{z}_n(t_q)$ 实施线性任务投影得到 $\mathbf{c}_n \in \mathbb{R}^{d_1}$，不再重复叠加图均值聚合操作，进而通过两层 MLP 重建器预测“理想潜在施引查询”的伪查询嵌入 $\mathbf{p}_n \in \mathbb{R}^{d_1}$：

$$
\mathbf{c}_n = \mathbf{W}^c \mathbf{z}_n(t_q) + \mathbf{b}^c \in \mathbb{R}^{d_1},\qquad
\mathbf{p}_n = \operatorname{MLP}_{\mathrm{re}}(\mathbf{c}_n) \in \mathbb{R}^{d_1}.
\tag{4-5}
$$

其中，$\mathbf{W}^c \in \mathbb{R}^{d_1 \times d}$、$\mathbf{b}^c \in \mathbb{R}^{d_1}$ 为候选投影参数。推理与训练召回阶段的检索匹配得分定义为查询向量与候选“投影-伪查询”联合向量的余弦相似度，进而取出得分前 $K_1$ 的文献构成种子集 $V_{K_1}(x)$（默认配置 $K_1 \in \{50, 100\}$）：

$$
s_{\mathrm{rec}}(x, n) = \cos\bigl(\mathbf{q}_x,\ \mathbf{c}_n + \mathbf{p}_n\bigr),\qquad
V_{K_1}(x) = \underset{n \in \mathcal{V}_{< t_q}}{\operatorname{argtop}\,K_1}\, s_{\mathrm{rec}}(x, n).
\tag{4-6}
$$

为同步约束伪查询重建的几何朝向与跨空间判别边界，阶段一联合优化批次内对比损失 $\mathcal{L}_{\mathrm{nce}}$ 与面向真实施引论文表征的 $\ell_1$ 重建损失 $\mathcal{L}_{\mathrm{re}}$：

$$
\mathcal{L}_{\mathrm{recall}} =
-\sum_{(x, n^+)\in\mathcal{B}_q} \ln \frac{\exp\!\bigl(s_{\mathrm{rec}}(x, n^+) / \tau\bigr)}{\exp\!\bigl(s_{\mathrm{rec}}(x, n^+) / \tau\bigr) + \sum_{n^-\in\mathcal{N}_x^-} \exp\!\bigl(s_{\mathrm{rec}}(x, n^-) / \tau\bigr)}
+ \lambda_{\mathrm{re}} \sum_{(x, n^+)\in\mathcal{B}_q} \bigl\|\mathbf{v}_{x_{\text{paper}}} - \mathbf{p}_{n^+}\bigr\|_1.
\tag{4-7}
$$

其中，$\tau > 0$ 为温度系数，$\lambda_{\mathrm{re}}$ 为重建损失平衡超参，$n^+$ 为真实被引文献，$\mathcal{N}_x^-$ 为包含同批次难负例与 $t < t_q$ 时刻合法可见负例的负样本集；$\mathbf{v}_{x_{\text{paper}}} = \operatorname{sg}(\mathbf{W}^q \mathbf{h}_{x_{\text{paper}}} + \mathbf{b}^q)$（$\operatorname{sg}$ 为停止梯度算子）表示由真实施引篇标题摘要编码投影所得的目标查询空间向量，从而直接监督正例候选的 $\mathbf{p}_{n^+}$ 逼近潜在引用者的语义诉求。训练阶段计算 $\mathbf{z}_n(t_q)$ 时严格剔除查询文章与正例间的真值引用连边，杜绝未来边信息泄露。

#### 4.3.2 引用意图引导的图搜索扩充

阶段一筛选的种子集 $V_{K_1}(x)$ 虽然具备较高主题近似度，但仍难以仅凭文本向量的近邻搜索覆盖“通过核心方法溯源或沿关键对比脉络发现”的多跳潜在引用文献[@Goyal2024SymTax]。同时，学术网络若采用盲目 1 跳频次扩展或无边语义区分的 PPR 扩散，往往引入大量泛泛背景综述或主题偏离边[@JimenezGutierrez2024HippoRAG]。为此，本节设计如图 4-2 所示的引用意图引导图搜索扩充模块，利用历史边级引用意图与施引句原句语义同时驾驭局部单一意图精搜与全局多意图多元扩充。

![引用意图引导的局部/全局图搜索扩充机制](figures/fig_4_2_intent_graph_expansion.drawio.png)

*图 4-2 引用意图引导的局部/全局图搜索扩充机制*

**（1）离线边级引用意图与施引句语义索引**

借鉴 ILCiteR 利用历史施引原句提供细粒度对齐依据的思路[@GhoshRoy2024ILCiteR]与 SciCite 的三分类学术引用功能体系[@Cohan2019SciCite]，模型离线构建带权语义引文索引。首先利用在 SciCite 数据集（`Background` 背景介绍、`Method` 方法借鉴与 `Result Comparison` 结果对比 3 类标签）上微调的轻量 SciBERT 意图分类器，对引文网络中每条历史边 $e = (u, v)$ 附带的真实施引句 $c_{u\to v}$ 预计算连续 3 维软意图概率分布 $\mathbf{I}_e$ 与句级语义特征向量 $\mathbf{e}_{\text{cite}}(e)$：

$$
\mathbf{I}_e = \operatorname{softmax}\bigl(\operatorname{Classifier}_{\mathrm{SciCite}}(c_{u\to v})\bigr) \in \Delta^3,\qquad
\mathbf{e}_{\text{cite}}(e) = \operatorname{Pool}\bigl(\operatorname{SciBERT}(c_{u\to v})\bigr) \in \mathbb{R}^{768}.
\tag{4-8}
$$

所有 $\mathbf{I}_e$、$\mathbf{e}_{\text{cite}}(e)$、原始施引句 $c_{u\to v}$ 及施引节点时间戳 $t_u$ 均在离线入库阶段预计算归档，在线推荐时无需重新触发图级语言模型前向计算，显著控制图遍历延迟。

**（2）因果受限局部子图构建与意图边权度量**

在线推荐时刻 $t_q$，以种子文献 $s \in V_{K_1}(x)$ 为出发节点构建局部有向扩充子图 $\mathcal{G}_{\mathrm{sub}}(x)$。为兼顾文献回溯与共引启发并严格隔离时间未来信息，遍历遵循双向因果约束：第一类为**出边溯源路径（$s \to v$）**，即种子论文 $s$ 所引用的核心先驱文献 $v$，天然满足 $t_v \le t_s < t_q$（即 SymTax 所验证的高收益共生引文来源[@Goyal2024SymTax]）；第二类为**时间受限入边与共引路径（$u \to s,\ t_u < t_q$）**，即在时刻 $t_q$ 之前已发表、且曾经引用过种子文献 $s$ 的后续改进工作或综述论文 $u$（以及在 $u$ 的同一句中与 $s$ 共引的关联工作）。

在构建完毕的局部引文子图上，定义任意查询语义-意图对 $(q, \mathbf{I})$ 对候选边 $e = (u, v)$ 的引文匹配边权函数为施引句语义相似度与引用意图分布余弦一致性的凸组合：

$$
w\bigl(\mathbf{e}_q,\, \mathbf{I},\, e\bigr) = \alpha\,\cos\bigl(\mathbf{e}_q,\, \mathbf{e}_{\text{cite}}(e)\bigr) + (1 - \alpha)\,\cos\bigl(\mathbf{I},\, \mathbf{I}_e\bigr).
\tag{4-9}
$$

其中，$\alpha \in [0, 1]$ 为语义内容匹配与宏观意图对齐的平衡超参。

**（3）局部单意图聚焦扩充 vs. 全局多意图分流扩充**

针对两类推荐模式的查询输入差异，模块采用差异化的意图引导搜索策略：

- **局部模式（精确单意图扩散）**：局部查询携带有具体待写引用句段 $C_x$。在线通过与式（4-8）同参数的轻量化分类器与冻结 SciBERT 直接提取该引用位置唯一的查询施引语境向量 $\mathbf{e}_q^{(C)}$ 与软意图分布 $\mathbf{I}_q \in \Delta^3$，依据式（4-9）计算局部子图全部边的匹配权值 $w(\mathbf{e}_q^{(C)}, \mathbf{I}_q, e)$。记由种子集节点映射得到的归一化初始分布向量 $\mathbf{r}^{(0)}$（对 $v \in V_{K_1}(x)$ 置初值为 $\operatorname{softmax}(s_{\mathrm{rec}}(x, v))$），沿因果受限局部子图按行归一化意图转移矩阵 $\mathbf{P}(\mathbf{I}_q)$ 执行 $T_{\mathrm{hop}} \in \{1, 2\}$ 步意图引导扩散[@JimenezGutierrez2025HippoRAG2]：
  $$
  P_{uv}(\mathbf{I}_q) = \frac{\max\bigl(0,\, w(\mathbf{e}_q^{(C)}, \mathbf{I}_q, e_{uv})\bigr)}{\sum_{e_{uw}\in\mathcal{E}_{\mathrm{sub}}(u)} \max\bigl(0,\, w(\mathbf{e}_q^{(C)}, \mathbf{I}_q, e_{uw})\bigr) + \epsilon},\qquad
  \mathbf{r}_{\mathrm{local}}^{(t+1)} = \beta\,\mathbf{r}^{(0)} + (1 - \beta)\,\mathbf{P}(\mathbf{I}_q)^\top \mathbf{r}_{\mathrm{local}}^{(t)}.
  \tag{4-10}
  $$
  其中，$\beta \in (0, 1)$ 控制锚定初始种子节点的重置比例，$\epsilon$ 为防止零分母的平滑常数。扩散结束后以节点传播分 $\mathbf{r}_{\mathrm{local}}^{(T_{\mathrm{hop}})}[v]$ 作为局部扩充得分 $S_{\mathrm{exp}}^{\mathrm{local}}(v)$。

- **全局模式（显式多意图分流与多元覆盖）**：全局推荐仅提供待写稿件标题 $T_x$ 与摘要 $A_x$，缺乏对应单一句子位置的显式引用意图；一篇完整学术论文通常需要同时引述领域奠基工作（背景）、直接采纳的核心算法（方法）以及实验对比基线（对比）。若强行预测单一全局均值意图，将丧失不同引用功能分支的召回能力。为此，IGPR 显式构造 $M = 3$ 组彼此正交互补的目标意图原型向量 $\{\mathbf{I}_q^{(1)}, \mathbf{I}_q^{(2)}, \mathbf{I}_q^{(3)}\}$（分别对应独热或高置信锚定的 `Background`、`Method` 与 `Result Comparison` 三类典型科研引用需求），配合查询标题与摘要提取的全篇语义向量 $\mathbf{e}_q^{(TA)} = \operatorname{Pool}(\operatorname{SciBERT}(T_x \parallel A_x))$，在局部子图上独立构建 $M$ 个意图专属转移矩阵 $\mathbf{P}(\mathbf{I}_q^{(m)})$ 并行分流扩散：
  $$
  \mathbf{r}^{(m, t+1)} = \beta\,\mathbf{r}^{(0)} + (1 - \beta)\,\mathbf{P}\bigl(\mathbf{I}_q^{(m)}\bigr)^\top \mathbf{r}^{(m, t)},\qquad m = 1, 2, \dots, M.
  \tag{4-11}
  $$
  随后对各意图分支收敛后的节点传播得分执行归并排序（可选配各意图分流均衡配额选优或最大值-均值混合聚合），确保推荐候选兼具理论背景深度与技术方法完备性：
  $$
  S_{\mathrm{exp}}^{\mathrm{global}}(v) = \gamma \max_{1\le m\le M} \mathbf{r}^{(m, T_{\mathrm{hop}})}[v] + (1 - \gamma) \frac{1}{M}\sum_{m=1}^{M} \mathbf{r}^{(m, T_{\mathrm{hop}})}[v].
  \tag{4-12}
  $$

**（4）Top-$K_2$ 候选剪枝与可解释证据绑定**

最后，综合种子阶段原始检索分与阶段二图扩充传播分筛选前 $K_2$ 篇（默认 $K_2 = 20$）高置信候选形成精排入围集 $E_{K_2}(x)$，同时回溯子图遍历轨迹，为每篇入选候选 $v \in E_{K_2}(x)$ 绑定一条对其传播增益贡献最大的最优引文搜索路径 $p_{\text{path}}(v)$ 及该路径末端边上的历史施引句原句 $c_{\text{cite}}(v)$ 与意图角色标签：

$$
E_{K_2}(x) = \underset{v \in \mathcal{V}_{\mathrm{sub}}(x)}{\operatorname{argtop}\,K_2}\, S_{\mathrm{exp}}(v),\qquad
\mathcal{E}_{\mathrm{bind}}(v) = \bigl(p_{\text{path}}(v),\ c_{\text{cite}}(v),\ \arg\max_c \mathbf{I}_{e^*}(v)[c]\bigr).
\tag{4-13}
$$

其中，$e^*(v)$ 表示到达节点 $v$ 的边权贡献最大历史引文边。由此，扩充过程既为后续精排补齐高价值跨跳文献，又将静态孤立的节点转为附带“引用渊源路径 + 他人施引实证”的可验证候选条目。

#### 4.3.3 基于微调大语言模型的候选重排

阶段二压缩得到的 20 篇高召回候选集通常蕴含微妙的语义功能差异，单靠局部边权难以精准判断多篇相似方法文献的相对优先级。同时，为规避中小规模生成式模型直接输出论文标题时固有的幻觉风险[@Zheng2026CiteRAG;@Press2024CiteME]，本节设计基于列表式（Listwise）编号排列指令微调的轻量大模型重排模块[@Sun2023RankGPT;@Liu2025FullRanking]。

**（1）融合图搜索路径与施引证据的 Prompt 构造**

给定查询 $x$ 与附带绑定证据的候选集合 $E_{K_2}(x) = \{v_1, v_2, \dots, v_{K_2}\}$，重排输入提示词 $\mathcal{P}(x, E_{K_2}(x))$ 按结构化模板组织：查询部分填入标题 $T_x$、摘要 $A_x$ 以及局部上下文句 $C_x$（全局模式替换为多元参考文献覆盖意图提示）；候选列表部分以紧凑序号 `[ID]`（$1 \sim K_2$）标引每篇文献，依次陈列候选论文标题、截断摘要文本，以及阶段二抽取的搜索溯源路径（例如 `Seed [s] ->(Method) Candidate [v]`）和最匹配的代表性历史施引句 $c_{\text{cite}}(v)$（若候选直接出自种子集且无外延入边，则以“直接高相似种子召回”标注）。通过显式呈现历史施引证据，大模型能够直观辨析该文献在既有研究中常被作为理论源头还是对照基线引述，从而作出贴合语境的排序决策[@Choi2026CiteGuard]。

**（2）LoRA 列表式微调与防位置偏置策略**

考虑单卡（24GB 显存）下微调与并发推理的算力约束，本章选用 Qwen2.5-7B-Instruct 作为重排基座模型，并借助 QLoRA 低秩适配器（4-bit 量化主干配合可训练低秩矩阵旁路）对列表排序指令进行监督微调[@Dettmers2023QLoRA]。模型被要求以严格 JSON 结构输出候选编号的降序排列及简要归因说明（格式为 `{"ranked_ids": [...], "reasoning": "..."}`）。为消除大语言模型普遍存在的前排顺序偏置（Position Bias），训练构造样本时对每个输入候选列表中的真实正例与高难负例随机重排候选 ID 顺序，令监督信号直接聚焦于内容与证据相关性而非序号分布规律[@Liu2025FullRanking]。设真实相关性导向的目标参考编号序列为 $\pi^* = (\pi_1^*, \pi_2^*, \dots, \pi_{K_2}^*)$，模型自回归条件概率下的位置加权列表交叉熵损失定义如下：

$$
\mathcal{L}_{\mathrm{rank}} = -\sum_{k=1}^{K_2} \omega_k \ln P_{\theta_{\mathrm{LoRA}}}\!\Bigl(\pi_k^* \;\Big|\; \mathcal{P}\bigl(x, \tilde{E}_{K_2}(x)\bigr),\ \pi_{<k}^*\Bigr),\qquad
\omega_k = \frac{1}{\log_2(k + 1)}.
\tag{4-14}
$$

其中，$\tilde{E}_{K_2}(x)$ 表示经过训练期随机置乱编号顺序后的候选集合，$\theta_{\mathrm{LoRA}}$ 为低秩适配层增量权重，位置衰减权重 $\omega_k$ 引导微调模型优先确保前排（Top-$K$）高权重展示槽位的排列准确率[@Liu2025FullRanking]。

**（3）受限 ID 空间解析与零标题幻觉后处理保障**

在推理输出阶段，对大模型生成的排序编号序列 $\hat{\pi} = (\hat{r}_1, \hat{r}_2, \dots, \hat{r}_m)$ 执行合法性校验与集合补全：严格过滤越界、非数字或重复出现的 ID 符号，并将阶段二入选但未显式出现在大模型输出前缀中的其余候选 ID $\mathcal{R}_{\mathrm{rem}} = \{1, \dots, K_2\} \setminus \hat{\pi}_{\mathrm{valid}}$，按照阶段二图扩充综合得分 $S_{\mathrm{exp}}$ 从高到低顺序追加至尾部，从而形成完整无缺漏的最终推荐结果映射：

$$
\hat{\mathcal{Y}}(x) = \Bigl[\, v_{\hat{r}} \;\Big|\; \hat{r} \in \hat{\pi}_{\mathrm{valid}} \Bigr] \;\Vert\; \Bigl[\, v_r \;\Big|\; r \in \operatorname{sort}_{S_{\mathrm{exp}}}(\mathcal{R}_{\mathrm{rem}}) \Bigr].
\tag{4-15}
$$

上述机制将大语言模型的输出职责从“开放文本生成整篇标题”严格收缩为“封闭合法候选序号排列”，使最终输出的全部论文实体均来自第 3 章已入库文献集合 $\mathcal{V}_{< t_q}$ 并一一绑定真实元信息，从模型输出架构层面实现了零论文标题编造幻觉。
