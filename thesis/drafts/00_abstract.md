# 摘要

学术文献推荐旨在辅助科研人员获取相关研究成果，通过针对具体引用位置的局部推荐和面向整篇论文的全局推荐，为论文撰写与学术探索提供支撑。然而，学术文献兼具丰富的文本语义与动态演化的引文关系，推荐方法不仅需要关注文献之间的语义相关性，还需充分利用引文网络中的知识传播路径与时间演化规律。论文将时序图神经网络和图检索增强等技术应用于学术文献推荐中，提出一种时序网络增强的文献表示学习方法，设计一种引用意图引导的学术文献推荐模型，实现时间演化感知的文献表征与推荐。面向论文写作场景研发基于引文网络的学术文献个性化推荐系统，集成局部与全局推荐服务。论文的主要贡献如下：

（1）时序网络增强的文献表示学习方法。针对静态表示忽略引文演化规律、纯时序记忆模型易发生语义漂移及冷启动受限的问题，论文将层级文本建模与连续时间动态图相结合，实现兼顾主题语义与时序演化的文献表征。方法通过层级注意力编码器离线提取并融合文献标题与摘要的静态语义表征；同时将引文网络建模为连续时间动态图，借助门控循环单元记忆模块与双向消息传递更新节点交互历史，结合多层时序图注意力聚合邻域特征以缓解记忆陈旧，并在训练中严格约束历史记忆算损先于记忆更新以防信息泄露；最终通过门控融合动态权衡文本与时序表征。在 `[待补充数据集]` 上的 `[待补充下游任务]` 实验结果表明，与 `[待补充对比方法]` 相比，所提方法在 `[待补充指标]` 上 `[待补充数值与结论]`。

（2）引用意图引导的学术文献推荐模型。针对局部上下文语义不足、图扩充忽略引用意图及大模型生成文献标题易幻觉的问题，论文以研究点一输出的文献表示为候选基座，构建统合局部与全局推荐的三阶段框架。在召回阶段，通过层级查询编码器融合查询标题、摘要及可选局部上下文，依托候选投影与伪查询重建网络实现向量召回；在扩充阶段，沿引文出边及受时间约束的入边构建局部子图，局部场景依托单句意图对齐历史施引句权重，全局场景构造多意图向量分流扩展以兼顾多元参考需求，并剪枝保留施引证据；在重排阶段，微调开源大语言模型结合候选摘要与施引证据执行编号列表重排，杜绝标题幻觉。在 `[待补充数据集]` 上的推荐实验结果表明，与 `[待补充对比方法]` 相比，所提模型在 `[待补充指标]` 上 `[待补充数值与结论]`。

（3）基于引文网络的学术文献个性化推荐系统。面向科研人员的论文撰写需求，论文应用上述表示学习与意图引导推荐方法，构建涵盖文献数据管理、引文网络可视化、局部与全局推荐的应用系统。系统结合撰写位置的局部上下文实时推荐支撑文献，并依据论文标题与摘要提供多元全局参考文献推荐；同时随引文网络动态更新持续维护文献节点表示与记忆状态，提升文献检索与引用效率。

图 `[X]` 幅，表 `[Y]` 个，参考文献 `[Z]` 篇

**关键词**：学术文献推荐；文献表示学习；时序网络；引文网络；引用意图；图检索增强  
**分类号**：TP391

---

## Abstract（英文对应参考草稿，待实验数值落定后同步定稿）

Academic paper recommendation aims to assist researchers in acquiring relevant studies, supporting manuscript writing and scientific discovery through local citation recommendation for specific citation positions and global recommendation for entire papers. However, academic literature exhibits both rich textual semantics and dynamically evolving citation relationships, requiring models to capture both semantic relevance and temporal knowledge propagation over citation networks. This thesis applies temporal graph neural networks and graph retrieval-augmented generation to academic paper recommendation, proposing a temporal-network enhanced paper representation learning method and a citation-intent guided academic paper recommendation model to achieve time-aware representation and recommendation. Furthermore, a personalized academic paper recommendation system over citation networks is developed to integrate local and global recommendation services. The main contributions of this thesis are as follows:

(1) Temporal-Network Enhanced Paper Representation Learning Method. To address static representations ignoring citation evolution as well as semantic drift and cold-start limits in pure temporal memory models, this thesis combines hierarchical text modeling with continuous-time dynamic graphs. A hierarchical attention encoder extracts and fuses static title and abstract semantics, while a continuous-time dynamic graph module updates node histories via GRU memory and bidirectional message passing, mitigates memory staleness via multi-layer temporal graph attention, and enforces loss computation before memory updates to prevent leakage. A gated fusion layer adaptively balances textual and temporal representations. Experiments on `[TBD Dataset]` for `[TBD Tasks]` show that compared with `[TBD Baselines]`, the proposed method achieves `[TBD Metrics & Conclusions]`.

(2) Citation-Intent Guided Academic Paper Recommendation Model. To address insufficient local context semantics, intent-agnostic graph expansion, and title hallucinations in LLM generation, this thesis builds a unified three-stage framework for local and global recommendation over the representations from Contribution (1). In recall, a hierarchical query encoder fuses title, abstract, and optional local context to retrieve seeds via candidate projection and pseudo-query reconstruction. In expansion, a local subgraph is traversed along outgoing and time-constrained incoming edges—guided by single-sentence intent for local queries and multi-intent vectors for diverse global references—pruning candidates with citing-sentence evidence. In reranking, a fine-tuned open-source LLM performs indexed listwise reranking with candidate abstracts and citing evidence, eliminating title hallucination. Experiments on `[TBD Dataset]` show that compared with `[TBD Baselines]`, the proposed model achieves `[TBD Metrics & Conclusions]`.

(3) Personalized Academic Paper Recommendation System Based on Citation Networks. Catering to practical scholarly writing needs, this thesis integrates the proposed representation learning and intent-guided recommendation methods into an end-to-end system covering literature management, citation network visualization, and local/global recommendation. The system provides real-time local citation recommendations from writing context and diverse global recommendations from titles and abstracts, while continuously updating node representations and memory states as the citation network evolves.

**Keywords**: Academic Paper Recommendation; Paper Representation Learning; Temporal Network; Citation Network; Citation Intent; Graph Retrieval-Augmented Generation  
**Classification**: TP391
