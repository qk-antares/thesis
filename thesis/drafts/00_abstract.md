# 摘要

学术文献推荐旨在辅助科研人员获取相关研究成果，通过针对具体引用位置的局部推荐和面向整篇论文的全局推荐，为论文撰写与学术探索提供支撑。然而，学术文献兼具丰富的文本语义与动态演化的引文关系，推荐方法不仅需要关注文献之间的语义相关性，还需充分利用引文网络中的时间演化规律与知识传播路径。论文将时序图神经网络和图检索增强等技术应用于学术文献推荐中，提出一种时序网络增强的文献表示学习方法，设计一种意图感知图检索增强的学术文献推荐模型，实现时间演化感知的文献表征与推荐。面向论文写作场景研发基于引文网络的学术文献个性化推荐系统，集成局部与全局推荐服务。论文的主要贡献如下：

（1）时序网络增强的文献表示学习方法。针对基于文献内容的静态表示忽略引文网络动态演化规律的问题，论文将分层文本建模与连续时间动态图相结合，实现兼顾主题语义与时序演化的文献表征。方法通过分层注意力编码器提取文献标题与摘要的静态语义特征，同时将引文网络建模为连续时间动态图，借助门控循环单元与双向消息传递更新节点交互记忆，结合多层时序图注意力聚合邻域特征生成节点时序表征以缓解记忆陈旧，最终通过门控融合动态权衡文本与时序表征。在 `[待补充数据集]` 上的 `[待补充下游任务]` 实验结果表明，论文提出的方法在 `[待补充指标]` 上 `[待补充数值]`，较`[待补充对比方法][待补充结论]`。

（2）意图感知图检索增强的学术文献推荐模型。针对现有方法忽视人类的引用意图与行为特征、以及大模型直接生成标题易产生幻觉的问题，论文构建“召回-扩充-重排”三阶段图检索增强框架，实现精准的局部与全局文献推荐。在召回阶段，利用分层注意力编码器融合标题、摘要及局部上下文生成查询向量，检索得到种子候选集；在扩充阶段，基于意图感知的匹配度在引文网络中对种子进行图搜索，扩充候选集并提取对应的搜索路径及施引证据；在重排阶段，利用 LoRA 微调的 Qwen2.5-7B 结合搜索路径与施引证据对候选文献进行编号重排，避免标题幻觉。在 `[待补充数据集]` 上的实验结果表明，论文提出的方法在 `[待补充指标]` 上 `[待补充数值]`，较`[待补充对比方法][待补充结论]`。

（3）基于引文网络的学术文献个性化推荐系统。面向科研人员的论文撰写需求，应用上述表示学习与意图感知图检索增强推荐方法，构建涵盖文献数据管理、引文网络可视化、局部与全局文献推荐的应用系统。系统结合撰写位置的局部上下文实时推荐支撑文献，并依据论文标题与摘要提供多元全局参考文献推荐；同时随引文网络动态更新持续维护文献节点表示与记忆状态，为文献检索与参考文献选择提供支持，提高科研工作效率，促进人工智能技术与科研活动的深度融合。

图 `[X]` 幅，表 `[Y]` 个，参考文献 `[Z]` 篇

**关键词**：学术文献推荐；文献表示学习；时序网络；引文网络；引用意图；图检索增强  
**分类号**：TP391

---

## Abstract（英文对应参考草稿，待实验数值落定后同步定稿）

Academic paper recommendation aims to assist researchers in acquiring relevant studies, supporting manuscript writing and scientific discovery through local citation recommendation for specific citation positions and global recommendation for entire papers. However, academic literature exhibits both rich textual semantics and dynamically evolving citation relationships, requiring models to capture both semantic relevance and temporal knowledge propagation over citation networks. This thesis applies temporal graph neural networks and graph retrieval-augmented generation to academic paper recommendation, proposing a temporal-network enhanced paper representation learning method and an intent-aware graph retrieval-augmented academic paper recommendation model to achieve time-aware representation and recommendation. Furthermore, a personalized academic paper recommendation system over citation networks is developed to integrate local and global recommendation services. The main contributions of this thesis are as follows:

(1) Temporal-Network Enhanced Paper Representation Learning Method. To address content-based static representations ignoring the dynamic evolution of citation networks, this thesis combines hierarchical text modeling with continuous-time dynamic graphs. A hierarchical attention encoder extracts static title and abstract semantics, while a continuous-time dynamic graph module updates node interaction memory via GRU and bidirectional message passing, and aggregates temporal neighborhoods via multi-layer temporal graph attention to generate temporal representations and mitigate memory staleness. A gated fusion layer adaptively balances textual and temporal representations. Experiments on `[TBD Dataset]` for `[TBD Tasks]` show that compared with `[TBD Baselines]`, the proposed method achieves `[TBD Metrics & Conclusions]`.

(2) Intent-Aware Graph Retrieval-Augmented Academic Paper Recommendation Model. To address existing methods ignoring human citation behavior and citation intent as well as title hallucinations in direct LLM generation, this thesis builds a three-stage "recall-expansion-reranking" graph retrieval-augmented framework for accurate local and global paper recommendation. In recall, a hierarchical attention encoder fuses query title, abstract, and optional local context into a query vector to retrieve an initial candidate set. In expansion, intent-aware graph search is conducted over the citation network around seed candidates to expand relevant papers along with search paths and citing evidence. In reranking, a LoRA fine-tuned Qwen2.5-7B model performs indexed listwise reranking using candidate abstracts, search paths, and citing evidence, avoiding title hallucination. Experiments on `[TBD Dataset]` show that compared with `[TBD Baselines]`, the proposed method achieves `[TBD Metrics & Conclusions]`.

(3) Personalized Academic Paper Recommendation System Based on Citation Networks. Catering to practical scholarly writing needs, this thesis integrates the proposed representation learning and intent-aware graph retrieval-augmented recommendation methods into an end-to-end system covering literature management, citation network visualization, and local/global recommendation. The system provides real-time local citation recommendations from writing context and diverse global recommendations from titles and abstracts, while continuously updating node representations and memory states as the citation network evolves to support efficient literature retrieval and reference selection and foster the deep integration of AI with scientific research.

**Keywords**: Academic Paper Recommendation; Paper Representation Learning; Temporal Network; Citation Network; Citation Intent; Graph Retrieval-Augmented Generation  
**Classification**: TP391
