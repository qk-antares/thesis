# 时序图与论文推荐精读索引

> 本表保留该批次论文的内容摘要、精读笔记与 PDF。全部主题见[文献分类导航](../../README.md#文献分类导航)。

- **已整理文献总数**：2 篇
- **最后更新时间**：2026-11-28 20:44

<!-- PAPER_INDEX_START -->
| 编号 | 年份/会议 | 论文简称与标题 | 研究方向/标签 | 研究内容概述（问题 · 方法 · 结论） | 精读笔记 | PDF备份 |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | 2024 SDU@AAAI | **2024_SDU-AAAI_TGN-TRec**<br>Temporal Graph Neural Network-Powered Paper Recommendation on Dynamic Citation Networks（基于时序图神经网络的动态引文网络论文推荐） | 动态引文网络, 论文推荐, 时序图神经网络, Graph Transformer | 针对静态图论文推荐忽视引用时间戳与影响力演化的问题，提出融合 SciBERT 初始记忆、GRU 记忆更新、自学习消息模块与 Graph Transformer 的 TGN-TRec 模型，在 31 万余篇 PaperWithCode 引文网络上取得 0.975 MRR 与 0.940 Recall@50，优于 GAT/SAGE/GIN。 | [笔记](../network-based-rec-notes/2024_SDU-AAAI_TGN-TRec.md) | [PDF](../network-based-rec-pdf/2024_SDU-AAAI_TGN-TRec.pdf) |
| 2 | 2020 arXiv | **2020_arXiv_TGN**<br>Temporal Graph Networks for Deep Learning on Dynamic Graphs（用于动态图深度学习的时序图网络） | 动态图, 连续时间动态图, 时序图神经网络, 链接预测 | 针对连续时间动态图（CTDG）中记忆陈旧与训练并行低效问题，提出结合节点长期记忆、Raw Message Store 延迟更新策略与1层时间图注意力嵌入的 TGN 框架，在 Wikipedia/Reddit/Twitter 上刷新未来边预测与动态节点分类 SOTA，且较 TGAT 快高达30倍。 | [笔记](../gnn-notes/2020_arXiv_TGN.md) | [PDF](../gnn-pdf/2020_arXiv_TGN.pdf) |
<!-- PAPER_INDEX_END -->
