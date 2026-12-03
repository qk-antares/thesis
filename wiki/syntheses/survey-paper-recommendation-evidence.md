---
title: "国内外文献推荐研究对照表"
type: synthesis
status: verified
created: 2026-11-30
updated: 2026-12-03
source:
  - wiki/sources/content-based-rec/he-2010-contextaware.md
  - wiki/sources/content-based-rec/huang-2015-npm.md
  - wiki/sources/content-based-rec/ebesu-2017-ncn.md
  - wiki/sources/content-based-rec/bhagavatula-2018-citeomatic.md
  - wiki/sources/content-based-rec/gu-2022-hatten.md
  - wiki/sources/pretrain-llm/beltagy-2019-scibert.md
  - wiki/sources/content-based-rec/cohan-2020-specter.md
  - wiki/sources/content-based-rec/ostendorff-2022-scincl.md
  - wiki/sources/content-based-rec/mysore-2022-aspire.md
  - wiki/sources/content-based-rec/singh-2023-scirepeval.md
  - wiki/sources/content-based-rec/medic-2022-mdcr.md
  - wiki/sources/content-based-rec/ghosh-roy-2024-ilciter.md
  - wiki/sources/network-based-rec/ren-2014-cluscite.md
  - wiki/sources/network-based-rec/cai-2018-ganhbnr.md
  - wiki/sources/network-based-rec/qiu-2021-scr-ntr.md
  - wiki/sources/gnn/hu-2020-hgt.md
  - wiki/sources/network-based-rec/han-2018-hyperdoc2vec.md
  - wiki/sources/network-based-rec/zhang-2020-dacr.md
  - wiki/sources/network-based-rec/goyal-2024-symtax.md
  - wiki/sources/network-based-rec/long-2024-rmcnet.md
  - wiki/sources/gnn/xu-2020-tgat.md
  - wiki/sources/gnn/rossi-2020-tgn.md
  - wiki/sources/network-based-rec/shen-2024-tgn-trec.md
  - wiki/sources/llm-based-rec/celik-2025-citebart.md
  - wiki/sources/llm-based-rec/press-2024-citeme.md
  - wiki/sources/llm-based-rec/zhang-2025-litfm.md
  - wiki/sources/llm-based-rec/zheng-2026-citerag.md
  - wiki/sources/llm-based-rec/sun-2023-rankgpt.md
  - wiki/sources/llm-based-rec/ajith-2024-litsearch.md
  - wiki/sources/llm-based-rec/jinadu-2026-authoritybias.md
  - wiki/sources/rag/jimenez-gutierrez-2024-hipporag.md
  - wiki/sources/rag/jimenez-gutierrez-2025-hipporag2-recommendation.md
  - wiki/sources/other/cohan-2019-scicite.md
  - wiki/sources/llm-based-rec/choi-2026-citeguard.md
tags:
  - literature-review
  - citation-recommendation
---

# 国内外文献推荐研究对照表

[1.2 正文](../../thesis/drafts/01_02_related_work.md)按以下顺序使用 34 篇论文。每行对应可打开的原始 PDF 和中文笔记。

- **文献表示**。一种做法从引文图取正负例来训练编码器，另一种做法在推荐时沿图搜索。SPECTER 和 SciNCL 属于前者，SymTax 的候选扩充属于后者。
- **相关性标注**。待写论文的原参考文献表、某个引用位置的真实出处、评审指出的漏引、研究者对检索问题的回答，各自刻画不同的推荐需求。比较召回率时还需核对候选范围和截断位置。
- **生成与重排**。给定候选的选择、自由生成书目信息以及搜索后还原出处，对候选覆盖和来源核查的要求不同。CiteME 和 CiteGuard 各自采用的人工评价样本及运行配置见原文。

## 1.2.1 基于文献内容的推荐方法

| 引文与笔记 | 发表来源 | 正文取用的证据 | 原文 |
| --- | --- | --- | --- |
| [He2010ContextAware](../sources/content-based-rec/he-2010-contextaware.md) | WWW 2010 | 用历史施引语境估计篇级与位置级相关性 | [PDF](../../raw/literature/content-based-rec-pdf/2010_WWW_ContextAware.pdf) |
| [Huang2015NPM](../sources/content-based-rec/huang-2015-npm.md) | AAAI 2015 | 学习施引上下文到被引论文的条件概率 | [PDF](../../raw/literature/content-based-rec-pdf/2015_AAAI_NPM.pdf) |
| [Ebesu2017NCN](../sources/content-based-rec/ebesu-2017-ncn.md) | SIGIR 2017 | 根据局部语境和作者关系为候选标题评分 | [PDF](../../raw/literature/content-based-rec-pdf/2017_SIGIR_NCN.pdf) |
| [Bhagavatula2018Citeomatic](../sources/content-based-rec/bhagavatula-2018-citeomatic.md) | NAACL 2018 | 内容驱动的两阶段篇级引文推荐 | [PDF](../../raw/literature/content-based-rec-pdf/2018_NAACL_Citeomatic.pdf) |
| [Gu2022HAtten](../sources/content-based-rec/gu-2022-hatten.md) | ECIR 2022（本地为作者版） | 分层预取与逐候选重排，核对是否在评测中补回真值 | [PDF](../../raw/literature/content-based-rec-pdf/2022_arXiv_HAtten.pdf) |
| [Beltagy2019SciBERT](../sources/pretrain-llm/beltagy-2019-scibert.md) | EMNLP 2019 | 科学语料预训练与领域词表 | [PDF](../../raw/literature/pretrain-llm-pdf/2019_EMNLP_SciBERT.pdf) |
| [Cohan2020SPECTER](../sources/content-based-rec/cohan-2020-specter.md) | ACL 2020 | 以引文三元组监督篇级文本编码 | [PDF](../../raw/literature/content-based-rec-pdf/2020_ACL_SPECTER.pdf) |
| [Ostendorff2022SciNCL](../sources/content-based-rec/ostendorff-2022-scincl.md) | EMNLP 2022 | 从引文图近邻选择对比训练样本 | [PDF](../../raw/literature/content-based-rec-pdf/2022_EMNLP_SciNCL.pdf) |
| [Mysore2022ASPIRE](../sources/content-based-rec/mysore-2022-aspire.md) | NAACL 2022 | 以共引句监督文献不同方面的匹配 | [PDF](../../raw/literature/content-based-rec-pdf/2022_NAACL_ASPIRE.pdf) |
| [Singh2023SciRepEval](../sources/content-based-rec/singh-2023-scirepeval.md) | EMNLP 2023 | 按任务形式评测并适配科学文献表示 | [PDF](../../raw/literature/content-based-rec-pdf/2023_EMNLP_SciRepEval.pdf) |
| [Medic2022MDCR](../sources/content-based-rec/medic-2022-mdcr.md) | SDP 研讨会 2022 | 跨领域难候选评测与词项检索基线 | [PDF](../../raw/literature/content-based-rec-pdf/2022_SDP_ArticleEncoders.pdf) |
| [GhoshRoy2024ILCiteR](../sources/content-based-rec/ghosh-roy-2024-ilciter.md) | LREC-COLING 2024 | 用历史施引片段检索被引论文，结果附有原句 | [PDF](../../raw/literature/content-based-rec-pdf/2024_LREC-COLING_ILCiteR.pdf) |

## 1.2.2 基于学术网络的推荐方法

| 引文与笔记 | 发表来源 | 正文取用的证据 | 原文 |
| --- | --- | --- | --- |
| [Ren2014ClusCite](../sources/network-based-rec/ren-2014-cluscite.md) | KDD 2014 | 在异构学术网络中按兴趣群组学习相关性与权威性 | [PDF](../../raw/literature/network-based-rec-pdf/2014_KDD_ClusCite.pdf) |
| [Cai2018GANHBNR](../sources/network-based-rec/cai-2018-ganhbnr.md) | AAAI 2018 | 结合节点内容与结构的个性化引文推荐 | [PDF](../../raw/literature/network-based-rec-pdf/2018_AAAI_GANHBNR.pdf) |
| [Qiu2021SCRNTR](../sources/network-based-rec/qiu-2021-scr-ntr.md) | Scientometrics 2021 | 融合文献文本及异构网络表示，判断候选论文对是否有边 | [PDF](../../raw/literature/network-based-rec-pdf/2021_Scientometrics_SCR-NTR.pdf) |
| [Hu2020HGT](../sources/gnn/hu-2020-hgt.md) | WWW 2020 | 面向异构学术图的类型感知注意力 | [PDF](../../raw/literature/gnn-pdf/2020_WWW_HGT.pdf) |
| [Han2018HyperDoc2Vec](../sources/network-based-rec/han-2018-hyperdoc2vec.md) | ACL 2018 | 保留引用方向与施引语境的文献表示 | [PDF](../../raw/literature/network-based-rec-pdf/2018_ACL_HyperDoc2Vec.pdf) |
| [Zhang2020DACR](../sources/network-based-rec/zhang-2020-dacr.md) | COLING 2020 | 结合章节和已有引文的双注意力局部推荐 | [PDF](../../raw/literature/network-based-rec-pdf/2020_COLING_DualAttention.pdf) |
| [Goyal2024SymTax](../sources/network-based-rec/goyal-2024-symtax.md) | Findings of ACL 2024 | 利用初始候选的参考文献扩充，再引入学科分类重排 | [PDF](../../raw/literature/network-based-rec-pdf/2024_ACL_SymTax.pdf) |
| [Long2024RMCNet](../sources/network-based-rec/long-2024-rmcnet.md) | LREC-COLING 2024 | 从同行评审中发现稿件漏引的论文 | [PDF](../../raw/literature/network-based-rec-pdf/2024_LRECCOLING_MissedCitations.pdf) |
| [Xu2020TGAT](../sources/gnn/xu-2020-tgat.md) | ICLR 2020 | 基于历史邻域和时间差的归纳式图表示 | [PDF](../../raw/literature/gnn-pdf/2020_ICLR_TGAT.pdf) |
| [Rossi2020TGN](../sources/gnn/rossi-2020-tgn.md) | arXiv 预印本，2020 | 时间戳事件、节点记忆与时序邻域聚合 | [PDF](../../raw/literature/gnn-pdf/2020_arXiv_TGN.pdf) |
| [Shen2024TGNTRec](../sources/network-based-rec/shen-2024-tgn-trec.md) | SDU@AAAI 研讨会，2024 | 在动态引文网络中预测后续引用，属于篇级推荐实验 | [PDF](../../raw/literature/network-based-rec-pdf/2024_SDU-AAAI_TGN-TRec.pdf) |

## 1.2.3 基于大语言模型的推荐方法

| 引文与笔记 | 发表来源 | 正文取用的证据 | 原文 |
| --- | --- | --- | --- |
| [Celik2025CiteBART](../sources/llm-based-rec/celik-2025-citebart.md) | EMNLP 2025 | 由局部或篇级上下文恢复遮蔽的作者—年份引文 | [PDF](../../raw/literature/llm-based-rec-pdf/2025_EMNLP_CiteBART.pdf) |
| [Press2024CiteME](../sources/llm-based-rec/press-2024-citeme.md) | NeurIPS 数据与基准赛道 2024 | 检验语言模型能否还原科学论断的真实出处 | [PDF](../../raw/literature/llm-based-rec-pdf/2024_NeurIPS_CiteME.pdf) |
| [Zhang2025LitFM](../sources/llm-based-rec/zhang-2025-litfm.md) | KDD 2025 | 图检索和伪查询重建，区分候选选择与全库检索 | [PDF](../../raw/literature/llm-based-rec-pdf/2025_KDD_LitFM.pdf) |
| [Zheng2026CiteRAG](../sources/llm-based-rec/zheng-2026-citerag.md) | WWW 2026 | 按题摘、引言及全文信息检索，在列表级与位置级评测生成结果 | [PDF](../../raw/literature/llm-based-rec-pdf/2026_WWW_CiteRAG.pdf) |
| [Sun2023RankGPT](../sources/llm-based-rec/sun-2023-rankgpt.md) | EMNLP 2023 | 通过候选编号排列进行列表式重排 | [PDF](../../raw/literature/llm-based-rec-pdf/2023_EMNLP_RankGPT.pdf) |
| [Ajith2024LitSearch](../sources/llm-based-rec/ajith-2024-litsearch.md) | EMNLP 2024 | 以真实调研问题比较论文检索与重排 | [PDF](../../raw/literature/llm-based-rec-pdf/2024_EMNLP_LitSearch.pdf) |
| [Jinadu2026AuthorityBias](../sources/llm-based-rec/jinadu-2026-authoritybias.md) | EMNLP 2026 | 固定文献内容后检验大模型的权威偏好 | [PDF](../../raw/literature/llm-based-rec-pdf/2026_EMNLP_AuthorityBias.pdf) |
| [JimenezGutierrez2024HippoRAG](../sources/rag/jimenez-gutierrez-2024-hipporag.md) | NeurIPS 2024 | 图上的关联检索，原文任务为多跳问答 | [PDF](../../raw/literature/rag-pdf/2024_NeurIPS_HippoRAG.pdf) |
| [JimenezGutierrez2025HippoRAG2](../sources/rag/jimenez-gutierrez-2025-hipporag2-recommendation.md) | ICML 2025 | 以段落节点和事实识别改进图检索，原文任务为问答 | [PDF](../../raw/literature/rag-pdf/2025_ICML_HippoRAG2.pdf) |
| [Cohan2019SciCite](../sources/other/cohan-2019-scicite.md) | NAACL 2019 | 从施引语句辨认背景、方法与结果比较意图 | [PDF](../../raw/literature/other-pdf/2019_NAACL_SciCite.pdf) |
| [Choi2026CiteGuard](../sources/llm-based-rec/choi-2026-citeguard.md) | ACL 2026 | 以检索证据校验科学论断的引文归属 | [PDF](../../raw/literature/llm-based-rec-pdf/2026_ACL_CiteGuard.pdf) |

各方法的公开代码、数据样本和时序评测适配见[引文推荐数据选型报告](citation-recommendation-datasets.md)。
