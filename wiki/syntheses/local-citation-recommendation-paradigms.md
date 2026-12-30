---
title: "局部文献推荐（LCR）五大技术范式演进综合"
type: synthesis
status: verified
created: 2026-11-29
updated: 2026-12-01
source:
  - wiki/sources/network-based-rec/qiu-2021-scr-ntr.md
  - wiki/sources/content-based-rec/gu-2022-hatten.md
  - wiki/sources/network-based-rec/goyal-2024-symtax.md
  - wiki/sources/content-based-rec/ghosh-roy-2024-ilciter.md
  - wiki/sources/llm-based-rec/celik-2025-citebart.md
  - wiki/sources/llm-based-rec/zhang-2025-litfm.md
  - wiki/sources/llm-based-rec/zheng-2026-citerag.md
  - wiki/methods/hipporag-ppr-memory.md
tags:
  - synthesis
  - local-citation-recommendation
  - literature-review
---

# 局部文献推荐（LCR）五大技术范式演进与本文研究点二契合分析

本综合页系统梳理了已摄入的 9 篇文献在**局部文献推荐与图增强检索**脉络中的演进关系，直接支撑**第 1 章 1.2 节研究现状**与**第 4 章研究点二方法论证**。当前研究点二统一支持局部与全局推荐，并承接第 3 章研究点一输出的融合文献表示。

## 1. 技术演进五大流派对比矩阵

| 技术范式 | 代表工作 | 核心输入与信息源 | 检索 / 推理核心机制 | 核心优势 | 典型瓶颈 / 局限 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 静态异质图+文本融合** | [SCR-NTR](../sources/01_02_02-network-based-rec/qiu-2021-scr-ntr.md) (2021) | 篇级摘要 + 作者/合著/残差引文网 | `HeGAN` + `BERT` 拼接融合 + RF 二分类 | 融合多模态结构与文本 | 需已知 60% 引用边，**新论文图冷启动失效**，无局部上下文 |
| **2. 两阶段纯文本检索-精排** | [HAtten](../sources/01_02_01-content-based-rec/gu-2022-hatten.md) (2022) | 局部上下文 + 引用论文标题/摘要 | 层级注意力双塔高速预取 + `SciBERT` 精排 | 8ms 百万库召回，破除 Oracle 假评测 | 底层冻结 GloVe，**完全忽略引文图与学科分类** |
| **3. 召回-图扩充-重排** | [SymTax](../sources/01_02_02-network-based-rec/goyal-2024-symtax.md) (2024) | 局部/全局文本 + 有向引文网 + 分类树 | `HAtten` 预取 + **1跳出度共生扩充** + 双曲分类重排 | 低显存（5GB）撬动图结构大幅提召回 | 扩充仅按出度频次截断，**忽略边上引用意图与施引语境** |
| **4. 证据驱动 / 参数生成** | [ILCiteR](../sources/01_02_01-content-based-rec/ghosh-roy-2024-ilciter.md) (2024)<br>[CiteBART](../sources/01_02_03-llm-based-rec/celik-2025-citebart.md) (2025) | `ILCiteR`：历史施引原句证据库<br>`CiteBART`：`<mask>` 局部+全局文本 | 长度条件词法/语义集成；BART 跨度去噪生成 | `ILCiteR` 免训练可解释；`CiteBART` 端到端高精度 | `ILCiteR` 无法冷启动新论文；`CiteBART` **闭库且耗时长** |
| **5. GraphRAG / 多级 LLM RAG** | [HippoRAG 1](../sources/01_02_03-llm-based-rec/jimenez-gutierrez-2024-hipporag.md)/[2](../sources/01_02_03-llm-based-rec/jimenez-gutierrez-2025-hipporag2.md) (24/25)<br>[LitFM](../sources/01_02_03-llm-based-rec/zhang-2025-litfm.md) (2025)<br>[CiteRAG](../sources/01_02_03-llm-based-rec/zheng-2026-citerag.md) (2026) | `LitFM`：引文图+伪查询+LoRA LLM<br>`CiteRAG`：三层级全文+SFT 生成器<br>`HippoRAG`：OpenKG+段落节点+PPR | 伪查询图检索 / 多级 RRF / 联想 PPR + LLM 精排生成 | 低幻觉、支持持续增量更新与跨步推理 | `LitFM` 图检索用冻结 BERT 且重排偏篇级；`CiteRAG` **完全未用引文图**；`HippoRAG` 未针对引文意图加权 |

## 2. 本文研究点二的生态位与差异化切入点

将[研究点二（意图引导的文献推荐）](../own-work/rp2-intent-guided-paper-recommendation.md)置于上述坐标中，其核心理论站位清晰且有说服力：
- **承接第 3 章[研究点一](../own-work/rp1-paper-representation-learning.md)融合表示 + `LitFM`（伪查询召回）+ `HAtten`（Query 层级编码）**：在消费第 3 章门控融合表示的基础上做伪查询重建，既弥补 `HAtten` 无图结构与 `LitFM` 仅用冻结篇级 BERT 的双重短板，又避免重复邻域平滑；
- **升级 `SymTax` 扩充器（融合 `HippoRAG` GraphRAG 与 `ILCiteR` 施引证据直觉）**：用带**引用意图排序的历史施引句**驱动引文图边扩展，既克服 `SymTax` 无脑按频次扩充的噪声，又规避 `HippoRAG` 无关边语义缺失与 `ILCiteR` 无法泛化新论文的短板；
- **接入 LLM 重排（借鉴 `CiteRAG` / `LitFM`）**：从纯粹判别式双曲特征重排进化为融合结构证据与局部语境的大语言模型精排/推荐输出。

关于全库检索、给定候选选择与出处归属三种实验口径，参见[国内外文献推荐研究对照表](survey-paper-recommendation-evidence.md)。另有一篇暂未纳入第 1.2/2 章正文的拓展对比文献 [SciRGC (2025)](../sources/other/li-2025-scirgc.md)（融合协同过滤召回、意图增强 Pointwise 重排与 DPO 引文句生成），可作为第 3、4 章相关实验对比参照。
