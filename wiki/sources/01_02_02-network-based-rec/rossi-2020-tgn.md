---
title: "Rossi et al. (2020) TGN: 用于动态图深度学习的时序图网络"
type: source
status: verified
created: 2026-11-28
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_02-network-based-rec/2020_arXiv_TGN.pdf
  - raw/literature/notes/01_02_02-network-based-rec/2020_arXiv_TGN.md
  - raw/literature/notes/other/temporal-graph-index.md
citekey: Rossi2020TGN
tags:
  - literature
  - dynamic-graph
  - ctdg
  - tgn
---

# Temporal Graph Networks for Deep Learning on Dynamic Graphs

- **作者与发表信息**：Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, Michael Bronstein (Twitter) — `arXiv:2006.10637v3 [cs.LG]` (2020)
- **Citekey**：`Rossi2020TGN`（见 [references.bib](../../../thesis/references.bib)）
- **原文与笔记位置**：[论文 PDF](../../../raw/literature/pdfs/01_02_02-network-based-rec/2020_arXiv_TGN.pdf)、[原始笔记](../../../raw/literature/notes/01_02_02-network-based-rec/2020_arXiv_TGN.md)
- **方法深度剖析**：[TGN 连续时间动态图通用架构剖析](../../methods/tgn-framework.md)

## 1. 研究动机与解决的核心痛点
1. **离散快照（DTDG）粒度不足**：按固定窗口切分静态快照会丢失连续时间交互秩序与新节点涌现细节。
2. **记忆陈旧（Memory Staleness）与纯注意力的计算瓶颈**：
   - 序列记忆模型（Jodie、DyRep）缺乏图邻域聚合，节点长期不交互时记忆会过期；
   - 纯时间图注意力模型（TGAT）无节点记忆，需堆叠多层多邻域采样以捕捉长程依赖，训练极慢。
3. **信息泄漏与梯度断裂矛盾**：若用当前 batch 交互先更新记忆再预测会造成信息泄漏；若预测后再更新记忆则记忆模块无法获得当前损失的梯度。

## 2. 核心方法与技术路线
- 提出面向连续时间动态图（[CTDG](../../concepts/academic-paper-recommendation.md)）的通用归纳式框架 **TGN**，将模型解耦为 **Memory / Message Function / Message Aggregator / Memory Updater / Embedding Module** 五大组件。
- 通过 **Raw Message Store** 将本批原始交互消息延迟至下一批前向计算前更新记忆，同时打通梯度反传并杜绝同批信息泄漏。
- 详细机制与公式见：[TGN 连续时间动态图通用架构剖析](../../methods/tgn-framework.md)。

## 3. 实验设置与主要结论（核对原文）
- **数据集**（均按时间顺序 70% / 15% / 15% 划分，均无原始节点特征、统一赋全零向量）：
  - `Wikipedia`（9,227 节点，157,474 边，172 维 LIWC 边特征，217 个动态标签节点）
  - `Reddit`（11,000 节点，672,447 边，172 维 LIWC 边特征，366 个动态标签节点）
  - `Twitter`（8,861 节点，119,872 边，768 维 BERT 边特征，无节点标签）
- **关键结果**（10 次独立运行均值±标准差，主配置 `TGN-attn`）：
  - **未来边预测（AP %）**：Wikipedia 直推 `98.46 ± 0.1` / 归纳 `97.81 ± 0.1`；Reddit 直推 `98.70 ± 0.1` / 归纳 `97.55 ± 0.1`；Twitter 直推 `94.52 ± 0.5` / 归纳 `91.37 ± 1.1`（均优于 TGAT、Jodie、DyRep 等基线）。
  - **动态节点分类（ROC AUC %）**：Wikipedia `87.81 ± 0.3`、Reddit `67.06 ± 0.9`。
  - **效率优势**：结合记忆后仅需 **1 层 10 个最近邻**时间图注意力即可达到最优效果，每 epoch 耗时约二十余秒，比 TGAT 快高达 **$30\times$**。

## 4. 原文局限性与对本文毕业论文的定位
- **原文局限**：未引入全图级（graph-wise）记忆；`msg` 仅测了 `id` 拼接；实验数据集均无节点初始属性且仅含边创建事件；同一 batch（默认 200）共享初始记忆快照，存在批内突发交互滞后。
- **本文定位**：第 2 章核心理论基础与第 3 章[研究点一（文献表示学习）](../../own-work/rp1-paper-representation-learning.md)时序网络分支的直接架构基座与强基线；详见演进对比 [TGN 到动态引文推荐的技术演进](../../syntheses/tgn-to-citation-recommendation-evolution.md)。

## 相关文献

- [时序记忆更新与邻居采样的实现（TGL）](../02_01-gnn/zhou-2022-tgl.md)
- [以时间游走表示节点对（TPNet）](../02_01-gnn/lu-2024-tpnet.md)
- [区分长短间隔与节点对的交互历史（TAMI）](../02_01-gnn/yu-2025-tami.md)
