---
title: "Zhang et al. (2025) LitFM: 面向引文图的检索增强结构感知文献基座模型"
type: source
status: verified
created: 2026-11-29
updated: 2026-11-29
source:
  - raw/literature/2025_KDD_LitFM.pdf
  - raw/literature/paper-read-notes/2025_KDD_LitFM.md
  - raw/literature/paper-read-notes/INDEX.md
citekey: Zhang2025LitFM
tags:
  - literature
  - citation-graph
  - graph-rag
  - foundation-model
---

# LitFM: A Retrieval Augmented Structure-aware Foundation Model For Citation Graphs

- **作者与发表信息**：Jiasheng Zhang, Ali Maatouk, Jialin Chen, Ngoc Bui, Qianqian Xie, Leandros Tassiulas, Hua Xu, Jie Shao, Rex Ying — *KDD '25* (pp. 3728–3739)
- **Citekey**：`Zhang2025LitFM`（见 [references.bib](../../thesis/references.bib)）
- **原文与笔记**：`raw/literature/2025_KDD_LitFM.pdf`、`raw/literature/paper-read-notes/2025_KDD_LitFM.md`
- **方法深度剖析**：[LitFM 图检索器与指令微调基座剖析](../methods/litfm-graph-retriever.md)

## 1. 核心思想与实验结论
- 针对学术 LLM 的三类幻觉与引文检索“马太效应”，构建首个统一六类学术任务的文献基座 **LitFM**：
  1. **自监督 Graph Retriever**：节点先由冻结 BERT 编码 $z_i = LM(T_i)+LM(A_i)$，候选经过 1 层邻域均值消息传递得 $c_j$，再用 MLP 从 $c_j$ 重建源论文伪查询 $p_j$（$\ell_1$ 重建损失 + InfoNCE 对比损失），匹配得分 $\cos(q_x, c_n + p_n)$；配合主题控制与中心偏离多样性重排缓解马太效应；
  2. **5 类节点/边级任务 LoRA 微调 LLM**（`Vicuna-7B/13B`）+ 6 步可控 CoT 相关工作生成；
  3. 构建覆盖 Medicine（210 万节点）、CS（34 万节点，**含局部引用句及前后句上下文**）、Physics（5.9 万节点）三大基准。
- 图检索器在 CS/Physics/Medicine 的 P@10 上大幅超越 `G-Retriever` 与 `GRAG`；`LitFM-13B` 在六类任务平均超越 `GPT-4o` 等基线。

## 2. 局限性与对研究点一的关联（关键核查！）
- **重要细节**：LitFM 原版 Graph Retriever 的节点特征是**静态冻结 `BERT-base-uncased(T_i)+BERT(A_i)`**，且在 5 类 LLM 微调任务中，`Citation Recommendation` 输入的是**篇级标题+摘要及 10 选 1 候选**，并非针对百万库局部上下文的位置级检索！
- 用户拟在[研究点一](../own-work/rp1-local-citation-recommendation.md)中**复用其 Graph Retriever 损失与 $\cos(q_x, c_n + p_n)$ 范式，但将查询编码器升级为 `HAtten` 层次化编码器**，这一改造切中了原版冻结 BERT 忽略局部上下文字段结构的问题（详见评估报告）。
