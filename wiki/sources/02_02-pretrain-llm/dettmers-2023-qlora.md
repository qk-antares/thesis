---
title: "量化基础权重并训练低秩适配器"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_02-pretrain-llm/2023_NeurIPS_QLoRA.pdf
  - raw/literature/notes/02_02-pretrain-llm/2023_NeurIPS_QLoRA.md
citekey: Dettmers2023QLoRA
tags:
  - literature
  - parameter-efficient-fine-tuning
---

# QLoRA: Efficient Finetuning of Quantized LLMs

Dettmers 等，NeurIPS 2023。第 2–3 节与图 1 给出量化、反量化及适配器计算，第 4–7 节和表 3–6 给出实验及限制。 [本地 PDF](../../../raw/literature/pdfs/02_02-pretrain-llm/2023_NeurIPS_QLoRA.pdf) · [精读笔记](../../../raw/literature/notes/02_02-pretrain-llm/2023_NeurIPS_QLoRA.md) · [正式发表页面](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

## 研究问题

微调大型模型时，基础权重、梯度与优化器状态都会占用显存。即使仅更新适配器，大规模基础权重的存储成本仍然存在。

## 输入、方法与预测目标

输入是基础模型和指令—回答样本。以分块 NF4 表示冻结权重，对量化常数再量化。计算线性层时将权重恢复到计算精度，按下游损失反向传播并更新低秩分支，分页优化器用于处理显存峰值。模型最终仍按指令生成词元。

## 实验与证据

作者比较不同基础模型及八种指令数据集，包括由用户请求和回答构成的 OpenAssistant 数据。MMLU 用五样例条件下多项选择题的答对比例衡量知识任务表现。对开放式回答，Vicuna 和 OpenAssistant 测试使用人工或模型评审，报告相对评分和两两胜负形成的 Elo。作者实现在单张 48 GB GPU 上微调 65B 模型。表 3 比较了不同规模与量化方式的 MMLU 准确率，硬件可训练性和回答质量属于两项独立证据。

## 局限与本论文的联系

第 7 节指出，资源限制使作者无法在 33B 和 65B 两个规模上确立与 16 位全参数微调等效。第 2.2.3 节据此解释基础权重的存储精度、运算精度和可训练参数范围。 [草稿 2.2](../../../thesis/drafts/02_02_pretraining_and_large_language_models.md)
