---
title: "低秩更新的初始化与主奇异分量"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-30
source:
  - raw/literature/pdfs/02_02-pretrain-llm/2024_NeurIPS_PiSSA.pdf
  - raw/literature/notes/02_02-pretrain-llm/2024_NeurIPS_PiSSA.md
citekey: Meng2024PiSSA
tags:
  - literature
  - parameter-efficient-fine-tuning
---

# PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models

Meng、Wang、Zhang，NeurIPS 2024。第 2–4 节、表 1，第 5.1 节表 2–3，第 7 节。 [本地 PDF](../../../raw/literature/pdfs/02_02-pretrain-llm/2024_NeurIPS_PiSSA.pdf) · [精读笔记](../../../raw/literature/notes/02_02-pretrain-llm/2024_NeurIPS_PiSSA.md) · [正式发表页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/db36f4d603cc9e3a2a5e10b93e6428f2-Abstract-Conference.html)

## 研究问题

在相同的适配秩和参数量下，初始化会影响低秩分支从哪个子空间开始学习。作者研究能否从原权重本身获得更合适的初值。

## 输入、方法与预测目标

输入是预训练线性权重与下游样本。对权重作截断奇异值分解，把主奇异分量表示为两个低秩矩阵的乘积并设为可训练分支，剩余权重作为冻结残差。分解之和还原初始权重，任务训练沿低秩分支更新。常规 LoRA 保留完整基础矩阵，并使适配器乘积初始化为零。两者采用的下游预测目标取决于任务。

## 实验与证据

表 2 的生成实验分别从数学问答、代码反馈和对话指令数据中选取 10 万条样本，训练一轮，比较数学答案准确率、代码执行测试结果及 MT-Bench 对话评分。以 Gemma-7B 在 GSM8K 的答案准确率为例，三次运行均值为 77.78%（PiSSA）、75.11%（高斯初始化 LoRA）、74.53%（Kaiming 初始化 LoRA）。表 3 提供语言理解任务结果，第 5 节另比较秩、训练进度和量化误差。

## 局限与本论文的联系

第 7 节将动态秩算法的兼容性、跨架构迁移和理论解释列为未解问题。第 2.2.3 节以 PiSSA 说明低秩参数化与初始化可分别设计，本文推荐模型的低秩微调沿用当前研究档案约定。 [草稿 2.2](../../../thesis/drafts/02_02_pretraining_and_large_language_models.md)
