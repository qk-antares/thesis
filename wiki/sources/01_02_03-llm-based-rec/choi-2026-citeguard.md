---
title: "以检索证据校验科学论断的引文归属"
type: source
status: verified
created: 2026-11-30
updated: 2026-12-30
source:
  - raw/literature/pdfs/01_02_03-llm-based-rec/2026_ACL_CiteGuard.pdf
  - raw/literature/notes/01_02_03-llm-based-rec/2026_ACL_CiteGuard.md
citekey: Choi2026CiteGuard
tags:
  - literature
  - scholarly-retrieval
---

# CiteGuard: Faithful Citation Attribution for LLMs via Retrieval-Augmented Validation

Yee Man Choi、Xuehang Guo、Yi R. Fung、Qingyun Wang，ACL，2026。原文定位见 §§3–5，表 2–4。[本地 PDF](../../../raw/literature/pdfs/01_02_03-llm-based-rec/2026_ACL_CiteGuard.pdf) · [精读笔记](../../../raw/literature/notes/01_02_03-llm-based-rec/2026_ACL_CiteGuard.md) · [来源页面](https://aclanthology.org/2026.acl-long.282/)

## 研究问题与方法

将引文评价转化为候选出处与作者论述的对齐。CiteGuard 结合检索与迭代核查，对候选引用进行验证，并对人类原引文之外的合理候选进行分析。

## 实验与证据

在 CiteME 上报告归属准确率，并以 CiteMulti 的生物医学和长段落设置检验迁移。表 2 的最佳系统达到 68.1%，表 4 给出跨域结果；文中给出多次运行波动。

## 适用范围与本文关联

归属正确和找到其他可用证据是不同判据。该结果依赖检索与验证配置，不宜与其他论文的人评设置直接作差。

[文献推荐的任务划分](../../concepts/academic-paper-recommendation.md) · [1.2 文献对照表](../../syntheses/survey-paper-recommendation-evidence.md)
