---
title: "以自注意力建立序列依赖"
type: source
status: verified
created: 2026-12-01
updated: 2026-12-01
source:
  - raw/literature/pdfs/02_02-pretrain-llm/2017_NeurIPS_Transformer.pdf
citekey: Vaswani2017Transformer
tags:
  - literature
  - transformer
---

# Attention Is All You Need

Vaswani 等，NeurIPS 2017。第 3.1–3.3 节、图 1–2 给出网络与注意力公式，第 4 节表 1 比较复杂度，第 6 节表 2–3 给出翻译与消融实验。 [本地 PDF](../../../raw/literature/pdfs/02_02-pretrain-llm/2017_NeurIPS_Transformer.pdf) · [正式发表页面](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)

纸本页码按出版方目录及归档论文的 11 页篇幅核定为 5999–6009。[出版方目录，第 41 页](https://www.proceedings.com/content/039/039083webtoc.pdf#page=41)

## 研究问题

递归编码器需要沿序列逐步传播信息。作者研究能否只用注意力和逐位置前馈层完成序列转换，同时保留对远距离词元关系的建模能力。

## 输入、方法与预测目标

输入是平行句对。源句的词元嵌入与位置编码相加，经多层双向自注意力和前馈网络形成编码序列。解码端对右移的译文前缀使用带因果掩码的自注意力，再以编码序列为键和值做交叉注意力。多个头独立投影和聚合，拼接后再作输出投影。训练预测下一目标词元，推理逐步生成译文。

## 实验与证据

WMT 2014 英德与英法训练语料分别约 450 万、3,600 万条平行句对。表 2 在 newstest2014 上给出 Transformer-big 的 BLEU，英德为 28.4，英法为 41.0。BLEU 以生成译文与参考译文的词组匹配衡量翻译质量，越高越好。表 3 另在英德开发集比较词元级困惑度、BLEU、参数量。基准八头模型为 25.8 BLEU，单头变体为 24.9。上述为归档 PDF 表格数值，会议网页摘要的数值与之有出入。

## 局限与本论文的联系

作者在结论中将受限局部注意力处理大输入及减少生成的顺序依赖列为后续问题。第 2.2.1 节据此解释自注意力及掩码。第 3 章和第 4 章使用的是由这一架构衍生出的文本编码与生成能力。 [草稿 2.2](../../../thesis/drafts/02_02_pretraining_and_large_language_models.md)
