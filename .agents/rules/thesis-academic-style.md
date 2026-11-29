---
trigger: glob
globs: "thesis/**"
description: "Enforce Chinese/English CS master thesis academic style, notation consistency, and citation grounding."
---

# Thesis Writing & Polishing Rules (`thesis/**`)

1. **学术风格与去“AI味”**：
   - 计算机科学与技术专业中文硕士学位论文应严谨、客观、克制、逻辑递进清晰。
   - 避免空洞套话与常见 AI 模板腔（如“值得注意的是”、“总而言之”、“在当今时代背景下”、“极大地提升了……展现出前所未有的潜力”、“不仅……而且……从而为……奠定了坚实基础”等高频空泛句式）。
   - 用具体问题、机制约束、复杂性/瓶颈分析替代情绪化修饰词。
2. **术语与符号一致性**：
   - 专业术语首次出现建议采用“中文全称（English Full Name, 缩写）”格式（如“图神经网络（Graph Neural Network, GNN）”），后文统一使用约定形式。
   - 数学符号与变量命名必须与 `thesis/profile.md` 及 `wiki/concepts/` 保持一致，避免同一符号在不同章节含义冲突。
3. **证据锚定与引用零幻觉**：
   - 每一个明确的方法归因、性能对比或文献观点都必须可追溯到 `wiki/sources/`、`wiki/methods/` 或 `wiki/own-work/`，并在 `thesis/references.bib` 中存在对应条目。
   - 撰写或润色时不得自行捏造参考文献年份、作者、数据集数值或未在 `wiki/own-work/` 中记录的实验提升幅度；若证据不足，插入显式占位标记（如 `[待补充引用: ...]` 或 `[待补充实验数据: ...]`）。
