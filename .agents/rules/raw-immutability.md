---
trigger: glob
globs: "raw/**"
description: "Enforce strict immutability and provenance discipline for raw source files in raw/."
---

# Raw Layer Rules (`raw/**`)

1. **`raw/` 是绝对只读的原始真相源（Source of Truth）**：
   - 不得修改、覆盖、格式化或删除 `raw/` 中的论文 PDF、开题报告、个人实验原始记录、代码仓库或格式规范文件。
   - 若需要提取 PDF 文本或扫描代码仓库，将解析结果临时输出或直接编译为 `wiki/` 下的结构化笔记，切勿把提取出的 `.txt` 垃圾文件留在 `raw/` 中。
2. **代码仓库处理原则**：
   - `raw/code/` 中的代码仓库仅供剖析与溯源，禁止为了做笔记而修改其中的源码或运行会改写数据集/权重的破坏性命令。
3. **溯源标注**：
   - 任何从 `raw/` 编译出的 `wiki/` 页面，必须在 YAML Frontmatter 的 `source` 字段中精确记录对应的 `raw/...` 相对路径。
