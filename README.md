# 计算机硕士毕业论文 LLM Wiki 工作区

本工作区基于 Andrej Karpathy 的 **LLM Wiki** 思想，并针对 **Antigravity** 的规则与技能体系（`GEMINI.md` + `.agents/rules/` + `.agents/skills/`）进行了适配与增强，旨在将零散的文献、开题报告、科研成果与代码仓库编译为可持续复用的学位论文知识库。

> *"Obsidian is the IDE; the LLM is the programmer; the wiki is the codebase."*

## 核心设计

1. **`raw/`（不可变原始语料）**：只放原始文件，Agent 绝不改动。
2. **`wiki/`（Agent 编译的知识库）**：按“单篇来源 → 方法与代码剖析 → 概念与符号表 → 个人研究账本 → 跨文献综合”五层组织，并由 `index.md` 与 `log.md` 保持可检索与可追溯。
3. **`thesis/`（论文产出层）**：基于已编译知识库撰写与润色各章节，所有引用锚定 `thesis/references.bib`。

## 目录一览

```text
thesis/
├── GEMINI.md                  # Antigravity 全局工作区指令
├── .agents/
│   ├── rules/                 # 随文件上下文自动触发的局部约束
│   └── skills/                # 五大核心工作流（含 Python 辅助脚本）
│       ├── wiki-ingest/       # 摄入文献、开题、成果、规范与代码仓库
│       ├── wiki-query/        # 基于知识库检索问答并回写沉淀
│       ├── wiki-lint/         # 确定性脚本 + 语义体检知识库
│       ├── thesis-write/      # 证据驱动的章节起草
│       └── thesis-polish/     # 学术润色、去 AI 腔与引用核验
├── raw/                       # 原始语料投入区（只读）
├── wiki/                      # 结构化 Markdown Wiki（可用 Obsidian 打开）
└── thesis/                    # 论文档案、BibTeX 与章节草稿
```

## 日常使用指南

### 第一步：初始化个人档案与原始材料
1. 将开题报告、个人论文/实验记录、参考文献 PDF、方法代码仓库、学校格式要求与参考学位论文放入 `raw/` 对应子目录（详见 [raw/README.md](raw/README.md)）。
2. 可以先让 Antigravity 读取开题报告并填充 [thesis/profile.md](thesis/profile.md)。

### 第二步：知识摄入（Ingest）
把资料丢进 `raw/` 后，直接告诉 Agent：
- “请把 `raw/proposal/` 下的开题报告摄入知识库，并初始化 `thesis/profile.md`。”
- “请摄入 `raw/literature/` 下新增的论文，更新研究现状综合页和 `references.bib`。”
- “请剖析 `raw/code/xxx/` 代码仓库，整理它的模型结构、损失函数和训练配置到 `wiki/methods/`。”

### 第三步：知识查询与沉淀（Query）
- “结合知识库，对比 XX 方法和 YY 方法在时序建模上的差异，并将对比结论沉淀到 `wiki/syntheses/`。”
- “从我现有的研究结果看，研究点二相比基线有哪些可讲的创新点？”

### 第四步：论文写作与润色（Write & Polish）
- “根据 `wiki/` 和 `thesis/profile.md`，先列出‘第一章 1.2 国内外研究现状’的论证大纲和证据映射，确认后起草正文。”
- “请润色 `thesis/drafts/chapter1.md` 的这一段，检查学术表达、术语符号一致性，并核对每一处引用是否有证据支撑。”

### 第五步：定期体检（Lint）
- “对知识库执行一次 `wiki-lint`，检查未摄入的 `raw/` 文件、断链、孤儿页面以及文献间的口径矛盾。”
