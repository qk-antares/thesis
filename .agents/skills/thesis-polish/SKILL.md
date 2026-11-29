---
name: thesis-polish
description: >-
  Polish, tighten, and fact-check thesis paragraphs or full draft files in thesis/drafts/
  for Chinese/English CS master's thesis academic quality, de-AI-ified phrasing, notation
  and terminology consistency against wiki/concepts/, and strict citation/evidence grounding
  against wiki/ and thesis/references.bib. Use this skill when the user asks to polish,
  refine, proofread, rewrite, or review a paragraph or draft section.
---

# Thesis Polish & Verification Workflow

“润色”不只是改通顺句子，而是**学术表达升级 + 术语符号对齐 + 证据链审计**的组合动作。

## 第一步：定位输入与参考基准

1. 读取待润色文本（用户直接粘贴的段落，或 `thesis/drafts/` 下的指定文件）。
2. 读取 `thesis/profile.md`、相关 `wiki/concepts/`（术语与符号表）、`wiki/style-guides/`（若有），以及段落所涉及的 `wiki/sources/`、`wiki/own-work/` 与 `thesis/references.bib`。

## 第二步：五维审校与改写

按以下五个维度逐一检查并改进文本：

1. **证据与引用锚定（最高优先级）**
   - 检查文中的每一处文献归因、方法对比或性能断言：是否在 `wiki/` 与 `thesis/references.bib` 中有真实依据？
   - 发现无依据或夸大的表述（如原文仅说“缓解了稀疏性”，草稿写成“彻底解决了冷启动问题”）时，**降噪为忠实表述**，或标出 `[待核验引用/数据]`。
2. **术语与数学符号一致性**
   - 统一同一概念的中英文译名与缩写（首次出现“中文全称（English Full Name, 缩写）”，后文一致）。
   - 核对数学符号是否与 `thesis/profile.md` 及 `wiki/concepts/notation-conventions.md` 冲突。
3. **逻辑流与段落架构**
   - 保证段首有明确的主题句（Topic Sentence），句间具有清晰的因果、递进或转折逻辑。
   - 合并语义重复句，删去冗余背景铺垫，将长难句拆分为结构清晰的学术短句/复合句。
4. **去“AI 腔”与学术语域对齐**
   - 清除空洞连接词与套话（如“值得注意的是”、“显而易见”、“总而言之”、“在当今大数据时代”、“极大地赋能了”、“为……奠定了坚实基础”等）。
   - 将抽象空泛的赞美词替换为具体的机制性描述（如说明“降低了信息传递的噪声累积”而非“显著提升了模型表征能力”）。
5. **格式与排版规范**
   - 检查图/表/公式/章节交叉引用编号表述是否规范（如“如图 3-1 所示”、“如式 (3-2) 所示”），检查引用 Key 格式是否统一。

## 第三步：输出交付

- 若用户粘贴的是短段落：直接给出**润色后版本** + **关键修改说明与事实核查提示**（列出修改原因、术语对齐项及任何缺乏知识库依据的断言）。
- 若用户指定的是 `thesis/drafts/` 中的文件：在征得明确意图或直接编辑原文件（保留原有正确引用与数值）后，用简明摘要汇报主要修改点与仍需用户补充的证据缺口。
