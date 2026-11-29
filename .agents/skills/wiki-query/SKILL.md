---
name: wiki-query
description: >-
  Query and synthesize answers from the compiled thesis wiki (navigating wiki/index.md
  first, then reading targeted pages across sources, methods, concepts, own-work, and
  syntheses), and file high-value answers or comparison matrices back into wiki/. Use
  this skill when the user asks research questions, requests method comparisons, explores
  thesis positioning, or wants to clarify concepts using the knowledge base.
---

# Wiki Query & Compounding Workflow

遵循 Karpathy LLM Wiki 的 **Query → Compound** 循环：优先从已编译的 `wiki/` 导航作答，并将有长期价值的分析沉淀回知识库，使知识随问答不断复利增长。

## 执行步骤

1. **目录定位（先查 `index.md`）**
   - 首先阅读 `wiki/index.md`（必要时结合 `thesis/profile.md`），锁定最相关的 `sources/`、`methods/`、`concepts/`、`own-work/` 与 `syntheses/` 页面。
   - **禁止**在未查 `wiki/index.md` 的情况下直接全量扫描 `raw/`。

2. **按需钻取与证据交叉核验**
   - 阅读选中的 `wiki/` 页面，梳理不同文献或个人研究之间的支撑关系与差异。
   - 仅当 `wiki/` 中缺少某个具体公式细节、消融数字或原话依据（或页面标为 `needs-review`）时，才按 `source:` 字段回溯 `raw/` 核对原文并顺手补全对应 Wiki 页。

3. **形成有出处的回答**
   - 明确区分：
     - **已有文献结论**（标注 `[AuthorYear]` 与对应 `wiki/sources/` 链接）；
     - **代码实现事实**（标注对应 `wiki/methods/` 与代码路径）；
     - **个人已有研究成果**（标注 `wiki/own-work/` 链接）；
     - **基于证据的推论或尚缺证据的空白**（显式标记为“推断”或 `[待核验]`）。

4. **高价值结论回写沉淀（Compounding）**
   - 如果本次问答产生了**跨文献对比矩阵、研究现状归类结论、核心概念辨析、或研究点切入论证**，主动询问用户（或按用户要求直接执行）：
     - 将其写入或并入 `wiki/syntheses/<slug>.md` 或 `wiki/concepts/<slug>.md`；
     - 同步更新 `wiki/index.md`；
     - 在 `wiki/log.md` 末尾追加 `## [YYYY-MM-DD] query | <沉淀主题>` 记录。
   - 简单一次性事实查询无需强行新建页面，保持知识库精炼高信噪比。
