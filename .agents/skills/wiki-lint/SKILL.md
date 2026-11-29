---
name: wiki-lint
description: >-
  Audit the thesis knowledge base health using deterministic checks (uningested raw/
  files, broken links, orphan wiki pages, index.md drift, frontmatter schema errors,
  and missing BibTeX keys) plus semantic review for contradictions, stale claims, and
  terminology inconsistency. Use this skill when the user asks to check, lint, audit,
  clean up, or verify consistency across raw/, wiki/, and thesis/.
---

# Wiki Lint Workflow

结合**确定性脚本审计**与 **LLM 语义体检**，定期保持知识库健康、可信且无漂移。

## 第一阶段：确定性结构体检

运行仓库内置的零依赖体检脚本：

```bash
python3 .agents/skills/wiki-lint/scripts/lint_wiki.py
```

重点检查脚本输出的六类结构问题：
1. **未摄入的原始资料 (`Uningested raw items`)**：`raw/` 中存在但尚未在任何 `wiki/` 页面 `source:` 字段中登记的文件或代码仓库。
2. **索引漂移 (`Index drift`)**：`wiki/` 页面漏记于 `wiki/index.md`，或 `index.md` 指向不存在的路径。
3. **孤儿页面 (`Orphan pages`)**：除 `index.md` 外没有任何其他知识页反向引用的页面。
4. **断链与失效溯源 (`Broken links / missing sources`)**：相对 Markdown 链接或 Frontmatter 中的 `source:` 路径无效。
5. **Schema 缺失 (`Frontmatter issues`)**：缺少 `title`、`type`、`status` 或 `updated` 等必填字段。
6. **BibTeX 缺失 (`Missing citekeys`)**：`wiki/` 或 `thesis/drafts/` 引用的 `citekey` 在 `thesis/references.bib` 中找不到对应条目。

## 第二阶段：LLM 语义与学术一致性体检

抽查或重点审阅近期更新的页面、标记为 `needs-review` 的页面以及 `wiki/own-work/` 与 `wiki/syntheses/`，检查：
1. **口径矛盾**：同一数据集划分、评价指标、基线数值或某篇论文结论在不同页面之间是否冲突。
2. **符号与术语漂移**：`wiki/own-work/`、`wiki/methods/` 与 `wiki/concepts/notation-conventions.md` / `thesis/profile.md` 中的符号定义是否一致。
3. **过时标记 (`superseded` / `needs-review`)**：开题阶段假设是否已被后续实验推翻但仍留在综述页中未标注替代关系。
4. **综合缺口**：是否有多篇相关 `wiki/sources/` 尚未归并入 `wiki/syntheses/`，或存在缺失的跨方法对比维度。

## 第三阶段：修复与审计留痕

1. 发现结构性小问题（如漏加 `index.md`、修复明确断链）可直接修正；涉及学术结论冲突或数据存疑时，**先标为 `status: needs-review` 并向用户报告**，不擅自拍板删改事实。
2. 在 `wiki/log.md` 末尾追加一条 `## [YYYY-MM-DD] lint | 知识库健康体检` 记录，汇总本次发现的问题数、已修复项与待用户裁决的冲突项。
