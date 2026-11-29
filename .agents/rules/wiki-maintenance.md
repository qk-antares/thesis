---
trigger: glob
globs: "wiki/**"
description: "Maintain LLM Wiki schema, relative markdown links, index.md catalog, and append-only log.md."
---

# Wiki Layer Maintenance Rules (`wiki/**`)

1. **遵循 Schema**：新建或更新 `wiki/` 内任意内容页前，需符合 `wiki/schema.md` 定义的目录归属、文件命名（小写连字符 `kebab-case.md`）和 YAML Frontmatter 规范。
2. **标准相对链接**：页面间交叉引用优先使用标准相对 Markdown 链接（如 `[TGN](../methods/tgn.md)`），确保在 Antigravity IDE、GitHub 与 Obsidian 中均可无障碍跳转。
3. **索引同步**：凡在 `wiki/` 下新增、重命名、合并或大幅改写页面，**必须**同步更新 `wiki/index.md` 中对应分类下的条目与一句话摘要。
4. **日志追加**：每次完成一批 `ingest`、`query`（涉及回写）或 `lint` 修复后，**必须**在 `wiki/log.md` 末尾以 `## [YYYY-MM-DD] <operation> | <summary>` 格式追加记录；禁止删改历史日志。
5. **严禁空洞占位**：不在 `wiki/` 中生成空壳对比表或未读原文的臆测总结；尚未核验的信息应显式标注 `[待核验]` 或 `[未提取]`。
