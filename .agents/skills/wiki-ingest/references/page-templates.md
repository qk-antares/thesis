# Wiki 页面标准模板参考

所有页面均使用标准 YAML Frontmatter 与相对 Markdown 链接。

---

## 1. 文献源页 (`wiki/sources/<类目>/<author>-<year>-<slug>.md`)

```markdown
---
title: "<Method/Paper Short Name>: <Paper Title>"
type: source
status: verified
created: YYYY-MM-DD
updated: YYYY-MM-DD
source:
  - raw/literature/pdfs/<类目>/<filename>.pdf
  - raw/literature/notes/<类目>/<filename>.md
citekey: Author2024Slug
tags:
  - literature
  - <topic-tag>
---

# <Paper Title>

- **作者与发表信息**：Author1, Author2, ... (Venue Year)
- **Citekey**：`Author2024Slug`（见 [references.bib](../../../thesis/references.bib)）
- **原文位置**：`raw/literature/pdfs/<类目>/<filename>.pdf` · `raw/literature/notes/<类目>/<filename>.md`

## 1. 研究动机与解决的核心痛点
- ...

## 2. 核心方法与技术路线
- ...
- 详细机制剖析见：[方法页](../methods/<method-slug>.md)（如已建立）

## 3. 实验设置与主要结论
- **数据集**：...
- **基线方法**：...
- **评估指标与关键结果**：（仅记录原文明确报告的数据）

## 4. 局限性与与本文毕业论文的关联
- **原文/方法局限**：...
- **对本论文的启发或定位**：（支撑研究点 X 的动机 / 作为第 X 章基线 / 对比对象）
```

---

## 2. 方法与代码剖析页 (`wiki/methods/<method-slug>.md`)

```markdown
---
title: "<Method Name> 方法与代码剖析"
type: method
status: verified
created: YYYY-MM-DD
updated: YYYY-MM-DD
source:
  - raw/literature/pdfs/<类目>/<paper>.pdf
  - raw/code/<repo-dir>
citekey: Author2024Slug
tags:
  - method
  - codebase
---

# <Method Name>

- **对应文献**：[文献笔记](../sources/<类目>/<author>-<year>-<slug>.md)
- **代码仓库**：`raw/code/<repo-dir>`

## 1. 算法思想与模型架构
- 输入输出定义、核心模块流向

## 2. 关键公式与代码映射
| 机制 / 公式模块 | 数学表达或核心逻辑 | 代码实现位置 | 关键实现细节/默认超参 |
| :--- | :--- | :--- | :--- |
| 模块 A | ... | `src/model.py` (`ClassName.forward`) | ... |

## 3. 数据流、训练配置与评估口径
- 数据预处理：...
- 损失函数与优化器：...
- 评估指标实现细节：...

## 4. 论文描述与代码实现的差异 / 局限性
- ...
```

---

## 3. 个人研究与实验页 (`wiki/own-work/rp<N>-<slug>.md`)

```markdown
---
title: "研究点 <N>：<名称>"
type: own-work
status: draft
created: YYYY-MM-DD
updated: YYYY-MM-DD
source:
  - raw/proposal/<file>.md
  - raw/own-research/<file>
tags:
  - own-work
  - research-point-<N>
---

# 研究点 <N>：<名称>

- **对应论文章节**：第 X 章
- **针对的现有工作局限**：[关联方法/综合页](../syntheses/...)

## 1. 核心设计思路与创新点
1. ...

## 2. 实验设置与数据集
- 数据集划分与统计口径：...
- 对比基线（关联至 `wiki/methods/`）：...

## 3. 主实验与消融实验证据账本
> 严禁填写未验证或推测的数值；待补充项统一标记 `[待补充实验]`。

| 模型 / 变体 | 数据集 A | 数据集 B | 备注 / 原始记录来源 |
| :--- | :--- | :--- | :--- |
| ... | ... | ... | ... |

## 4. 关键结论与可写作论点
- ...
```

---

## 4. 概念与符号页 (`wiki/concepts/<slug>.md`)

```markdown
---
title: "核心概念与全局符号约定"
type: concept
status: verified
created: YYYY-MM-DD
updated: YYYY-MM-DD
source:
  - thesis/profile.md
tags:
  - concept
  - notation
---

# 核心概念与全局符号约定

## 1. 专业术语中英文对照表
| 中文术语 | 英文全称 | 缩写 | 首次出现约定 |
| :--- | :--- | :--- | :--- |
| ... | ... | ... | ... |

## 2. 全局数学符号表
| 符号 | 含义 | 维度 / 类型 | 使用章节 |
| :--- | :--- | :--- | :--- |
| $\mathcal{G}$ | ... | ... | 第 2~4 章 |
```

---

## 5. 跨文献综合页 (`wiki/syntheses/<slug>.md`)

```markdown
---
title: "<主题> 跨文献综合与演进分析"
type: synthesis
status: verified
created: YYYY-MM-DD
updated: YYYY-MM-DD
source:
  - wiki/sources/...
tags:
  - synthesis
  - literature-review
---

# <主题> 跨文献综合

## 1. 技术分类树 / 演进脉络
- 第一类方法：...
- 第二类方法：...

## 2. 横向对比矩阵
| 方法 | 年份 | 核心思想 | 输入信号 | 主要优势 | 共同/典型瓶颈 | 来源 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ... | ... | ... | ... | ... | ... | [笔记](../sources/...) |

## 3. 对本文研究的切入点支撑
- ...
```
