# `raw/` 原始语料投入区（只读）

本目录是整个 LLM Wiki 的**不可变原始真相源（Immutable Source of Truth）**。请按类别将原始材料放入对应子目录；Agent 只会读取并编译它们到 `wiki/`，绝不会修改或删除这里的原文件。

## 子目录约定

| 子目录 | 存放内容 | 建议命名格式 |
| :--- | :--- | :--- |
| `proposal/` | 开题报告、中期检查、任务书、研究框架笔记 | `开题报告.pdf` / `01_研究背景.md` |
| `own-research/` | 研究生期间已发表/在投论文、实验记录、消融结果、图表原件 | `2025_MyPaper.pdf` / `exp_results_v1.md` |
| `literature/` | 毕业论文相关的参考文献 PDF、笔记或导出的 `.bib` | `2024_Author_MethodName.pdf` |
| `code/` | 相关研究方法的代码仓库与个人实验代码仓（可为子目录或 git clone） | `repo-name/` |
| `guidelines/` | 学院/学校学位论文撰写规范、格式手册、盲审评分标准 | `学位论文撰写规范.pdf` |
| `templates/` | 师兄师姐优秀硕士学位论文范文、LaTeX/Word 官方模板 | `2025_姓名_论文题目.pdf` |

## 使用提示

- 放好新资料后，只需向 Antigravity 发送类似指令即可触发 `wiki-ingest`：
  - “请摄入 `raw/proposal/` 下的材料，并同步初始化 `thesis/profile.md`。”
  - “请把 `raw/literature/` 新增的论文摄入知识库，并更新 `thesis/references.bib`。”
  - “请剖析 `raw/code/xxx/` 代码仓库，整理核心算法与实现细节到 `wiki/methods/`。”
