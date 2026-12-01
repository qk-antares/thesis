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

## 文献分类导航

PDF 放在 `raw/literature/<类目>-pdf/`，已有精读笔记和阅读索引放在同名的 `-notes/`，编译页放在 `wiki/sources/<类目>/`。一篇论文按主要用途选一个类目。通用模型按技术基础归档，直接面向文献推荐的方法按对应的研究现状归档。例如，TGN 属于图表示学习，TGN-TRec 属于基于学术网络的推荐。

| 类目 | 章节与主题 | 论文全文 | 原始笔记 | Wiki 编译页 |
| --- | --- | --- | --- | --- |
| `content-based-rec` | 1.2.1 基于文献内容的推荐方法 | [PDF](literature/content-based-rec-pdf/) | [笔记](literature/content-based-rec-notes/) | [Wiki](../wiki/sources/content-based-rec/) |
| `network-based-rec` | 1.2.2 基于学术网络的推荐方法 | [PDF](literature/network-based-rec-pdf/) | [笔记](literature/network-based-rec-notes/) | [Wiki](../wiki/sources/network-based-rec/) |
| `llm-based-rec` | 1.2.3 基于大语言模型的推荐方法 | [PDF](literature/llm-based-rec-pdf/) | [笔记](literature/llm-based-rec-notes/) | [Wiki](../wiki/sources/llm-based-rec/) |
| `pretrain-llm` | 2.1 预训练与大语言模型技术 | [PDF](literature/pretrain-llm-pdf/) | [笔记](literature/pretrain-llm-notes/) | [Wiki](../wiki/sources/pretrain-llm/) |
| `gnn` | 2.2 图表示学习方法 | [PDF](literature/gnn-pdf/) | [笔记](literature/gnn-notes/) | [Wiki](../wiki/sources/gnn/) |
| `rag` | 2.3 检索增强生成 | [PDF](literature/rag-pdf/) | [笔记](literature/rag-notes/) | [Wiki](../wiki/sources/rag/) |
| `other` | 跨章节 其他资料 | [PDF](literature/other-pdf/) | [笔记](literature/other-notes/) | [Wiki](../wiki/sources/other/) |

`other` 收录跨章节使用的 SciCite 引用意图标注、开题资料编译页，以及当时跨主题整理的[引文推荐精读索引](literature/other-notes/citation-recommendation-index.md)和[时序图精读索引](literature/other-notes/temporal-graph-index.md)。各篇论文和笔记仍可从索引表直接打开。

## 使用提示

- 放好新资料后，只需向 Antigravity 发送类似指令即可触发 `wiki-ingest`：
  - “请摄入 `raw/proposal/` 下的材料，并同步初始化 `thesis/profile.md`。”
  - “请把 `raw/literature/` 新增的论文摄入知识库，并更新 `thesis/references.bib`。”
  - “请剖析 `raw/code/xxx/` 代码仓库，整理核心算法与实现细节到 `wiki/methods/`。”
