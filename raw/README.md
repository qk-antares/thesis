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

文献目录拆分为 `raw/literature/pdfs/` 与 `raw/literature/notes/`，分别保存原始论文 PDF 与精读笔记；两侧与 `wiki/sources/` 采用完全一致的章节前缀子目录。**归档原则：按文献在正文中的首次出现位置归入单一类目**（例如 `SciBERT` 首次出现在 1.2.1，故归入 `01_02_01-content-based-rec`；`HGT` 首次出现在 1.2.2，故归入 `01_02_02-network-based-rec`；`HippoRAG 2` 首次出现在 1.2.3，故归入 `01_02_03-llm-based-rec`）。

| 目录名 | 章节与主题 | 论文全文 | 精读笔记 | Wiki 编译页 |
| --- | --- | --- | --- | --- |
| `01_02_01-content-based-rec` | 1.2.1 基于文献内容的推荐方法 | [PDF](literature/pdfs/01_02_01-content-based-rec/) | [笔记](literature/notes/01_02_01-content-based-rec/) | [Wiki](../wiki/sources/01_02_01-content-based-rec/) |
| `01_02_02-network-based-rec` | 1.2.2 基于学术网络的推荐方法 | [PDF](literature/pdfs/01_02_02-network-based-rec/) | [笔记](literature/notes/01_02_02-network-based-rec/) | [Wiki](../wiki/sources/01_02_02-network-based-rec/) |
| `01_02_03-llm-based-rec` | 1.2.3 基于大语言模型的推荐方法 | [PDF](literature/pdfs/01_02_03-llm-based-rec/) | [笔记](literature/notes/01_02_03-llm-based-rec/) | [Wiki](../wiki/sources/01_02_03-llm-based-rec/) |
| `02_01-gnn` | 2.1 图表示学习方法 | [PDF](literature/pdfs/02_01-gnn/) | [笔记](literature/notes/02_01-gnn/) | [Wiki](../wiki/sources/02_01-gnn/) |
| `02_02-pretrain-llm` | 2.2 预训练与大语言模型技术 | [PDF](literature/pdfs/02_02-pretrain-llm/) | [笔记](literature/notes/02_02-pretrain-llm/) | [Wiki](../wiki/sources/02_02-pretrain-llm/) |
| `02_03-rag` | 2.3 检索增强生成 | [PDF](literature/pdfs/02_03-rag/) | [笔记](literature/notes/02_03-rag/) | [Wiki](../wiki/sources/02_03-rag/) |
| `other` | 拓展文献与跨主题索引 | [PDF](literature/pdfs/other/) | [笔记](literature/notes/other/) | [Wiki](../wiki/sources/other/) |

`other` 收录暂未在 1.2/2 章引用的拓展文献（如 `SciRGC`）、开题资料编译页，以及跨主题整理的历史精读索引：[引文推荐精读索引](literature/notes/other/citation-recommendation-index.md)、[时序图精读索引](literature/notes/other/temporal-graph-index.md)与[HippoRAG 系列精读索引](literature/notes/other/hipporag-index.md)。各篇论文和笔记仍可从索引表直接打开。

## 使用提示

- 放好新资料后，只需向 Antigravity 发送类似指令即可触发 `wiki-ingest`：
  - “请摄入 `raw/proposal/` 下的材料，并同步初始化 `thesis/profile.md`。”
  - “请把 `raw/literature/` 新增的论文摄入知识库，并更新 `thesis/references.bib`。”
  - “请剖析 `raw/code/xxx/` 代码仓库，整理核心算法与实现细节到 `wiki/methods/`。”
