---
title: "局部与全局引文推荐的代码、评测样本与时序数据选型"
type: synthesis
status: verified
created: 2026-12-03
updated: 2026-12-04
source:
  - wiki/syntheses/survey-paper-recommendation-evidence.md
  - wiki/own-work/rp1-paper-representation-learning.md
  - wiki/own-work/rp2-intent-guided-paper-recommendation.md
tags:
  - citation-recommendation
  - datasets
  - temporal-evaluation
---

# 局部与全局引文推荐的代码、评测样本与时序数据选型

## 1. 两个研究点需要什么数据

**研究点一需要标题、摘要、发表时间和有向引文关系。研究点二在这四项上，还需要能对齐到具体引文边或引用位置的施引句。** 两个研究点可以共用论文表和引文表，前者用稳定 ID 标识论文，后者用两个 ID 表示“施引论文 A 引用被引论文 B”。[研究点一方案](../own-work/rp1-paper-representation-learning.md) · [研究点二方案](../own-work/rp2-intent-guided-paper-recommendation.md)

| 实验 | 一条样本如何构成 |
| --- | --- |
| 研究点一 · 时序引文预测 | 用每篇论文的标题、摘要编码节点。以带时间的 A → B 为正例，从查询时已公开的候选论文中采负例。另做**文献主题分类**时，每篇参评论文还需要学科标签。 |
| 研究点二 · 局部推荐 | 输入 A 的标题、摘要和遮蔽目标的施引句或引用位置窗口，标签为该位置实际引用的论文 ID。同一篇 A 多次引用 B 时可以保留多个位置。 |
| 研究点二 · 全局推荐 | 输入 A 的标题和摘要，标签为 A 在候选库中实际引用的论文集合，按被引 ID 去重。局部与全局推荐均用查询前的引文计算候选表示，且需要从历史边取回对应的施引语境。 |

**年份可以作为边的时间戳。** 若 A 在 2016 年引用 B，这条边记在 2016 年。按整年评测时，用截至 2015 年底的候选、引文及施引句预测 2016 年的查询，待该年查询全部完成后再更新图。同年边单列，时序预测按施引论文划分。若语料提供多个全文版本，应记录实际读取的版本及其公开时间，不能把后续版本中的引文一律提前到首版。

已下载的五套小型语料如何生成训练与评测样本，见[标准数据集格式评审稿](../own-work/standard-citation-dataset.md)。

## 2. 可以直接使用或简单处理后使用的数据集

### 仅用于研究点一

| 数据集与获取入口 | 可以做什么 | 下载后的结构与所需处理 |
| --- | --- | --- |
| **ogbn-arxiv** [引文图与标签](https://ogb.stanford.edu/docs/nodeprop/) · [标题摘要表](https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz) | **时序引文预测＋主题分类**。有发表年和 40 类计算机科学主题标签，缺逐边施引句。 | 图中边为“施引节点号 → 被引节点号”。用 `nodeidx2paperid.csv.gz` 将节点号映射到 MAG ID，再接 `titleabs.tsv` 的 ID、标题、摘要三列。分类可用官方切分，引文预测按施引年份切边。[联表说明](https://github.com/snap-stanford/ogb/discussions/175) |
| **Citeomatic DBLP、PubMed** [DBLP 文件][dblp] · [PubMed 文件][pubmed] | **时序引文预测**。两库全量核实有文本、年份和库内引文，缺施引句及现成学科标签。 | 各下载一个 `corpus.json`，每行一篇。读 `id, title_raw, abstract_raw, year, out_citations`，把参考列表展开成边。可分别用于计算机科学与生物医学实验。 |
| **Citeomatic OpenCorpus** [数据文件][oc] | **时序引文预测**。作者按年份构造切分，抽查记录具备同样四项。全库可保留的边数待统计，缺施引句及现成学科标签。 | 文件格式同上。先用全库 ID 筛出能匹配两端的边，再按整年切分。原切分允许同一年份跨组。 |

### 可同时用于研究点一和研究点二

| 数据集与获取入口 | 可以做什么 | 使用条件 |
| --- | --- | --- |
| **unarXive 2024** [下载](https://doi.org/10.5281/zenodo.17431594) · [样本][unar-sample] | **时序引文预测、主题分类、局部与全局推荐**。作为两章主语料，可先取有学科标签、引文两端能用库内 ID 对齐的计算机科学子集。 | 从正文引用标记定位句子，从参考条目取目标 ID，保留两端题摘、时间齐全的记录。以所用全文版本定时，可避免把修订时新增的引文提前计入。 |
| **ArSyTa** [固定版本数据](https://huggingface.co/datasets/goyalkaraniit/ArSyTa/tree/f105e66a49ee9e2a81c04dc903a20063d6e52afc) | **时序引文预测、主题分类、局部与全局推荐**。按施引论文汇总去重，可得到库内已解析的篇级引用标签。 | 474,341 个论文 ID 均可还原 arXiv 编号年月。用施引论文编号月份近似引文时间，保留被引论文在更早月份已进入 arXiv 的记录，或按整年筛选。实际引用出现在哪个版本仍未知。见 A.3。 |
| **HAtten FullTextPeerRead** [下载][peer] | **时序引文预测＋位置级推荐**，适合先做小规模验证。 | 4,837 篇全部有题摘和年份，16,669 个引用位置已对齐两端。归一化年份，重划年度验证集即可。 |
| **HAtten ACL-200** [下载][acl] | **时序引文预测＋位置级推荐**，原查询已按年份分组。 | 19,776 篇题摘字段均非空，但有标题误抽为符号、摘要误抽为邮箱的实际端点。需要完整题摘时先核对或修复。ACL ID 可解年，另有 16,991 篇可从官方书目精确补到单一月份。[端点与月份核验](../own-work/standard-citation-dataset.md) |
| **HAtten 自建 arXiv** [下载][hat-arxiv] | **时序引文预测＋位置级推荐**，适合较大规模实验。 | 1,661,201 篇全部有题摘、年和月。年份取自预印本元数据。原验证和测试同在 2020 年，按年评测时须统一历史截止时间。 |
| **HAtten RefSeer 的有效年份子集** [下载][refseer] | **时序引文预测＋位置级推荐**。 | 624,957 篇中有 480,689 篇的题摘、年份可用。保留两端均属这部分论文的引文，剩余 23.1% 论文需补年份才能纳入。 |

**HAtten 四库的全局推荐标签可以从位置记录构造。** 按施引论文汇总所有被引 ID，再去重并限制到历史候选库，即可评测“已解析引用集合”的召回。若实验要求恢复完整参考文献表，还需核验未解析引用的覆盖率。四库提供的是引用位置附近的窗口，可能截断句子，且尚未核实有统一学科标签。

**下载后如何从原始文件得到一个引用位置**

| 发布格式 | 实际记录及联表方式 |
| --- | --- |
| **HAtten 四库** | `papers.json` 按论文 ID 存题摘；`contexts.json` 按位置 ID 存 `citing_id, refid, masked_text`；`train.json / val.json / test.json` 均为 JSON 数组，每个样本含 `context_id, positive_ids`。例如 FullTextPeerRead 的位置 `1606.03622v1_1409.3215v1_0` 联到一条 **2016 → 2014** 的引文。位置 ID 用于查表，模型输入取遮蔽文本。[作者代码及可读样例][hat-git] |
| **unarXive 2024** | JSONL 每行一篇。样本 `2310.00826` 的摘要在 `abstract.text`，类别为 `cs.CV eess.IV`，`metadata.versions` 记录 v1（2023-10-02）至 v4（2024-09-30）。引言中一处引用的字符范围为 169–218，按 `ref_id` 查 `bib_entries` 得 DOI `10.3390/rs8030166` 和 OpenAlex ID `W2273708466`。该条目标没有 arXiv ID，只用 arXiv ID 建库时应过滤或另行对齐。[官方原始记录][unar-sample] |

### 下载与存储空间

下表按论文实验所需的发布文件计，采用十进制 MB、GB。**十项合计 161.78 GB；暂缓 unarXive 2024 时，其余九项合计 56.91 GB。** 合计是下载后按原格式保存的文件大小，另行解包、建库及生成向量的空间单算。

| 数据集 | 下载后原样保存 | 文件范围 |
| --- | ---: | --- |
| ogbn-arxiv | 153.27 MB | [图包](https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip) 83.06 MB＋[题摘表](https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz) 70.21 MB。解开外层 ZIP 后图目录内文件合计 83.20 MB（内部 CSV 仍是 gzip）。官方文件名为 `titleabs.tsv.gz`，实际是 tar.gz，包内 `titleabs.tsv` 为 209.70 MB。两个包解出后约 292.90 MB，题摘可按 MAG ID 覆盖全部 169,343 个图节点。 |
| [Citeomatic DBLP][dblp] | 135.77 MB | 单个未压缩的 corpus.json。 |
| [Citeomatic PubMed][pubmed] | 167.82 MB | 单个未压缩的 corpus.json。 |
| [Citeomatic OpenCorpus][oc] | 25.78 GB | 单个未压缩的 corpus.json。 |
| [HAtten FullTextPeerRead][peer] | 15.72 MB | 五个核心 JSON。另选作者预生成的重排候选文件需加 520.56 MB。 |
| [HAtten ACL-200][acl] | 199.33 MB | 五个核心 JSON。可选重排候选文件另加 230.88 MB。 |
| [HAtten 自建 arXiv][hat-arxiv] | 5.39 GB | 五个核心 JSON。可选重排候选文件另加 2.57 GB。 |
| [HAtten RefSeer][refseer] | 4.46 GB | 五个核心 JSON，指年份过滤前的完整发布版。可选重排候选文件另加 2.86 GB。 |
| [ArSyTa 固定版本](https://huggingface.co/datasets/goyalkaraniit/ArSyTa/tree/f105e66a49ee9e2a81c04dc903a20063d6e52afc) | 20.60 GB | 五个核心 JSON，其中 contexts.json 占 18.50 GB。另有四个 SciBERT/SPECTER 辅助 JSON，合计 12.54 MB。 |
| [unarXive 2024](https://zenodo.org/records/17431595) | 104.87 GB | 完整 tar.gz。Zenodo 另提供 53.6 kB 预览，未列可单独下载的 CS 子集。作者未给出解包后总大小。 |

HAtten 与 ArSyTa 的五个核心文件均为论文表、上下文表及训练、验证、测试三份划分，下载大小即这些 JSON 的原始文件大小。容量核对于 2026-12-04，依据为作者文件清单、对象响应头及压缩文件目录。

## 附录 A　已引论文的 Git 代码与实际数据集

以[第 1.2 节](../../thesis/drafts/01_02_related_work.md)、[参考文献库](../../thesis/references.bib)及开题引用为范围，按论文题名、方法简称和作者检索 Git，再核对作者仓库、软件归档或数据样本。以下判断针对具体发布版，同名语料经不同作者预处理后可能保留不同字段。

### A.1 Citeomatic · 全局引文推荐

训练用查询论文、真实被引论文和负候选学习排序，测试用查询论文的参考列表作标签。例如 DBLP 中 `id=13` 的论文发表于 2003 年，`out_citations` 的前两个目标为 `21446, 27670`。PubMed 中 `id=1` 的论文发表于 1977 年，前两个目标为 `5594, 5592`。两库的 ID 各自独立。三库均可按年做研究点一的链接预测，研究点二缺逐边施引句。[作者代码](https://github.com/allenai/citeomatic) · [原论文](https://aclanthology.org/N18-1022/)

| 子集 | 节点与引文核验 | 作者切分及本文处理 |
| --- | --- | --- |
| [DBLP][dblp] | 全部 50,227 篇题摘和年份非空（1966–2011），`date` 均为空。212,024 条唯一有向边均在库内，其中 202,039 条为被引年早于施引年，其余为同年非自环 8,858、逆序 978、自环 149。 | 训练 1966–2007，验证 2008，测试 2009–2011。保留原年份分界，按实验年份构造历史图。 |
| [PubMed][pubmed] | 全部 47,347 篇题摘和年份非空（1966–2013），`date` 均为空。975,692 条原始边去重得 975,484 条，均在库内。其中严格跨年 938,314、同年非自环 34,875、逆序 2,278、自环 17。 | 训练 1966–2008，验证 2009，测试 2010–2013。可按与 DBLP 相同的口径做跨领域验证。 |
| [OpenCorpus][oc] | 25,781,226,435 字节的文件等距读取 9 段，每段 1 MiB，得到 2,533 篇。样本题摘和年份齐全（1991–2016），其中 1,639 篇有非空参考列表。尚未全量核对目标 ID 能否回连。 | 加载器按年份排序后按数量切分，同一年可横跨两组。本文若按年评测，需重新设定整年边界。 |

上表先按论文对去重，再比较两端年份。作者的 `get_citations` 允许同年边，复现实验时需区分原任务和本文严格跨年任务。[加载代码](https://github.com/allenai/citeomatic/blob/e1a0f88371f6aa69ba997f331c34e1428987dc4f/citeomatic/corpus.py) · [DBLP/PubMed 转换脚本](https://github.com/allenai/citeomatic/blob/e1a0f88371f6aa69ba997f331c34e1428987dc4f/citeomatic/scripts/convert_kdd_to_citeomatic.py) · [OpenCorpus 转换脚本](https://github.com/allenai/citeomatic/blob/e1a0f88371f6aa69ba997f331c34e1428987dc4f/citeomatic/scripts/convert_open_corpus_to_citeomatic.py)

### A.2 HAtten · 局部引文推荐

原任务用引用位置和正负候选训练，测试先召回再重排。以下统计来自作者发布的四套数据。**四个论文表均已全量核验，前两个小库的引用位置也已全量核验**。RefSeer 和自建 arXiv 的位置表在首、尾及三个等距位置各读取 1 MiB，再将完整记录回连全量论文表。大库的边数均为样本统计。[代码][hat-git] · [作者数据目录](https://drive.google.com/drive/folders/11n4YVHgUPfzetJi-y5voFpmRIjiBM0lQ) · [原论文 §3 与表 1](https://arxiv.org/abs/2112.01206)

| 子集 | 引文与施引文本 | 年份及划分对使用的影响 |
| --- | --- | --- |
| [FullTextPeerRead][peer] | 16,669 个位置均有遮蔽文本和两端 ID。12,696 条不同的库内边中，10,605 条严格跨年、1,995 条同年、96 条逆序。 | 年份覆盖 2007–2017，可将 `2016.0` 等值转为整数。训练和验证均含 2016 年及更早的查询，6,814 条测试查询均来自 2017 年。 |
| [ACL-200][acl] | 63,768 个位置均有遮蔽文本和两端 ID。42,287 条不同的库内边中，40,403 条严格跨年、1,839 条同年非自环、26 条逆序、19 条自环。 | 库内论文 ID 年份为 1979–2015，特殊键 `W15-55-2` 对应 2015 年会议录。教程版查询的训练、验证、测试分别为 2009–2013、2014、2015，与论文表 1 的数量一致。评测查询取自划分文件。[ID 规则](https://aclanthology.org/info/ids/) · [教程数据](https://github.com/nianlonggu/Local-Citation-Recommendation/tree/e46cae55d8aca02a82cebaca6023dae42982bbf6/data/custom) |
| [自建 arXiv][hat-arxiv] | 抽读 5,366 个带遮蔽文本的位置，去重得 3,749 条边，两端均能回连到有年份的论文，3,407 条严格跨年。 | 节点年、月齐全。原训练截止 2019 年，验证取 2020 年 1–2 月，测试取同年 3–4 月。按年建图时两组均读取 2019 年底快照，或另设整年验证、测试集。 |
| [RefSeer][refseer] | 抽读 5,649 个带遮蔽文本的位置，去重得 5,608 条边，两端均能回连，3,766 条严格跨年，1,411 条至少一端年份无效。 | 144,268 篇年份无效，包括字符串 `NULL` 140,162 篇、零值 4,092 篇及其他异常值 14 篇。年份按 1800 至语料截止年 2014 的整数筛选。可使用其余节点形成的子图。 |

### A.3 SymTax · 从 ArSyTa 论文 ID 恢复年月

**若按预印本进入 arXiv 的年月建图，ArSyTa 经简单预处理即可用于两个研究点。** SymTax 从 arXiv 的计算机科学类别选取论文，再把可解析的库内引用关联到目标论文。发布版的 474,341 个节点 ID 全部符合当期的 `YYMM.序号` 规则，年月覆盖 2007-04 至 2023-01，全部有非空标题、摘要和类别。该范围指论文表及映射到库内的引用目标，原文参考书目还可包含库外作品。[原论文第 3 页](https://aclanthology.org/2024.findings-acl.533.pdf#page=3) · [arXiv 编号规则](https://info.arxiv.org/help/arxiv_identifier.html) · [代码](https://github.com/goyalkaraniit/SymTax)

| 文件 | 下载后的记录与核验结果 |
| --- | --- |
| `papers.json` | 全量 474,341 篇，外层键为论文 ID（如 `2201.08122`）。每篇均有相同的十个字段：`title, abstract, preprocessed_title, preprocessed_abstract, authors, authors_ids, categories, categories_full, citations_per_year, total_citations`。`citations_per_year` 是逐年被引次数。 |
| `contexts.json` | 位置 `2103.04556_1609.00451_0` 含 `citing_id, ref_id, citation_context, masked_text, heading`，可从施引文本回连双方论文。 |
| `train.json / val.json / test.json` | 每条含 `context_id, positive_ids`。训练首条 `0704.0090_0712.2789_0` 对应 2007-04 → 2007-12，应从按 arXiv 月份定义的历史候选中剔除。施引论文的参考文献第 10 条明确引用 2005 年的技术报告，而该报告在 2007 年 12 月才上传 arXiv。这是一条真实引用，只是在 4 月的 arXiv 候选库里无法召回。[施引论文参考文献](https://arxiv.org/pdf/0704.0090#page=5) · [被引论文提交历史](https://arxiv.org/abs/0712.2789) |

论文在介绍图节点时提到 publication dates。发布版论文表缺独立发表日期和全文版本时间，文件大小 1,267,199,563 字节，SHA-256 为 `6264efa215502e3a697449fa7edda81ed72f92860cd53af9b6efd462238a3bf1`，与发布方一致。[固定版本与哈希](https://huggingface.co/datasets/goyalkaraniit/ArSyTa/blob/f105e66a49ee9e2a81c04dc903a20063d6e52afc/papers.json) · [论文第 3 页](https://aclanthology.org/2024.findings-acl.533.pdf#page=3)

**过滤后能保留多少数据。** 对固定版本的三个划分文件逐一核对发布哈希并全量解析，共 8,279,214 条位置记录，按施引、被引 ID 去重得 4,046,939 条有向边。每条记录的正例均与位置 ID 中的目标一致，两端均可回连到有题摘的论文。下表按 arXiv 编号时间比较两端，只保留被引论文在更早时间段已入库的正例。统计范围为三个划分文件，施引文本表未逐条核对。[固定版本的划分文件](https://huggingface.co/datasets/goyalkaraniit/ArSyTa/tree/f105e66a49ee9e2a81c04dc903a20063d6e52afc)

| 时间粒度 | 严格早于施引方的引用位置 | 同期位置（先后未定） | 被引方更晚的位置 | 保留的唯一有向边 |
| --- | ---: | ---: | ---: | ---: |
| 按月 | 8,074,419（97.53%） | 71,820 | 132,975 | 3,950,681 |
| 按年 | 7,530,090（90.95%） | 652,386 | 96,738 | 3,709,580 |

**实验口径。** 用施引论文的 arXiv 编号年月近似给边定时。预测某月或某年时，候选与历史图只取上一个时间段结束前的数据。原划分的训练、验证和测试均含 2022 年 12 月的查询，做互斥的时间切分时需按施引论文重新分组。ID 可恢复预印本的编号月份；正式见刊时间、引用首次出现的修订版本仍需独立证据。即便被引论文已先入库，施引句也可能来自后续修订。若实验要求引用在该月确实已出现，需要核对相应版本的正文。

### A.4 其他已确认作者 Git 的工作

| 工作与获取入口 | 实际数据及样本 | 对本文的用途与缺项 |
| --- | --- | --- |
| **NCN** [作者代码](https://github.com/tebesu/NeuralCitationNetwork) | RefSeer 加工包用施引上下文匹配候选标题词序列，附作者表。原实验按施引年份划分，2013 年前训练、2013 年验证、之后测试。 | 可作静态局部对照。加工包中两端完整题摘、逐篇年份及可联通 ID 未核实。若用 RefSeer 做两章年度实验，应取 A.2 核验的发布版。 |
| **CiteBART** [模型及预处理](https://github.com/eyclk/CiteBART) | ACL-200、PeerRead、RefSeer、arXiv。base 输入遮蔽上下文，global 输入另加施引论文题摘，两者均预测该位置的作者–年份引文。 | 可作局部生成对照。作者–年份目标缺唯一论文 ID，加工行也未核实含两端题摘和独立年份；建图宜回到原语料。 |
| **MDCR** [评测代码与数据](https://github.com/zoranmedic/mdcr) | 验证、测试文件以领域和查询论文 ID 为键。`true` 存真实被引 ID，另有 BM25、SPECTER 等六种来源的候选列表。题摘在配套 JSONL。 | 可直接做全局固定候选排序。缺官方训练集和逐边施引句，划分文件无发表时间，配套文本表日期覆盖未核实。 |
| **CiteRAG** [作者仓库](https://github.com/LQgdwind/CiteRAG) · [训练样本](https://github.com/LQgdwind/CiteRAG/blob/HEAD/retriever/train_example.jsonl) · [位置级评测](https://github.com/LQgdwind/CiteRAG/blob/HEAD/eval/task2_api_RG.py) | 检索训练行含 `query, response, rejected_response`。Task 1 预测篇级参考集合；Task 2 用 `title, abstract, sections, reference_labels` 对齐文中引用位置。 | 可对照全局、局部推荐。有任务标签与施引文本，尚未核实逐篇时间及历史边上下文覆盖，作为两章主数据前需补核。 |
| **ILCiteR** [作者脚本与数据](https://github.com/sayarghoshroy/ILCiteR) | 从 S2ORC 构建分主题证据库，一条记录将短语或片段关联到被引论文并计支持次数。方法免训练，用独立论文中的论述检索证据。 | 可评测证据检索。聚合片段能否还原逐篇引文、施引方题摘和时间均未核实，建历史图需回连 S2ORC。 |
| **RMC-Net** [训练、评测与数据](https://github.com/ChainsawM/RMC) | CitationR 的 base、extended 版本含投稿题摘、已有参考文献和评审指出的漏引，按年份约 8∶1∶1 划分。 | 可作篇级漏引外测。漏引标签在原稿中没有施引句，已有参考的逐边语境和两端日期覆盖未核实。 |
| **LitFM** [作者分支](https://github.com/zjs123/LitFM/tree/models) · [软件归档](https://doi.org/10.5281/zenodo.15510767) | CS、Physics、Medicine 三个 GEXF 图描述了题摘、引文及施引文本。推荐指令从给定候选中选择，链接预测用论文对，检索器随机切边。 | 字段与两章接近，但三个完整实验图的下载及逐篇发表时间均未确认，尚不能列作可用数据。 |
| **CiteME** [代码](https://github.com/bethgelab/CiteME) · [数据](https://huggingface.co/datasets/bethgelab/CiteME) | 训练、测试行含 `excerpt`、两端论文标题与 URL、施引年份和划分。任务是从遮蔽摘录恢复出处。 | 可作位置级出处恢复外测。缺两端摘要、被引论文时间和完整参考列表。 |

### A.5 未确认原作者完整 Git 实现的工作

| 工作 | 可核实的数据或任务 | 可用性判断 |
| --- | --- | --- |
| [He 等，2010](../sources/content-based-rec/he-2010-contextaware.md)；[Huang 等，2015](../sources/content-based-rec/huang-2015-npm.md) | 前者按时间划分 CiteSeerX 历史论文和测试稿，后者从 CiteSeer 快照抽取上下文与被引论文配对。 | 可参考查询和评测设计。未确认作者实现及对应原始快照的下载，不能据此认定可恢复相同的时序图。 |
| **ClusCite** [PubMed 子集](https://github.com/shanzhenren2/PubMed_subset) · [论文](https://hanj.cs.illinois.edu/pdf/kdd14_xren.pdf) | 论文使用 DBLP、PubMed 做全局推荐，Git 指向数据子集。 | 有数据入口，尚未确认完整算法实现、两端元数据及施引句。Citeomatic 的同名子集须独立判断。 |
| [GAN-HBNR](../sources/network-based-rec/cai-2018-ganhbnr.md)；[SCR-NTR](../sources/network-based-rec/qiu-2021-scr-ntr.md) | 前者用 AAN、DBLP 的题摘及异构网络，后者用 AMiner 中的论文、作者和摘要预测链接。 | 可作篇级推荐或表示学习对照。未确认作者 Git 与对应处理后数据的下载，逐边施引句和逐篇年份覆盖待核。 |
| [hyperdoc2vec](../sources/network-based-rec/han-2018-hyperdoc2vec.md)；[Dual Attention](https://aclanthology.org/2020.coling-main.283/) | 前者对 NIPS、ACL、DBLP 全文中的有向引文和位置词建模。后者研究局部推荐，检索时须与其他作者的 DualLCR 区分。 | 可参考位置级目标设计。未确认相应作者仓库和可同时取得两端题摘、时间、语境的发布版。 |
| **TGN-TRec** [论文](https://arxiv.org/abs/2408.15371) | 从 Papers with Code 汇集论文，结合 Semantic Scholar 引文建时序图。 | 可参考研究点一的历史链接预测设置。未确认作者 Git 或完整图快照，亦未核实逐边施引句。 |
| [Tang & Zhang，2009](https://keg.cs.tsinghua.edu.cn/jietang/publications/PAKDD09-Tang-Zhang-citesug.pdf)；[Dai 等，2018](https://research.monash.edu/en/publications/explore-semantic-topics-and-author-communities-for-citation-recom/) | 开题引用的主题推荐和二部书目网络推荐工作。 | 按题名检索未确认作者 Git，尚无已核验的发布文件可判断两章字段覆盖。 |

## 附录 B　公开调研的其他数据源

| 数据源与获取入口 | 提供的数据 | 对两个研究点的适用性 |
| --- | --- | --- |
| **ogbn-arxiv** [官方图与标签](https://ogb.stanford.edu/docs/nodeprop/) · [原始文本](https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz) | 有向引文图、发表年、40 类标签和 128 维节点特征，另有按 MAG ID 连接的题摘。 | **研究点一可用**，按节点 ID 联表后做分类或年度链接预测。缺施引句。 |
| **unarXive 2024** [语料下载](https://doi.org/10.5281/zenodo.17431594) · [字段与样本][unar-sample] · [论文](https://aclanthology.org/2026.lrec-1.556/) | 有题摘、类别、版本时间、正文引用偏移及参考条目标识。 | **库内可对齐子集可做研究点一＋二**。截句和按 ID 建边即可。库外目标需另补元数据，单份全文无法确定每条引文最早出现在哪一版。 |
| **unarXive 2022** [完整语料](https://doi.org/10.5281/zenodo.7752754) · [格式](https://github.com/IllDepence/unarXive/blob/HEAD/doc/data_format.md) · [推荐切分](https://huggingface.co/datasets/saier/unarXive_citrec) · [版本日期表](https://zenodo.org/records/11184477) | 全文有题摘、arXiv ID、正文标记和书目。推荐切分给位置文本与目标。 | **需额外对齐后才能用于两章**。派生集单独使用缺两端题摘和时间，需回连全文、解析被引目标并连接版本日期。 |
| **S2ORC＋Semantic Scholar** [作者说明](https://github.com/allenai/s2orc) · [批量数据](https://api.semanticscholar.org/api-docs/datasets) · [论文](https://aclanthology.org/2020.acl-main.447/) | 可按同一批次的 CorpusId 连接 papers、abstracts、citations，取得题摘、年份和引文；部分记录有带标记的全文或引用上下文。 | **跨表整理后可构造两章子集**。需筛出两端元数据齐全的边，再为研究点二匹配上下文。 |
| **PMC Open Access Subset** [NLM 下载](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) · [JATS 标记](https://jats.nlm.nih.gov/publishing/tag-library/1.3/element/xref.html) | JATS XML 含标题、可得的摘要、出版日期；正文引用的 `rid` 关联文末书目。 | **解析及目标对齐后可用于两章的生物医学子集**。须统一日期口径、用 DOI/PMID 解析目标，并过滤缺摘要或日期的论文。 |
| **ACL OCL** [数据卡](https://huggingface.co/datasets/WINGNUS/ACL-OCL) · [论文](https://aclanthology.org/2023.emnlp-main.640/) | 有题摘、年份和 ACL ID，结构化 GROBID 正文可用于提取施引句和参考条目。 | **完成书目对齐后可构造两章的年度子集**。需从引用位置解析目标，域外目标可能缺题摘或年份。 |

[dblp]: https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/citeomatic-2018-02-12/comparison/dblp/corpus.json
[pubmed]: https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/citeomatic-2018-02-12/comparison/pubmed/corpus.json
[oc]: https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/citeomatic-2018-02-12/open_corpus/corpus.json
[peer]: https://drive.google.com/drive/folders/1Bhx5syXM9pY4JvnKo9fFv3moG5LDyucW
[acl]: https://drive.google.com/drive/folders/1LTqA1vt2tH1HhAwWp0w8DxK2IE_YeB2Z
[hat-arxiv]: https://drive.google.com/drive/folders/18uK2CbzaOWsfOu1YkROH-_5oZRs-rvAi
[refseer]: https://drive.google.com/drive/folders/1zbzA96DhMpzWCMOpLpuphM-Cybn67PQz
[hat-git]: https://github.com/nianlonggu/Local-Citation-Recommendation
[unar-sample]: https://github.com/faerber-lab/UnarXive-2024/blob/main/data/preview.jsonl
