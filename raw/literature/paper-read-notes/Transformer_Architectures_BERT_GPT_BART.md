# Transformer 三大主流架构深度辨析：Encoder（BERT）vs. Decoder（GPT）vs. Encoder-Decoder（BART）

> **文档说明**：本文档从**核心思想、处理流程（Mermaid 图）、逐步数学公式与张量维度（Shape）推导、掩码机制（Attention Mask）、预训练与推理差异**五个维度，系统辨析 Transformer 的三大经典架构，并结合 `CiteBART` 论文说明为什么引文生成任务选择 BART 而非纯 Encoder 或纯 Decoder 架构。

---

## 一、全局符号与张量维度约定

为避免不同文献符号混乱，全文统一采用**单样本视角**（若考虑批次大小 $B$，在所有张量最前面增加维度 $B$ 即可，如 $(L, d) \rightarrow (B, L, d)$）：

| 符号 | 含义 | Base 规模典型取值（参考） |
| :--- | :--- | :--- |
| $V$ | 词表大小（Vocabulary Size） | BERT-base: $30{,}522$；GPT-2: $50{,}257$；BART-base: $50{,}265$ |
| $L$ / $L_{\text{src}}$ | 输入序列（源序列）长度 | 通常 $\le 512$（BERT / BART）或 $\le 1024$（GPT-2） |
| $L_{\text{tgt}}$ | Decoder 目标序列长度 | 训练时等于目标长度 $T$；推理时逐步从 $1$ 增长 |
| $d$（即 $d_{\text{model}}$） | 模型隐藏层特征维度 | $768$（base 规模通用） |
| $H$ | 多头注意力的头数（Heads） | $12$ |
| $d_k, d_v$ | 每个注意力头的 Query/Key 与 Value 维度 | $d_k = d_v = d / H = 64$ |
| $d_{\text{ff}}$ | 前馈神经网络（FFN）中间层升维宽度 | $4d = 3072$ |
| $N$ / $N_E, N_D$ | Transformer 层数 | BERT-base: $12$；GPT-2 small: $12$；BART-base: $N_E=6, N_D=6$ |

---

## 二、三大架构宏观对比总览

| 对比维度 | Encoder-only（代表：**BERT**） | Decoder-only（代表：**GPT**） | Encoder-Decoder（代表：**BART**） |
| :--- | :--- | :--- | :--- |
| **信息流向与可见性** | **全双向（Bidirectional）**：每个位置都能看到左右两侧全部非 Padding Token | **单向因果（Unidirectional / Causal）**：位置 $t$ 只能看到 $\le t$ 的历史 Token | **源端双向 + 目标端因果 + 交叉全可见**：Encoder 双向读入源序列；Decoder 因果生成，同时通过 Cross-Attn 查看全部源端表示 |
| **注意力种类** | 仅 1 种：双向自注意力（Bidirectional Self-Attn） | 仅 1 种：因果掩码自注意力（Causal Self-Attn） | **3 种**：Encoder 双向自注意力 + Decoder 因果自注意力 + **Cross-Attention（交叉注意力）** |
| **归一化位置（主流）** | Post-LN（先残差相加，再 LayerNorm） | Pre-LN（GPT-2 起主流，先 LayerNorm 再进子层，更稳） | Post-LN（BART 原版沿用原始 Transformer Post-LN） |
| **预训练任务** | **MLM**（掩码语言模型，15% 随机 Mask 预测）+ NSP | **CLM**（因果语言模型，自回归预测下一个 Token） | **去噪自编码（DAE）**：多种加噪破坏（含 Span Text Infilling）$\rightarrow$ 自回归重建原文 |
| **`<mask>` 与目标长度映射** | 1 个 `[MASK]` 只能对应预测 **1 个** Token（条件独立假设） | 无 `[MASK]`，只能从前缀往后接续生成 | 1 个 `<mask>` 可掩盖任意 $k$ 个连续 Token，Decoder **自回归生成不定长序列** |
| **典型擅长任务** | 文本分类、命名实体识别、句子匹配、双塔检索（`SciBERT` / `SPECTER`） | 开放域文本生成、对话、代码补全、In-Context Learning（`GPT-4` / `Llama`） | 文本摘要、机器翻译、风格改写、带上下文的跨度填空生成（`CiteBART`） |

---

## 三、Encoder-only 架构详解（以 BERT 为例）

### 3.1 架构特点与适用直觉
Encoder-only 架构的核心使命是**深度语义理解与上下文表征（Representation）**。任意位置 $i$ 的表示都融合了来自左侧（$j < i$）和右侧（$j > i$）的完整上下文信息，因此在理解、抽取、判别和排序任务上极强；但它没有因果自回归解码机制，无法直接生成不定长新文本。

### 3.2 处理流程（Mermaid）

```mermaid
flowchart TB
    A["输入 Token IDs: x ∈ Z^L<br/>(部分位置被替换为 [MASK])"] --> B["嵌入相加: Token + Segment + Position<br/>H^(0) ∈ R^(L × d)"]
    B --> C["进入第 l 层 Encoder (l = 1 ... N)"]
    subgraph EncoderLayer ["Encoder Layer (重复 N 次, BERT-base N=12)"]
        direction TB
        C1["双向多头自注意力 (Bidirectional MHA)<br/>Q, K, V 均来自 H^(l-1) ∈ R^(L × d)<br/>Mask 仅屏蔽 [PAD], 允许任意两词双向交互"] --> C2["残差连接与层归一化 (Post-LN)<br/>H' = LayerNorm(H^(l-1) + MHA_out) ∈ R^(L × d)"]
        C2 --> C3["逐位置前馈网络 (FFN, GELU)<br/>d → 4d → d"]
        C3 --> C4["残差连接与层归一化 (Post-LN)<br/>H^(l) = LayerNorm(H' + FFN_out) ∈ R^(L × d)"]
    end
    C --> C1
    C4 --> D["最终隐状态 H^(N) ∈ R^(L × d)"]
    D --> E1["[CLS] 向量 h_0^(N) ∈ R^d<br/>→ 下游分类 / NSP 任务"]
    D --> E2["[MASK] 位置向量 h_i^(N) ∈ R^d<br/>→ MLM Head 投影至 R^V 预测被掩码词"]
```

### 3.3 逐步公式与张量维度（Shape）推导

#### 第 1 步：输入嵌入层（Input Embedding）
给定长度 $L$ 的离散输入序列 $x = (x_1, \dots, x_L)$，通过词嵌入表 $E_{\text{tok}} \in \mathbb{R}^{V \times d}$、句子分段嵌入 $E_{\text{seg}} \in \mathbb{R}^{2 \times d}$ 和可学习位置嵌入 $E_{\text{pos}} \in \mathbb{R}^{L_{\max} \times d}$ 查表相加：
$$H^{(0)} = \text{Dropout}\Big(\text{LayerNorm}\big(X_{\text{tok}} + X_{\text{seg}} + X_{\text{pos}}\big)\Big) \in \mathbb{R}^{L \times d}$$
- **张量 Shape**：$X_{\text{tok}}, X_{\text{seg}}, X_{\text{pos}}, H^{(0)}$ 均为 $(L, d)$。

#### 第 2 步：双向多头自注意力（Bidirectional Multi-Head Self-Attention）
对第 $l$ 层输入 $H^{(l-1)} \in \mathbb{R}^{L \times d}$，通过 $H$ 组线性投影矩阵 $W_Q^{(h)}, W_K^{(h)}, W_V^{(h)} \in \mathbb{R}^{d \times d_k}$ 生成第 $h$ 个头的 Query、Key、Value（无偏置简化书写，实际实现含偏置 $b_Q, b_K, b_V \in \mathbb{R}^{d_k}$）：
$$Q^{(h)} = H^{(l-1)} W_Q^{(h)} \in \mathbb{R}^{L \times d_k}, \quad K^{(h)} = H^{(l-1)} W_K^{(h)} \in \mathbb{R}^{L \times d_k}, \quad V^{(h)} = H^{(l-1)} W_V^{(h)} \in \mathbb{R}^{L \times d_v}$$

计算缩放点积注意力，并叠加**填充掩码（Padding Mask）** $M_{\text{pad}} \in \{0, -\infty\}^{L \times L}$：
$$(M_{\text{pad}})_{ij} = \begin{cases} 0, & \text{若 } x_j \neq \texttt{[PAD]} \\ -\infty, & \text{若 } x_j = \texttt{[PAD]} \end{cases}$$
$$A^{(h)} = \text{softmax}\!\left(\frac{Q^{(h)} (K^{(h)})^\top}{\sqrt{d_k}} + M_{\text{pad}}\right) \in \mathbb{R}^{L \times L}$$
$$Z^{(h)} = A^{(h)} V^{(h)} \in \mathbb{R}^{L \times d_v}$$
- **Shape 解析**：$(L, d_k) \times (d_k, L) \rightarrow (L, L)$（注意力权重矩阵，每行之和为 $1$），再乘 $(L, d_v) \rightarrow (L, d_v)$。
- **关键本质**：因为 $M_{\text{pad}}$ 对所有真实词都是 $0$，矩阵 $A^{(h)}$ 是**稠密全可见的**，位置 $i$ 同时聚合前后文信息。

拼接 $H$ 个头并通过输出投影矩阵 $W_O \in \mathbb{R}^{(H d_v) \times d}$（即 $\mathbb{R}^{d \times d}$）：
$$\text{MHA}(H^{(l-1)}) = \text{Concat}(Z^{(1)}, \dots, Z^{(H)}) W_O \in \mathbb{R}^{L \times d}$$

Post-LN 残差连接：
$$H' = \text{LayerNorm}\big(H^{(l-1)} + \text{MHA}(H^{(l-1)})\big) \in \mathbb{R}^{L \times d}$$

#### 第 3 步：逐位置前馈网络（Position-wise FFN）
对序列中每个位置独立执行“升维 $\rightarrow$ GELU 激活 $\rightarrow$ 降维”：
$$\text{FFN}(H') = \text{GELU}(H' W_1 + b_1) W_2 + b_2 \in \mathbb{R}^{L \times d}$$
- **参数 Shape**：$W_1 \in \mathbb{R}^{d \times d_{\text{ff}}}$（如 $768 \times 3072$），$b_1 \in \mathbb{R}^{d_{\text{ff}}}$，$W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$（如 $3072 \times 768$），$b_2 \in \mathbb{R}^{d}$。

$$H^{(l)} = \text{LayerNorm}\big(H' + \text{FFN}(H')\big) \in \mathbb{R}^{L \times d}$$

#### 第 4 步：MLM 预测头与训练损失
经过 $N$ 层后得到 $H^{(N)} \in \mathbb{R}^{L \times d}$。设被掩码位置索引集合为 $\mathcal{M} \subset \{1, \dots, L\}$，对每个 $i \in \mathcal{M}$ 取出隐向量 $h_i^{(N)} \in \mathbb{R}^{d}$，经变换与词表投影（通常与 $E_{\text{tok}}$ 权重共享）：
$$u_i = \text{LayerNorm}\big(\text{GELU}(h_i^{(N)} W_{\text{mlm}} + b_{\text{mlm}})\big) \in \mathbb{R}^{d}$$
$$p_i = \text{softmax}\big(u_i E_{\text{tok}}^\top + b_{\text{vocab}}\big) \in \mathbb{R}^{V}$$
$$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \log p_i(y_i)$$
- **为什么不能直接做 CiteBART 的任务？** 因为每个 `[MASK]` 独立预测 1 个词表索引（假设多个 `[MASK]` 之间条件独立），无法用一个 `[MASK]` 动态生成未知长度的 `"Yao and Zweig, 2015"`（需要 6 个以上词元）。

---

## 四、Decoder-only 架构详解（以 GPT 为例）

### 4.1 架构特点与适用直觉
Decoder-only 是现代大语言模型（GPT 系列、LLaMA、Qwen 等）的绝对主流架构。它**移除了 Encoder 和 Cross-Attention**，所有前缀（Prompt）和生成内容（Completion）都拼接在同一个序列中，通过**严格下三角因果掩码（Causal Mask）**保证位置 $t$ 绝不偷看未来信息（$>t$），从而在训练时可以一次并行计算整条序列所有位置的 Next-Token Loss，在推理时可以借助 **KV Cache** 逐词高效自回归生成。

### 4.2 处理流程（Mermaid）

```mermaid
flowchart TB
    A["输入序列 x = (x_1, ..., x_L) ∈ Z^L<br/>(前缀 Prompt 与目标在训练期拼接输入)"] --> B["词嵌入 + 位置嵌入<br/>H^(0) = X_tok + X_pos ∈ R^(L × d)"]
    B --> C["进入第 l 层 Decoder (l = 1 ... N)"]
    subgraph DecoderLayer ["Decoder-only Layer (Pre-LN, GPT-2 起主流)"]
        direction TB
        C1["LayerNorm(H^(l-1)) ∈ R^(L × d)"] --> C2["因果掩码多头自注意力 (Causal MHA)<br/>M_causal 为下三角 0 / 上三角 -∞<br/>位置 t 仅关注 1...t"]
        C2 --> C3["残差相加: H' = H^(l-1) + CausalMHA_out ∈ R^(L × d)"]
        C3 --> C4["LayerNorm(H') → FFN (GELU) → 残差相加<br/>H^(l) = H' + FFN(LN(H')) ∈ R^(L × d)"]
    end
    C --> C1
    C4 --> D["最终 LayerNorm: O_hid = LN(H^(N)) ∈ R^(L × d)"]
    D --> E["LM Head 词表投影 (权重共享 E_tok^T)<br/>Logits = O_hid E_tok^T ∈ R^(L × V)"]
    E --> F1["训练: 右移对齐预测 x_(t+1)<br/>全序列并行计算 CLM Cross-Entropy"]
    E --> F2["推理: 取最后位置 logits_t ∈ R^V 采样 x_(t+1)<br/>拼接至输入并复用 KV Cache 迭代"]
```

### 4.3 逐步公式与张量维度（Shape）推导

#### 第 1 步：输入嵌入（Input Embedding）
GPT 没有 Segment Embedding，仅将词嵌入与位置嵌入相加（现代模型如 LLaMA/Qwen 则在注意力内使用 RoPE 旋转位置编码替代绝对 $X_{\text{pos}}$）：
$$H^{(0)} = \text{Dropout}\big(X_{\text{tok}} + X_{\text{pos}}\big) \in \mathbb{R}^{L \times d}$$

#### 第 2 步：因果掩码自注意力（Causal Masked Self-Attention，以 Pre-LN 为例）
先做层归一化：
$$\tilde{H} = \text{LayerNorm}(H^{(l-1)}) \in \mathbb{R}^{L \times d}$$
投影生成多头 Query、Key、Value：
$$Q^{(h)} = \tilde{H} W_Q^{(h)} \in \mathbb{R}^{L \times d_k}, \quad K^{(h)} = \tilde{H} W_K^{(h)} \in \mathbb{R}^{L \times d_k}, \quad V^{(h)} = \tilde{H} W_V^{(h)} \in \mathbb{R}^{L \times d_v}$$

构造**因果掩码矩阵（Causal Mask）** $M_{\text{causal}} \in \{0, -\infty\}^{L \times L}$：
$$(M_{\text{causal}})_{ij} = \begin{cases} 0, & \text{若 } j \le i \quad (\text{当前及历史位置可见}) \\ -\infty, & \text{若 } j > i \quad (\text{未来位置彻底屏蔽}) \end{cases}$$
$$A^{(h)} = \text{softmax}\!\left(\frac{Q^{(h)} (K^{(h)})^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) \in \mathbb{R}^{L \times L}$$
- **Shape 与数值形态**：$A^{(h)}$ 是一个**严格下三角矩阵**（右上三角元素经过 $\exp(-\infty)=0$ 全部变为 $0$）。
$$Z^{(h)} = A^{(h)} V^{(h)} \in \mathbb{R}^{L \times d_v}$$
$$H' = H^{(l-1)} + \text{Concat}(Z^{(1)}, \dots, Z^{(H)}) W_O \in \mathbb{R}^{L \times d}$$

#### 第 3 步：Pre-LN 前馈网络
$$H^{(l)} = H' + \text{FFN}\big(\text{LayerNorm}(H')\big) \in \mathbb{R}^{L \times d}$$
其中 $\text{FFN}$ 内部投影形状与 BERT 相同（$d \rightarrow d_{\text{ff}} \rightarrow d$）。

#### 第 4 步：自回归预测目标与训练损失（CLM）
最终输出经过层归一化后映射回词表空间：
$$\text{Logits} = \text{LayerNorm}(H^{(N)}) E_{\text{tok}}^\top \in \mathbb{R}^{L \times V}$$
取第 $t$ 行的 logits 向量 $o_t \in \mathbb{R}^{V}$ 预测第 $t+1$ 个真实词元 $x_{t+1}$（自回归链式法则分解联合概率）：
$$P(x_1, \dots, x_L) = \prod_{t=1}^{L} P(x_t \mid x_{<t}), \quad \mathcal{L}_{\text{CLM}} = -\sum_{t=1}^{L-1} \log \text{softmax}(o_t)_{x_{t+1}}$$

#### 第 5 步：推理阶段的 KV Cache 机制（维度变化）
训练时序列长度 $L$ 一次输入算完；推理生成第 $t$ 个新 Token 时，只需输入**最新生成的 1 个 Token** $x_t$：
- 新 Query 形状：$q_t^{(h)} \in \mathbb{R}^{1 \times d_k}$；
- 将新算出的 $k_t^{(h)}, v_t^{(h)} \in \mathbb{R}^{1 \times d_k}$ 追加到缓存：
  $$K_{\text{cache}}^{(h)} = [K_{\le t-1}^{(h)}; \, k_t^{(h)}] \in \mathbb{R}^{t \times d_k}, \quad V_{\text{cache}}^{(h)} = [V_{\le t-1}^{(h)}; \, v_t^{(h)}] \in \mathbb{R}^{t \times d_v}$$
- 本步注意力计算简化为：$a_t^{(h)} = \text{softmax}\!\left(\frac{q_t^{(h)} (K_{\text{cache}}^{(h)})^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{1 \times t}$，无需重复计算前 $t-1$ 步的 Key 和 Value，单步计算量由 $O(t^2)$ 降至 $O(t)$。

---

## 五、Encoder-Decoder 架构详解（以 BART 为例）

### 5.1 架构特点与 BART 的核心设计
**BART（Bidirectional and Auto-Regressive Transformers）** 完美结合了 **BERT 的双向编码器** 与 **GPT 的自回归解码器**（BART-base 采用 6 层 Encoder + 6 层 Decoder，总层数 12 层，参数约 139M~140M，与 BERT-base 的 12 层相当）：
1. **输入端（Encoder）**：接收**被加噪破坏的文档 $X = g(Y)$**，利用双向自注意力充分理解上下文（比如 `<mask>` 前后的全文语义）。
2. **输出端（Decoder）**：以自回归方式从左到右逐词生成**未加噪的完整原文档 $Y$**（或下游任务的目标序列，如摘要、引文）。
3. **连接桥梁（Cross-Attention）**：Decoder 每一层在做好自身因果自注意力后，以 Decoder 当前隐状态作为 **Query**，去查询 Encoder 输出的全序列隐状态 $H_{\text{enc}}$（作为 **Key 和 Value**），从而在生成每一个词时动态对齐源端任意位置的语义。

> **为什么 CiteBART 选择 BART 而不是 BERT 或 GPT？**
> - 在局部引文推荐中，占位符 `<mask>` 位于句子中间，**右侧上下文同样关键**（如 `... reported results <mask> . Unlike prior work ...`），纯 Decoder 无法同时以双向视野读入 `<mask>` 左右文，而 BART 的 Encoder 可以；
> - 目标输出 `"Yao and Zweig, 2015"` 是**不定长多词元序列**，BERT 的 `[MASK]` 只能一对一填 1 个词，而 BART 利用 **Text Infilling**（单个 `<mask>` 掩盖连续 $k$ 个词）训练出来的 Decoder 可以自然地从一个 `<mask>` 自回归吐出整串作者与年份！

### 5.2 处理流程（Mermaid）

```mermaid
flowchart TB
    subgraph Noise ["0. 预训练加噪阶段 (5种文档破坏策略)"]
        Y0["原始完整文档 Y = (y_1, ..., y_T)"] -->|"Text Infilling (λ=3) / Mask / Deletion /<br/>Sentence Perm. / Doc Rotation"| X0["受损输入序列 X = (x_1, ..., x_L_src)<br/>(含 &lt;mask&gt; 占位符)"]
    end

    X0 --> E0["Encoder 嵌入层: X_tok + X_pos<br/>H_enc^(0) ∈ R^(L_src × d)"]

    subgraph Encoder ["1. Bidirectional Encoder (重复 N_E 次, base=6)"]
        direction TB
        E0 --> E1["双向多头自注意力 (仅 Mask Padding)<br/>+ Post-LN 残差"]
        E1 --> E2["FFN (GELU) + Post-LN 残差"]
    end

    E2 --> Henc["Encoder 最终记忆表征<br/>H_enc ∈ R^(L_src × d)<br/>(整个生成过程仅计算 1 次!)"]

    Yshift["Decoder 输入 (右移): &lt;s&gt;, y_1, ..., y_(L_tgt-1)<br/>D^(0) ∈ R^(L_tgt × d)"] --> D1

    subgraph Decoder ["2. Auto-Regressive Decoder (重复 N_D 次, base=6)"]
        direction TB
        D1["子层1: 因果掩码自注意力 (Causal Self-Attn)<br/>Q,K,V 来自 D^(l-1), 下三角 Mask<br/>→ D_1 ∈ R^(L_tgt × d)"]
        D1 --> D2["子层2: 交叉注意力 (Cross-Attention)<br/>Q 来自 D_1 ∈ R^(L_tgt × d)<br/>K, V 来自 H_enc ∈ R^(L_src × d)<br/>Attn ∈ R^(L_tgt × L_src) → D_2 ∈ R^(L_tgt × d)"]
        Henc -.->|"提供 K 和 V"| D2
        D2 --> D3["子层3: FFN (GELU) + Post-LN<br/>→ D^(l) ∈ R^(L_tgt × d)"]
    end

    D3 --> Out["LM Head: D^(N_D) E_tok^T ∈ R^(L_tgt × V)"]
    Out --> Loss["计算重建损失 (与原始文档 Y 对齐)<br/>或推理期 Grouped Beam Search 生成目标序列"]
```

### 5.3 逐步公式与张量维度（Shape）推导

#### 第 0 步：BART 的五种文档去噪破坏函数 $X = g(Y)$
在预训练时，BART 对原始文档 $Y$ 施加以下任意组合破坏得到源序列 $X \in \mathbb{Z}^{L_{\text{src}}}$：
1. **Token Masking**：同 BERT 随机将单个词替换为 `<mask>`；
2. **Token Deletion**：随机删除词元，要求模型不仅猜出缺失词，还要判断**缺失发生在哪个位置**；
3. **Text Infilling（CiteBART 的核心灵感）**：按泊松分布 $\text{Poisson}(\lambda=3)$ 采样跨度长度 $k$，将连续 $k$ 个词元整体替换为**单个** `<mask>`（若 $k=0$ 则插入一个 `<mask>`），迫使模型学会预测一个 `<mask>` 背后到底藏了几个词以及具体内容；
4. **Sentence Permutation**：打乱文档内句子顺序；
5. **Document Rotation**：随机选一个词元作为开头旋转整篇文档，训练模型识别文档真实起点。

#### 第 1 步：Encoder 双向编码（输入长 $L_{\text{src}}$）
$$H_{\text{enc}}^{(0)} = \text{LayerNorm}\big(X_{\text{tok}}^{\text{src}} + X_{\text{pos}}^{\text{enc}}\big) \in \mathbb{R}^{L_{\text{src}} \times d}$$
每层 Encoder（共 $N_E$ 层）执行与 BERT 完全一致的双向自注意力与 FFN（注意仅屏蔽源序列中的 Padding）：
$$A_{\text{enc}}^{(h)} = \text{softmax}\!\left(\frac{Q_{\text{enc}}^{(h)} (K_{\text{enc}}^{(h)})^\top}{\sqrt{d_k}} + M_{\text{pad}}^{\text{src}}\right) \in \mathbb{R}^{L_{\text{src}} \times L_{\text{src}}}$$
$$H_{\text{enc}}' = \text{LayerNorm}\big(H_{\text{enc}}^{(l-1)} + \text{MHA}_{\text{enc}}(H_{\text{enc}}^{(l-1)})\big) \in \mathbb{R}^{L_{\text{src}} \times d}$$
$$H_{\text{enc}}^{(l)} = \text{LayerNorm}\big(H_{\text{enc}}' + \text{FFN}(H_{\text{enc}}')\big) \in \mathbb{R}^{L_{\text{src}} \times d}$$
最终输出上下文记忆矩阵：
$$H_{\text{enc}} \triangleq H_{\text{enc}}^{(N_E)} \in \mathbb{R}^{L_{\text{src}} \times d}$$

#### 第 2 步：Decoder 自回归解码与交叉注意力（输入长 $L_{\text{tgt}}$）
训练时（Teacher Forcing），Decoder 接收向右偏移一位的目标序列 $Y_{<} = (\texttt{<s>}, y_1, \dots, y_{L_{\text{tgt}}-1})$：
$$D^{(0)} = \text{LayerNorm}\big(Y_{\text{tok}}^{\text{tgt}} + Y_{\text{pos}}^{\text{dec}}\big) \in \mathbb{R}^{L_{\text{tgt}} \times d}$$

在第 $l$ 层 Decoder（共 $N_D$ 层）中依次经过**三个子层**：

1. **子层一：因果掩码自注意力（Causal Self-Attention）**  
   $Q, K, V$ **全部来自 Decoder 上一层输出 $D^{(l-1)} \in \mathbb{R}^{L_{\text{tgt}} \times d}$**，并使用下三角因果掩码 $M_{\text{causal}} \in \{0, -\infty\}^{L_{\text{tgt}} \times L_{\text{tgt}}}$：
   $$Q_{\text{self}}^{(h)}, K_{\text{self}}^{(h)}, V_{\text{self}}^{(h)} \in \mathbb{R}^{L_{\text{tgt}} \times d_k}$$
   $$A_{\text{self}}^{(h)} = \text{softmax}\!\left(\frac{Q_{\text{self}}^{(h)} (K_{\text{self}}^{(h)})^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) \in \mathbb{R}^{L_{\text{tgt}} \times L_{\text{tgt}}}$$
   $$D_1 = \text{LayerNorm}\Big(D^{(l-1)} + \text{Concat}\big(A_{\text{self}}^{(1)} V_{\text{self}}^{(1)}, \dots, A_{\text{self}}^{(H)} V_{\text{self}}^{(H)}\big) W_{O,\text{self}}\Big) \in \mathbb{R}^{L_{\text{tgt}} \times d}$$

2. **子层二：交叉注意力（Cross-Attention —— Encoder-Decoder 核心桥梁）**  
   **Query 来自 Decoder 自身**（$D_1 \in \mathbb{R}^{L_{\text{tgt}} \times d}$），**Key 和 Value 来自 Encoder 最终输出**（$H_{\text{enc}} \in \mathbb{R}^{L_{\text{src}} \times d}$）：
   $$Q_{\text{cross}}^{(h)} = D_1 W_{Q,\text{cross}}^{(h)} \in \mathbb{R}^{L_{\text{tgt}} \times d_k}$$
   $$K_{\text{cross}}^{(h)} = H_{\text{enc}} W_{K,\text{cross}}^{(h)} \in \mathbb{R}^{L_{\text{src}} \times d_k}, \quad V_{\text{cross}}^{(h)} = H_{\text{enc}} W_{V,\text{cross}}^{(h)} \in \mathbb{R}^{L_{\text{src}} \times d_v}$$
   计算交叉注意力矩阵（注意：**这里是一个非方阵 $L_{\text{tgt}} \times L_{\text{src}}$**，且只使用源端 Padding Mask $M_{\text{pad}}^{\text{src,cross}} \in \{0, -\infty\}^{L_{\text{tgt}} \times L_{\text{src}}}$，**不使用因果掩码**，因为源序列在生成之前已全部可见）：
   $$A_{\text{cross}}^{(h)} = \text{softmax}\!\left(\frac{Q_{\text{cross}}^{(h)} (K_{\text{cross}}^{(h)})^\top}{\sqrt{d_k}} + M_{\text{pad}}^{\text{src,cross}}\right) \in \mathbb{R}^{L_{\text{tgt}} \times L_{\text{src}}}$$
   $$Z_{\text{cross}}^{(h)} = A_{\text{cross}}^{(h)} V_{\text{cross}}^{(h)} \in \mathbb{R}^{L_{\text{tgt}} \times d_v}$$
   - **Shape 验证**：$(L_{\text{tgt}}, d_k) \times (d_k, L_{\text{src}}) \rightarrow (L_{\text{tgt}}, L_{\text{src}})$，再乘 $(L_{\text{src}}, d_v) \rightarrow (L_{\text{tgt}}, d_v)$，完美对齐回目标序列长度 $L_{\text{tgt}}$！
   $$D_2 = \text{LayerNorm}\Big(D_1 + \text{Concat}\big(Z_{\text{cross}}^{(1)}, \dots, Z_{\text{cross}}^{(H)}\big) W_{O,\text{cross}}\Big) \in \mathbb{R}^{L_{\text{tgt}} \times d}$$

3. **子层三：逐位置前馈网络（FFN）**  
   $$D^{(l)} = \text{LayerNorm}\big(D_2 + \text{FFN}(D_2)\big) \in \mathbb{R}^{L_{\text{tgt}} \times d}$$

#### 第 3 步：输出投影与重建损失（Reconstruction Loss）
Decoder 最后一层输出 $D^{(N_D)} \in \mathbb{R}^{L_{\text{tgt}} \times d}$ 通过共享词表嵌入 $E_{\text{tok}} \in \mathbb{R}^{V \times d}$ 映射回词表空间：
$$\text{Logits} = D^{(N_D)} E_{\text{tok}}^\top \in \mathbb{R}^{L_{\text{tgt}} \times V}$$
对每个目标时间步 $t \in \{1, \dots, L_{\text{tgt}}\}$ 计算真实目标序列 $Y = (y_1, \dots, y_{L_{\text{tgt}}})$ 的交叉熵损失：
$$\mathcal{L}_{\text{BART}} = -\sum_{t=1}^{L_{\text{tgt}}} \log P(y_t \mid y_{<t}, X) = -\sum_{t=1}^{L_{\text{tgt}}} \log \text{softmax}(o_t)_{y_t}$$

#### 第 4 步：推理阶段工作方式（及与 CiteBART 的对应）
1. **Encoder 只运行 1 次**：将含 `<mask>` 的局部上下文（以及 `CiteBART-Global` 中的 `</s> Title </s> Abstract`）送入 Encoder，一次性算完 $H_{\text{enc}} \in \mathbb{R}^{L_{\text{src}} \times d}$，并一次性预计算各 Decoder 层的 $K_{\text{cross}}^{(h)}, V_{\text{cross}}^{(h)} \in \mathbb{R}^{L_{\text{src}} \times d_k}$ 缓存起来；
2. **Decoder 自回归解码**：以起始符 `<s>` 作为第 1 步输入，每一步仅计算新生成 Token 的 Query $q_t$，在 Causal Self-Attn 中复用历史 Decoder KV Cache，在 Cross-Attn 中查询缓存好的 Encoder $K_{\text{cross}}, V_{\text{cross}}$，再结合 Grouped Beam Search（在 `CiteBART` 中为 `beams=20, diversity_penalty=1.5, max_tokens=25`）直接解码出 Top-10 候选“作者-年份”引文序列。

---

## 六、三种架构在关键算子上的维度与机制对比总结

| 核心算子 / 张量 | BERT (Encoder-only) | GPT (Decoder-only) | BART (Encoder-Decoder) |
| :--- | :--- | :--- | :--- |
| **输入嵌入张量** | $H^{(0)} \in \mathbb{R}^{L \times d}$ | $H^{(0)} \in \mathbb{R}^{L \times d}$ | 源端 $H_{\text{enc}}^{(0)} \in \mathbb{R}^{L_{\text{src}} \times d}$<br/>目标端 $D^{(0)} \in \mathbb{R}^{L_{\text{tgt}} \times d}$ |
| **Self-Attention 矩阵** | $A \in \mathbb{R}^{L \times L}$（全矩阵可见） | $A \in \mathbb{R}^{L \times L}$（下三角矩阵） | Encoder: $A_{\text{enc}} \in \mathbb{R}^{L_{\text{src}} \times L_{\text{src}}}$（全可见）<br/>Decoder: $A_{\text{self}} \in \mathbb{R}^{L_{\text{tgt}} \times L_{\text{tgt}}}$（下三角） |
| **Cross-Attention 矩阵** | 无 | 无 | $A_{\text{cross}} \in \mathbb{R}^{L_{\text{tgt}} \times L_{\text{src}}}$（矩形交叉全可见） |
| **Cross-Attn $Q, K, V$ 来源** | — | — | $Q$ 来自 Decoder ($D_1$)<br/>$K, V$ 来自 Encoder ($H_{\text{enc}}$) |
| **训练期输出 Logits** | 仅 `[MASK]` 位置：$|\mathcal{M}| \times V$ | 全序列：$L \times V$ | 全目标序列：$L_{\text{tgt}} \times V$ |
| **推理计算瓶颈与缓存** | 单次前向传播即可，无自回归缓存 | 需维护 1 套 Self-Attn KV Cache（长度随步数 $t$ 增长） | 需维护 **2 套**缓存：Encoder 静态 $K_{\text{cross}}, V_{\text{cross}}$（固定长 $L_{\text{src}}$）+ Decoder 动态 Self-Attn KV Cache |
| **架构退化关系** | — | 若从 BART 去掉 Encoder 与 Cross-Attn 即退化为 GPT | **统合了 BERT 的双向编码器与 GPT 的因果解码器** |
