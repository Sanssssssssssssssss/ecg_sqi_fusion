# ECG SQI Fusion：Conformer 算法与框架设计

本文依据当前项目源码、发布模型及冻结实验报告，解释 Conformer 如何完成 ECG 信号质量评估。重点是输入表示、网络结构、信息流、训练目标与证据范围。

项目采用的核心设计是：**波形多视图输入 → 双分辨率卷积编码 → Query 与上下文联合 Conformer 编码 → 高分辨率交叉注意力 → 质量分类，并通过机制相关辅助任务约束表示。**

项目包含两个相关但不同的实现：BUT 单导联 E31，以及 Set-A 的 LeadWiseSharedConformer。下文先完整解释单导联，再说明多导联扩展。

文中区分三类信息：**代码事实**指实际执行路径；**设计解释**指根据结构分析的作用；**实验结论**仅指已有对照支持的结果。读取日期：2026-09-19。

## 1. 任务定义与设计动机

### 1.1 模型预测什么

输入是一段 ECG 波形，输出是该时间窗口的信号质量：

| 数据集与模型 | 输入 | 输出 |
|---|---|---|
| BUT E31 | 单导联、10 秒、125 Hz | Good / Medium / Bad |
| Set-A LeadWiseSharedConformer | 12 导联、10 秒、125 Hz | Acceptable / Unacceptable |

质量类别来自相应实验协议。网络输出描述信号质量，不直接诊断心脏疾病。

### 1.2 为什么需要时间信息

传统 SQI 将整段波形压缩为有限个指标，例如基线功率、峰度、QRS 检测一致性。它们能够描述总体特征，但压缩后可能丢失：

- 异常出现的具体时间；
- 异常持续时间与连续性；
- 异常是否覆盖关键波形；
- 一段信号中清晰部分与受污染部分的排列关系。

例如，两段记录可以具有相近的整体噪声强度，但一段噪声均匀分布，另一段噪声集中覆盖少数心搏。全局指标接近，不代表局部可解释性相同。

本框架保留连续时间表示，让网络利用局部形态与整段上下文。同时加入机制相关监督，鼓励表示保留可检查的质量证据。

### 1.3 四个主要设计选择

| 设计 | 试图解决的问题 |
|---|---|
| 多视图波形 | 同时暴露幅度、形态、趋势和快速变化 |
| 双分辨率编码 | 在计算成本与局部细节之间取得平衡 |
| Query 与高分辨率交叉注意力 | 从较细的时间尺度提取与判别相关的证据 |
| 机制辅助监督 | 让共享表示保留质量机制信息，减少仅依赖类别标签的自由度 |

这些是结构的设计目的；每一项是否独立提高泛化，需要相应对照实验。

## 2. 单导联 E31 的整体架构

令 B 为批量大小，T=1250 为采样点数，D=96 为隐藏维度，J=8 为 Query 数量。

~~~mermaid
flowchart TD
    A["原始单导联 ECG<br/>B × 1250"] --> X["8 个波形视图<br/>B × 8 × 1250"]
    X --> H["卷积前端：高分辨率特征 H<br/>B × 625 × 96"]
    H --> C["上下文下采样<br/>B × 157 × 96"]
    Q["8 个可学习 Query<br/>8 × 96"] --> S["拼接 + 正弦位置编码<br/>B × 165 × 96"]
    C --> S
    S --> E["3 个 Conformer Block<br/>4 个注意力头"]
    E --> QC["取前 8 个输出 token<br/>B × 8 × 96"]
    QC --> F["Query 读取 H<br/>交叉注意力 + 残差"]
    H -->|"Key / Value"| F
    F --> M["Query 均值<br/>B × 96"]
    M --> Y["分类 MLP + Softmax<br/>B × 3"]
    H -.-> L["7 张局部质量图<br/>训练监督"]
    F -.-> P["机制指标、伪影与子类型预测<br/>训练监督"]
~~~

图中虚线表示辅助监督的主要连接，具体损失还包括对主分类输出的约束，不能将所有辅助损失都理解为独立支路。

主干采用 **96 维、3 层、4 头**，每个注意力头的维度为 24。发布权重的实际前向形状已核对，见第 13 节。

## 3. 输入表示：同一波形的八个视图

### 3.1 两种归一化尺度

令原始波形为 x，训练集全局均值和标准差为 μ、σ。第一种表示为：

\[
p=\operatorname{clip}\left(\frac{x-\mu}{\max(\sigma,10^{-5})},-8,8\right).
\]

同一组训练统计用于后续样本，使不同窗口的相对幅度和偏移仍然可比较。

第二种表示在每个窗口内部计算：

\[
z=\frac{x-\operatorname{median}(x)}{s},\qquad
s=\frac{\operatorname{IQR}(x)}{1.349}.
\]

IQR 太小时，代码回退到窗口标准差；仍过小时使用 1。该表示减少窗口幅度尺度对形态比较的影响。

**两种表示互补：只做窗口归一化，可能弱化幅度异常；只保留统一尺度，又可能让幅度差异主导形态学习。**

### 3.2 八通道公式

令 Mₖ 表示长度为 k 的滑动均值，h=z−M₂₅₁(z)：

| 通道 | 公式 | 设计上提供的信息 |
|---|---|---|
| physical | p | 保留统一尺度的幅度和偏移 |
| robust waveform | z | 窗口内标准化的形态 |
| difference | Δz | 快速变化、陡峭边缘 |
| baseline | M₂₅₁(z) | 约 2 秒尺度的慢趋势 |
| highpass | h | 去慢趋势后的波形 |
| fast envelope | M₃₁(\|h\|) | 约 0.248 秒的细节强度 |
| slow envelope | M₁₂₅(\|h\|) | 约 1 秒的细节强度 |
| physical trend | M₂₅₁(p) | 保留统一幅度尺度的慢趋势 |

实现使用等权滑动平均和 same 零填充，因此窗口边缘具有相应的边界效应。这里的 highpass 是减去滑动趋势后的残差，不应描述成另外配置的标准数字高通滤波器。

这些通道来自同一导联。它们既不是八个导联，也不是八个 SQI 标量。每个通道仍保留 1,250 个时间点。

来源：[make_dualview_channels](../../src/transformer_pipeline/data_v1_gapfill/support/run_clean_but_dualview_hier_transformer.py)。

## 4. 双分辨率卷积编码

### 4.1 高分辨率前端

输入形状为 B×8×1250：

~~~text
Conv1d(8 → 96, kernel=11, stride=2, padding=5)
→ GroupNorm → GELU
→ Conv1d(96 → 96, kernel=7, stride=1, padding=3)
→ GroupNorm → GELU
~~~

输出为 B×96×625，转置后得到：

\[
H\in\mathbb{R}^{B\times625\times96}.
\]

它提供较细的时间特征，用于后续交叉注意力和局部图预测。“高分辨率”是相对于上下文分支而言，已经比原始输入缩短了一半。

### 4.2 上下文分支

在同一个高分辨率特征上进一步执行：

~~~text
Conv1d(96 → 96, kernel=9, stride=4, padding=4)
→ GroupNorm → GELU
~~~

得到：

\[
C\in\mathbb{R}^{B\times157\times96}.
\]

长度为 157 是卷积步长与填充的结果。上下文特征适合承担整段关系建模。

### 4.3 为什么保留两种分辨率

自注意力的序列长度会显著影响计算量。在 157 个上下文位置上做全局编码，比直接对 1,250 个位置做全局编码更轻。

进一步下采样也可能弱化短暂异常的细节，所以模型保留 H，再让少量 Query 读取它。高分辨率回读使用 8 个 Query 对 625 个位置计算注意力，单层注意力分数规模随 J×625 增长。

这说明的是计算结构和设计动机，不是已经测得的整网加速比例；卷积、投影与其他运算仍有成本。

来源：[卷积前端与上下文分支](../../src/transformer_pipeline/data_v1_gapfill/support/run_event_factorized_sqi_conformer.py)。

## 5. 本项目的 Conformer Block

### 5.1 实际运算顺序

每个块接收 token 序列 X，依次执行：

\[
\begin{aligned}
U &= X+\tfrac12\operatorname{FFN}_1(X),\\
V &= U+\operatorname{MHSA}(\operatorname{LN}(U)),\\
W &= V+\operatorname{Conv}(\operatorname{LN}(V)),\\
Y &= W+\tfrac12\operatorname{FFN}_2(W).
\end{aligned}
\]

FFN 自身包含 LayerNorm；注意力与卷积分支也在分支入口归一化。公式对应当前代码，末尾没有额外补画一个未实现的 LayerNorm。

### 5.2 前馈模块

~~~text
LayerNorm
→ Linear(D, 4D) → GELU → Dropout
→ Linear(4D, D) → Dropout
~~~

它在每个 token 内做非线性通道变换。两侧 FFN 的残差贡献各乘 0.5。

### 5.3 多头自注意力

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
\]

在自注意力中，Q、K、V 来自同一条归一化后的序列，经过各自线性投影。不同头学习不同的关系投影。

这里没有因果掩码：模型可以利用完整 10 秒窗口中的前后信息。当前实现对应整窗质量判断，不能直接当成逐采样点的因果流式模型。

### 5.4 卷积分支

~~~text
LayerNorm → 转为 channels-first
→ Depthwise Conv1d(kernel=17, padding=8)
→ GELU
→ Pointwise Conv1d(kernel=1)
→ Dropout → 转回 token-first
~~~

深度卷积在每个隐藏通道内处理邻近 token，逐点卷积混合通道。这个分支为局部邻域结构提供建模偏置，自注意力则允许远距离信息交换。

卷积作用于编码后的 token，而非原始采样点。尤其需要注意：前置 Query 也位于该序列中，卷积同样处理 Query 位置及其与上下文相邻的边界。因此整个块不能被简化成“只在真实时间轴上卷积”。

来源：[ConformerBlock](../../src/transformer_pipeline/data_v1_gapfill/support/run_event_factorized_sqi_conformer.py)。

## 6. Query：可学习的信息汇聚位置

### 6.1 如何进入网络

模型定义：

\[
Q_0\in\mathbb{R}^{8\times96}.
\]

这是八个随机初始化、由梯度训练的向量。对每个 batch 扩展后，放在上下文 token 前面：

\[
S_0=\operatorname{PE}([Q_0;C])
\in\mathbb{R}^{B\times165\times96}.
\]

位置编码为正弦/余弦编码，添加到拼接后的整个序列。经过三个 Conformer 块：

\[
S_3=\operatorname{Conformer}^{(3)}(S_0),
\qquad Q_c=S_3[:,0:8,:].
\]

因此，Query 从开始就参与联合编码。它们能够读取上下文，上下文也能够在自注意力中读取 Query。

### 6.2 名称与训练连接

| Query | 命名意图 | 实际约束 |
|---|---|---|
| QRS | 心搏事件相关信息 | 属于前六个机制 Query |
| RR_TEMPLATE | 节律与模板相关信息 | 属于前六个机制 Query |
| BASELINE | 基线相关信息 | 属于前六个机制 Query |
| CONTACT_RESET | 接触与跳变相关信息 | 属于前六个机制 Query |
| DETAIL_NOISE | 局部细节与噪声相关信息 | 属于前六个机制 Query |
| GLOBAL_MORPH | 整体形态相关信息 | 属于前六个机制 Query |
| GM_BOUNDARY | Good/Medium 边界 | 连接子类型与边界任务 |
| BAD_STRESS | 严重污染相关信息 | 连接伪影存在与严重度任务 |

前六个 Query 是拼接起来共同预测机制指标，而非每个 Query 独立回归一个对应指标。全部八个 Query 都参与主分类。

### 6.3 名称不等于已证明的语义

代码没有为每个 Query 设置独立波段输入，也没有限制其只能访问某些时间点。所有 Query 共享完整上下文与高分辨率特征。

因此可以说：**通过 Query 分组和辅助头，网络获得了机制相关的软监督偏置。**

不能直接说：每个 Query 已严格解耦、只表示一个生理因素，或者其注意力区域就是该因素的真实位置。这样的结论需要独立的干预、定位及跨样本验证。

## 7. 高分辨率交叉注意力

Conformer 输出的 Query 再读取卷积前端的高分辨率特征：

\[
\Delta Q=\operatorname{MHA}(Q_c,H,H),
\qquad Q_e=Q_c+\Delta Q.
\]

| 项目 | 张量 |
|---|---|
| Query | B×8×96 |
| Key | B×625×96 |
| Value | B×625×96 |
| 输出 | B×8×96 |

设计解释是：Q_c 已结合整段上下文，交叉注意力可以依据当前表示，从更细的时间特征中汇聚补充证据。

这条路径仍是加权汇聚，不会自动输出经过校准的异常起止位置。不能把注意力权重直接等同于医学机制解释。

基类还提供额外的 physiology/artifact 上层块选项，但本次核对的发布模型中 branch_upper_block 为 False，不属于该实例的实际执行路径。

来源：[forward_tokens](../../src/transformer_pipeline/data_v1_gapfill/support/run_event_factorized_sqi_conformer.py)。

## 8. E31 的主分类路径

### 8.1 Query 均值与直接三分类

\[
\bar q=\frac18\sum_{j=1}^{8}Q_{e,j},
\qquad a=f_{\mathrm{cls}}(\bar q),
\qquad p=\operatorname{softmax}(a).
\]

分类头为：

~~~text
LayerNorm(96)
→ Linear(96, 96) → GELU → Dropout
→ Linear(96, 3)
~~~

输出顺序为 Good、Medium、Bad。代码保存 log_softmax 结果供 NLL 使用，同时返回概率。

### 8.2 历史分支与当前路径

GMMechanismConformer 保留了层级分类、factor 融合、专家分支等历史实验代码。

当前 E31 配置中：

- gm_mode 为 direct；
- decision_query_fusion 为 mean_direct3；
- subtype_class_fusion_alpha 为 0；
- pairrank、hard-GM、medium-bad guard 等损失权重为 0。

mean_direct3 分支直接通过 Query 均值计算三分类结果。虽然 forward 中仍计算部分其他分支，它们的存在不能证明当前分类采用了这些分支。

### 8.3 SQI 在什么位置起作用

模型输入是波形视图。预先计算的 SQI/factor 数值作为训练目标，预测出来的 factor/local 数值也没有回灌到当前 E31 分类头。

辅助任务仍会通过共享特征影响最终预测。准确说法是：**利用机制相关目标训练波形表示，再由波形表示完成分类。**

来源：[GMMechanismConformer](../../src/transformer_pipeline/data_v1_gapfill/support/run_gm_mechanism_repair_suite.py)。

## 9. 训练目标与梯度关系

### 9.1 总损失

E31 的这一组配置为：

\[
L=L_{\mathrm{class}}
+0.16L_{\mathrm{factor}}
+0.14L_{\mathrm{local}}
+0.14L_{\mathrm{artifact}}
+0.02L_{\mathrm{subtype}}.
\]

这些系数是代码中的配置值，不代表已证明最优。具体训练运行还需要核对 checkpoint 的类别权重、优化器与调度配置。

GM suite 会替换基础 Event 模型的相关实现与损失入口，因此不能只阅读基础类默认 loss 就断言 E31 的实际训练方式。

### 9.2 主分类损失

主任务使用 Good / Medium / Bad 标签。默认分类损失为对 log_softmax 输出的加权负对数似然；类别权重由运行配置决定。

不同实验存在不同类别权重、采样器与学习率设置。这些会影响结果，不能混写成一个始终不变的训练协议。

### 9.3 Factor：机制指标预测

前六个最终 Query 拼接：

\[
r_f=[q_1;\ldots;q_6]\in\mathbb{R}^{B\times576},
\qquad \hat f=f_{\mathrm{factor}}(r_f).
\]

发布模型的 factor 输出实际为 11 维，目标包括 QRS 可见性、检测一致性、基线跳变、平线比例、模板相关性等。源代码请求的候选列还需与实际可用特征取交集，不能仅按候选列表长度描述输出。

目标来自预计算的特征表，相关变换在训练数据上拟合。机制模式下，根据目标类型使用 BCEWithLogits 或 SmoothL1，再对各项取均值。

其中 detector_agreement 有特殊连接：代码用两张局部 QRS 概率图计算带活动门控的软一致性，覆盖 factor head 对这一维的预测。因此这一维损失也会监督局部图分支。

### 9.4 Local：七张时间图

在高分辨率卷积特征上使用 1×1 卷积：

\[
\hat M=\operatorname{Conv}_{1\times1}(H)
\in\mathbb{R}^{B\times7\times625}.
\]

七张图对应 QRS-A、QRS-B、baseline、contact、reset、flatline、detail。局部头直接连接 H，没有分别连接到同名 Query。

局部目标由输入通道的阈值、比值和非线性公式生成，再调整到输出长度。它们是软伪标签，不能称作人工逐点标注；QRS-A/B 也不能等同于实际运行两套外部 QRS 检测器获得的真值。

\[
L_{\mathrm{local}}
=0.55L_{\mathrm{QRS,focalBCE}}
+0.25L_{\mathrm{contact/reset/flatline,focalBCE}}
+0.20L_{\mathrm{baseline/detail,SmoothL1}}.
\]

### 9.5 Artifact：区分存在伪影与质量严重受损

目标来源包括训练集特征阈值、构造元信息、区域标签和主质量标签。部分阈值使用训练特征的 95% 分位。

存在伪影的记录不一定属于 Bad：例如，一段带轻微基线漂移的 ECG 仍可能保留可用形态。

\[
L_{\mathrm{artifact}}
=L_{\mathrm{presence}}
+0.35L_{\mathrm{severity}}
+0.65L_{\mathrm{bad}}
+0.75L_{\mathrm{artifact\text{-}nonbad}}.
\]

最后一项惩罚“存在伪影但主标签并非 Bad”样本上的 Bad 概率。

这里存在直接作用于主分类头的梯度路径。E31 从三分类原始 logits 派生：

\[
a_{\mathrm{bad}}
=a_2-\operatorname{logsumexp}(a_0,a_1).
\]

其 sigmoid 等于 Bad 概率，所以相关伪影损失会直接约束主分类输出，不能把它们全部归为只训练独立辅助头。

### 9.6 Subtype：细分类与边界监督

子类型来自协议表中的既有标签；未知或不匹配的标签不进入相应监督。损失组合为：

\[
L_{\mathrm{subtype}}
=L_{\mathrm{leaf\,CE}}
+0.35L_{\mathrm{family\,CE}}
+0.55L_{\mathrm{boundary\,BCE}}.
\]

这些标签主要描述实验协议中的质量子类型和边界，不应解释为临床病种。

### 9.7 辅助监督的作用范围

| 路径 | 如何影响分类 |
|---|---|
| 主分类损失 | 更新分类头、Query、Conformer 和卷积前端 |
| Factor 损失 | 更新机制头及共享表示；一致性维还连接局部图 |
| Local 损失 | 主要监督高分辨率前端与局部头 |
| Artifact 损失 | 更新辅助头与共享表示；其中部分项直接约束主分类 |
| Subtype 损失 | 更新相应 Query、辅助头和共享表示 |

来源：[损失组合](../../src/transformer_pipeline/data_v1_gapfill/support/run_gm_mechanism_repair_suite.py)、[局部与伪影监督](../../src/transformer_pipeline/data_v1_gapfill/support/run_event_factorized_sqi_conformer.py)。

## 10. 12 导联 LeadWiseSharedConformer

### 10.1 输入归一化和视图

输入为 B×12×1250。每个导联使用训练集上拟合的均值和标准差归一化。它与 BUT 的逐窗口 robust-z 处理不同。

令归一化后的单导联为 x，八个视图为：

\[
[x,\Delta x,|\Delta x|,M_{125}(x),x-M_{31}(x),
x-M_{125}(x),|x|,\tanh(x^2)].
\]

两种模型虽然都有八通道，但通道定义不同，不能互换预处理。

### 10.2 导联共享主干

将导联维并入 batch：

\[
B\times12\times8\times1250
\rightarrow(B\cdot12)\times8\times1250.
\]

随后使用同一组卷积、Conformer 和 Query 参数处理所有导联。每导联都经历：

~~~text
1250 采样点
→ 625 个高分辨率位置
→ 157 个上下文 token
→ 加入 8 个 Query
→ Conformer
→ Query 对 625 个位置做交叉注意力
~~~

共享参数限制了模型规模，也鼓励不同导联复用局部质量模式。结构代价是：该主干阶段没有显式建模不同导联 token 之间的交互。

### 10.3 跨导联 mean/max 融合

恢复形状后：

\[
Q\in\mathbb{R}^{B\times12\times8\times96}.
\]

每个导联取最后两个 Query，分别命名为 BORDERLINE 和 ARTIFACT：

\[
r_l=[q_{l,6};q_{l,7}]
\in\mathbb{R}^{B\times192}.
\]

再沿导联维做均值与逐元素最大值：

\[
r=[\operatorname{mean}_l(r_l);\operatorname{max}_l(r_l)]
\in\mathbb{R}^{B\times384}.
\]

最后：

~~~text
LayerNorm(384)
→ Linear(384, 96) → GELU → Dropout
→ Linear(96, 2)
~~~

mean 汇总总体响应，max 保留少数导联上的强响应。max 是逐特征维计算，不表示选择一条完整的“最差导联”；响应方向是否对应污染需要检查。

跨导联融合采用池化，没有跨导联 attention。该模型也没有显式使用导联位置图或电生理拓扑作为网络结构。

### 10.4 辅助任务

前六个 Query 先跨导联取均值，再拼接预测七项全局特征：

median_rms、median_ptp、median_diff95、median_base_std、median_high_rms、lead_corr_mean、amp_entropy。

这些是波形和跨导联统计目标，不应笼统说成原始论文中的七种经典 SQI。

局部头为每个导联预测四张图：QRS-like 陡变、基线、细节和近零幅度。这些同样是规则生成的伪标签。

TrainConfig 中的默认损失系数为：

\[
L=L_{\mathrm{weighted\,CE}}
+0.06L_{\mathrm{factor,SmoothL1}}
+0.03L_{\mathrm{local,SmoothL1}}.
\]

具体冻结运行可能覆盖默认值，应读取其配置。发布推理封装按类别概率输出二分类，而报告中的验证集阈值选择是另一个评估层面的设置。

来源：[LeadWiseSharedConformer 与训练目标](../../src/supplemental_transformer_experiments/sqi12_gapfill/run.py)。

## 11. 两个版本的算法差异

| 维度 | BUT 单导联 E31 | Set-A 12 导联 |
|---|---|---|
| 输入通道 | 全局尺度与稳健尺度等八视图 | 每导联另一组八视图 |
| 核心主干 | 卷积前端、Conformer、Query | 同样结构，跨导联共享参数 |
| 双分辨率 | 625 高分辨率 / 157 上下文 | 每导联相同 |
| 高分辨率交叉注意力 | 有 | 有 |
| 分类表示 | 全部八个 Query 的均值 | 每导联最后两 Query，再跨导联 mean/max |
| 类别 | 三类 | 两类 |
| Factor 输出 | 发布模型为十一项 | 七项统计目标 |
| 局部图 | 七张 | 每导联四张 |
| 其他辅助任务 | 伪影、子类型与边界 | 当前主实现为 factor/local |
| 显式跨导联注意力 | 不适用 | 无 |

两者共同的结构原则是：压缩序列建立上下文，再让少量 Query 读取较细特征，并用辅助目标约束表示。多导联模型另需决定如何融合不同导联的证据。

## 12. SMC、训练协议与实验结果的关系

### 12.1 SMC 在网络之外

SMC 位于训练数据构造流程中：从候选生成样本中选择子集，尝试改善生成样本与原生差质量样本的分布匹配。

~~~text
原生训练数据与候选生成数据
→ 约束与 SMC 子集选择
→ 固定训练集合
→ Conformer 训练
→ 固定模型推理
~~~

SMC 不参与 Conformer 的注意力计算，也不在每次预测时运行。数据构造带来的提升与模型结构带来的提升，需要分别对照。

### 12.2 评价时必须区分的设置

- 构造协议：原生数据、固定合成、随机选择、SMC 选择；
- 数据划分：窗口、记录或受试者层面的隔离；
- 输入表示：全局 SQI、局部 SQI、波形多视图；
- 网络结构：MLP、CNN、ResNet、Conformer；
- 训练方式：采样器、辅助损失、类别权重、学习率计划；
- 结果口径：单 checkpoint、多 seed 均值、平均概率 ensemble。

这些设置中的多个因素同时改变时，性能差异不能只归因于 Conformer。

### 12.3 最终 BUT 对照

最终修订报告的 BUT 主表为：

| 模型 | Accuracy | Macro-F1 | Medium recall |
|---|---:|---:|---:|
| Global 7-SQI LM-MLP | 0.8691 | 0.8844 | 0.7563 |
| Local-window SQI | 0.8886 | 0.9040 | 0.8259 |
| Matched 1D ResNet | 0.9355 | 0.9466 | 0.9256 |
| Corrected Full E31 | 0.9284 | 0.9398 | 0.9198 |

深度模型行是三 seed 均值；确定性 SQI 基线只报告一次。此处省略标准差以便比较，完整不确定性在原报告中。

这些结果支持：在该协议下，局部 SQI 和波形模型比全局 SQI 保留了更多有用信息，尤其体现在 Medium 类。

Full E31 与配对 ResNet 的比较区间跨过零，且损失权重、训练调度并非完全相同，无法据此证明 Conformer 架构普遍优于 ResNet，也不能隔离出 attention 的纯因果贡献。

BUT 主结果明确属于数据集内窗口级评价。使用受试者聚类方法估计不确定性，不等于训练与测试已经按受试者完全隔离。

### 12.4 Set-A 对照

最终修订报告中，Full E31 三 seed 平均 accuracy 约为 0.9128；selected-five SVM 的 ROC-AUC 为 0.9237。

这些指标回答不同问题：accuracy 依赖操作阈值，ROC-AUC 描述排序能力。它们也不能与传统复现阶段约 0.948 的准确率直接相减来判断改进，因为数据构造及评价协议不同。

### 12.5 消融能够回答什么

项目保留了移除高分辨率交叉注意力、均值化高分辨率特征、Query 干预、局部特征移植、class-only、raw-only 等分析。

这类实验可以检查某条信息路径是否影响输出，但解释需要限定：

1. 替换 Query 后预测变化，说明该表示影响决策，不能自动证明其名称对应真实生理机制。
2. 移除高分辨率路径导致变化，需要结合重新训练、相同协议及多个种子判断稳定性。
3. class-only/raw-only 与正式模型若使用不同训练合同，属于描述性对照。
4. 少量局部污染案例不能替代跨受试者、跨设备的泛化验证。

来源：[Chapter 4 修订实验记录](notes/chapter4_revision_experiment_report.md)。正式结果见[提交报告](../../Report/Report.pdf)。

## 13. 已核对的前向形状与配置边界

本次使用项目虚拟环境、CPU 和发布的单导联权重，输入一个合成波形窗口，记录实际模块输出。该检查用于确认网络结构，不评价真实 ECG 性能。

| 模块 | 实际输出形状 |
|---|---|
| 八通道输入 | 1×8×1250 |
| hi_stem | 1×96×625 |
| ctx_down | 1×96×157 |
| 拼接 Query 并加位置编码 | 1×165×96 |
| 三层 Conformer | 1×165×96 |
| 高分辨率交叉注意力 | 1×8×96 |
| local_heads | 1×7×625 |
| factor_head | 1×11 |
| query_mean_class_head | 1×3 |

该发布实例中 Query、高分辨率融合、局部监督和伪影辅助功能开启，额外上层分支关闭。

源码候选、简化配置文件和发布 checkpoint 存在训练参数差异。例如本次读取的发布配置 dropout 为 0.12，当前 suite 中 E31 候选写为 0.08；类别权重也不同。因此：

- 描述网络结构时，可以引用已核对的 forward；
- 重放某个模型时，需要使用其 checkpoint 配置与归一化统计；
- 引用最终报告分数时，需要追踪对应冻结运行；
- 发布包的前向成功，不等于重现了最终报告的训练结果。

本次没有重训模型。12 导联结构由源码逐层核对，本节的实测形状来自单导联发布模型。

## 14. 常见误读

| 容易混淆的说法 | 与当前实现一致的表述 |
|---|---|
| 把八个 SQI 输入 Transformer | 输入八条波形派生时间序列 |
| Query 名称证明了对应机制 | 名称与辅助头提供软语义约束 |
| 七张局部图来自七个 Query | 局部图直接由高分辨率卷积特征预测 |
| E31 先预测 Bad，再预测 Good/Medium | 当前 E31 使用 Query mean 直接三分类 |
| 所有辅助损失都只训练独立头 | 部分伪影项直接约束主分类 logits |
| 12 导联只是把输入通道改成十二 | 每导联生成八视图、共享主干、再跨导联池化 |
| max pooling 选出最差导联 | 对每个表示维度分别取跨导联最大值 |
| 两版模型的八通道可直接互换 | 两版预处理与视图定义不同 |
| SMC 是 Conformer 的注意力组件 | SMC 位于训练样本选择阶段 |
| 波形模型提升证明 attention 最优 | 需要控制表示、训练协议和其他结构变量 |

## 15. 核心实现索引

| 阅读目标 | 源码 |
|---|---|
| BUT 八通道构造 | [make_dualview_channels](../../src/transformer_pipeline/data_v1_gapfill/support/run_clean_but_dualview_hier_transformer.py) |
| 位置编码与 Conformer Block | [基础编码模块](../../src/transformer_pipeline/data_v1_gapfill/support/run_event_factorized_sqi_conformer.py) |
| 双分辨率、Query 与交叉注意力 | [EventFactorizedSQIConformer](../../src/transformer_pipeline/data_v1_gapfill/support/run_event_factorized_sqi_conformer.py) |
| E31 决策、辅助头与损失 | [GMMechanismConformer、model_loss_suite、suite_candidates](../../src/transformer_pipeline/data_v1_gapfill/support/run_gm_mechanism_repair_suite.py) |
| 12 导联完整前向 | [LeadWiseSharedConformer](../../src/supplemental_transformer_experiments/sqi12_gapfill/run.py) |
| 发布模型的输入与加载 | [推理模型封装](../../src/ecg_sqi_inference/models.py) |
| 项目研究结论 | [Findings](../../docs/findings.md) |
| 正式提交报告 | [Report.pdf](../../Report/Report.pdf) |
