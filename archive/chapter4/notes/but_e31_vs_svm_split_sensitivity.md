# BUT Full E31 与 7-SQI SVM：subject-split sensitivity

## 技术摘要

在不修改 balanced-v3 的前提下，本实验新增三个 9/3/3 subject-disjoint holdouts，并将 balanced-v3 作为 reference。所有新 split 在模型运行前仅由 subject-level native good/medium/bad counts 决定；统一使用 Full E31 seed 20260876，RBF-SVM 为确定性固定参数模型。

Full E31 的 window accuracy 在 4 个 splits 中胜出 3 次，但未形成稳定的大幅优势：四-split非加权平均 accuracy 仅比 SVM 高 0.87 个百分点，macro-F1 低 0.02 个百分点，balanced accuracy 低 1.24 个百分点。按 12 个 subject-split instances 等权后，E31/SVM accuracy 为 0.7776/0.7960。当前证据不能支持“Full E31 对 7-SQI SVM 有稳定、可推广的大幅提升”，只能支持 split-dependent 的弱 accuracy 优势。

## 四个 splits 显示明显的跨 subject 波动

| Split | Test subjects | Model | N | Accuracy | Macro-F1 | Balanced accuracy | Good recall | Medium recall | Bad recall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| balanced-v3 reference | 104/113/122 | Full E31 | 408 | 0.9093 | 0.8816 | 0.8791 | 0.9440 | 0.6933 | 1.0000 |
| balanced-v3 reference | 104/113/122 | RBF-SVM | 408 | 0.9044 | 0.8867 | 0.9200 | 0.8800 | 0.8800 | 1.0000 |
| split01 | 114/123/124 | Full E31 | 438 | 0.7009 | 0.7068 | 0.7832 | 0.6214 | 0.7283 | 1.0000 |
| split01 | 114/123/124 | RBF-SVM | 438 | 0.6347 | 0.6997 | 0.7791 | 0.4607 | 0.9674 | 0.9091 |
| split02 | 103/122/125 | Full E31 | 605 | 0.8711 | 0.7604 | 0.9008 | 0.8505 | 0.8519 | 1.0000 |
| split02 | 103/122/125 | RBF-SVM | 605 | 0.8579 | 0.7408 | 0.9071 | 0.8323 | 0.8889 | 1.0000 |
| split03 | 113/114/121 | Full E31 | 464 | 0.6272 | 0.6899 | 0.8371 | 0.5113 | 1.0000 | 1.0000 |
| split03 | 113/114/121 | RBF-SVM | 464 | 0.6767 | 0.7122 | 0.8435 | 0.5847 | 0.9643 | 0.9815 |

对应的 Full-minus-SVM accuracy 为 +0.49、+6.62、+1.32 和 −4.96 个百分点。Full E31 在 split03 明确落后；SVM 在 balanced-v3、split02 和 split03 的 balanced accuracy 更高。四个离散比较点以精确表格呈现比趋势图更清楚，因此未增加图形。

## 配对差异仍由个别 subjects 和类别边界驱动

balanced-v3 的 E31/SVM 净正确窗口差为 +2，按 subject 为 +1/+2/−1；按类别为 good +16、medium −14、bad 0。

split01 的净差为 +29，但 subject 114 单独贡献 +60，subject 123/124 分别为 −19/−12；按类别为 good +45、medium −22、bad +6。该 split 的总体优势明显由 subject 114 驱动，不能解释为通用优势。

split02 的净差为 +8，主要来自 subject 125 的 +7；split03 的净差为 −23，主要来自 subject 113/121 的 −9/−16。跨 split 共同模式是 good/medium 边界的方向与幅度会随 subject 改变，而 bad 通常对两个模型都较容易。

## Split 与模型口径

- 粒度：native BUT windows；subject、recording、source window 与 generated descendants 严格跟随同一 subject split。
- 协议：9 train / 3 validation / 3 test subjects；validation/test 只含 native BUT，使用全部合格窗口。
- 新 split 硬约束：validation/test 均含三类；任一 subject 在 validation/test 的窗口占比不超过 0.55。
- 多 split 选择：候选只读取 subject-level native class counts；候选目标不读取 predictions、test accuracy 或 losses。三个 test sets 任意两组最多共享一名 subject。
- E31：固定 seed 20260876，class→subject/donor均衡 sampler，无额外 class weighting，query mean → direct 3-class softmax；checkpoint 仅按 validation balanced accuracy 选择。
- SVM：7 个真实 single-lead SQIs，RBF kernel、C=1.0、gamma=0.14，无 class weighting；imputer 和 StandardScaler 仅从 train 拟合。

## 限制与稳健性结论

只有 15 个 subjects，且 native bad 主要来自少数 subjects。即使限制单 subject 窗口占比，test 的 bad 支持仍不可避免地依赖 114、122 或 124；因此多 split 结果仍是探索性敏感性分析，而不是独立重复实验。

绝对 accuracy 从 0.6272 到 0.9093（E31）和 0.6347 到 0.9044（SVM）大幅变化，证明任一单 holdout 都可能给出过强印象。四个 split 结果应全部保留，不能再按模型结果继续筛 split。

## 建议

论文中可保留 balanced-v3 作为主要 exploratory holdout，但相对 baseline 的措辞应改为：Full E31 在多个预冻结 subject splits 上更常取得较高 window accuracy（3/4），平均优势较小，且 macro-F1、balanced accuracy 与 equal-subject结果未显示稳定优势。若需要支持“显著优于 baseline”的结论，下一步必须增加独立 subjects 或使用外部单导联数据，而不是继续搜索 split。

## 仍待回答的问题

需要进一步确定 Full E31 的 subject-dependent good/medium shift 是来自归一化、query特征、generated/native混合，还是 raw waveform 表征本身。该诊断应使用当前四个 frozen splits，不再新增结果导向的 split。

## 权威产物

- `revision/but/split_sensitivity_seed20260876/split_plan.json`
- `revision/but/split_sensitivity_seed20260876/summary.json`
- `revision/but/split_sensitivity_seed20260876/model_comparison.csv`
- `revision/but/split_sensitivity_seed20260876/model_deltas.csv`
- `revision/but/split_sensitivity_seed20260876/per_subject_metrics.csv`
- 每个 split 的逐窗口配对表位于 `revision/but/split_sensitivity_seed20260876/results/<split>/paired_window_predictions.csv`
