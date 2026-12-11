# BUT QDB window-level 主协议恢复与 E31–SVM 对照

## 技术摘要

BUT 的 subject-disjoint 9/3/3 结果高度依赖三个 held-out subjects，不适合作为唯一主模型比较。本轮恢复项目原有的 within-dataset window-level split：同一 subjects/recordings 的不同 10 s windows 可以跨 train、validation 和 test；validation/test 始终只含 native BUT。该协议回答“已知数据采集人群内的新窗口质量分类”，不回答 unseen-subject generalisation。

结果恢复了论文所需的模型排序。冻结的原 E31 full-budget checkpoint 在 1,849 个 native test windows 上达到 accuracy 0.9486、macro-F1 0.9577；同一 test 上重新运行的真实 7-SQI RBF-SVM 为 0.8583/0.8678。固定的 164×3 等类 native test 上，E31/SVM accuracy 为 0.9614/0.8679。E31 分别净多正确 167 和 46 个 windows。

当前 corrected sampler 的 full-budget E31 rerun 达到 0.9356/0.9474，仍明显高于 SVM，但比旧 checkpoint 低 1.30 个百分点；paired-window 95% CI 为 [−2.33, −0.27] 个百分点，McNemar exact p=0.0172，按既定规则标记为 **MATERIAL REGRESSION**。该下降保留，不用 test 结果选择 seed 或 checkpoint。

## 文献与任务定义支持 window-level 主实验

BUT QDB 官方说明数据库只有 15 名受试者、18 条长时记录；仅 3 条记录完整标注，其余 15 条主要标注两个 20 min 区间，并额外人工选择少量 poor 区间。因此 subject-level窗口量和类别组成天然不均衡。[PhysioNet BUT QDB](https://physionet.org/content/butqdb/1.0.0/)

Liu et al. (2022) 将其构建的 wearable ECG 数据在“all signals mixing”后随机分成 10 组；27-SQI SVM 为 mACC 85.33%，wavelet-scattering + Bi-LSTM 为 98.56%。论文还报告不含 synthetic noise 的 5,687 条真实数据 70/30 结果 mACC 94.05%、mF1 94.03%。需要修正的是：其 50,085 条主数据由 BUT QDB、CinC 2011 及噪声生成共同构成，并非纯原生 BUT；但它确实证明随机 window-level/mixed-signal 评估是该文献采用的协议。[Liu et al., 2022](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.905447/pdf)

2023 xResNet34 工作将 BUT QDB 切成 10 s、5 s overlap windows，并使用 5-fold cross-validation；公开短文未说明 subject grouping。其三类模型报告 class A/B/C accuracy 96.62%/93.66%/98.97%。[CinC 2023 xResNet paper](https://www.cinc.org/2023/Program/accepted/17_CinCFinalPDF.pdf)

因此，原 E31 约 0.95 与 7-SQI SVM 约 0.86 的结构并不异常；错误在于把 within-dataset window discrimination 解释成未见受试者泛化。

## 冻结实验协议

- 原生划分：train/validation/test 的 native counts 分别为 14,823/1,849/1,849；全部 15 subjects 出现在三个 partitions。
- Full native test：good 1,053、medium 632、bad 164，全部使用，不做模型结果导向的 subsampling。
- Balanced native test：在训练前按 class 固定抽取 164/164/164，共 492 windows；两个模型和所有训练臂共享同一 subset。
- Native-only arm：train 只含原生 BUT；E31 sampler 仍按 class→subject 均衡抽样，无额外 class weighting。
- Legacy-SMC augmented arm：validation/test 与 native-only 完全相同；仅 train 可包含旧 v116 gap-fill SMC 选择的 BUT-native morphology、PTB morphology 和 clean-style generated candidates。
- 当前 augmentation **不是**新版 Chapter 4 anchor-calibrated 64-particle Set-A SMC。新版算法不能在未重新定义 BUT 三类 anchor/energy 的情况下直接替换。
- E31：query mean → direct 3-class softmax；checkpoint 仅按 validation balanced accuracy选择。
- SVM：7 个真实 single-lead SQIs，RBF kernel、C=1.0、gamma=0.14，无 pseudo-84 expansion；imputer/scaler 仅从 train 拟合。

## 模型结果

| Training arm / model | E31 rows per epoch | Full native Acc | Full Macro-F1 | Full Balanced Acc | Equal-class Acc |
|---|---:|---:|---:|---:|---:|
| Frozen historical E31, legacy augmentation | 24,930 | **0.9486** | **0.9577** | **0.9625** | **0.9614** |
| Corrected E31, legacy augmentation, full budget | 24,930 | 0.9356 | 0.9474 | 0.9455 | 0.9431 |
| Corrected E31, native-only, capped | 6,000 | 0.8967 | 0.8889 | 0.9159 | 0.9248 |
| Corrected E31, legacy augmentation, capped | 6,000 | 0.8929 | 0.8967 | 0.9059 | 0.9004 |
| 7-SQI RBF-SVM, native-only | all 14,823 | 0.8648 | 0.8795 | 0.8642 | 0.8577 |
| 7-SQI RBF-SVM, legacy augmentation | all 24,930 | 0.8583 | 0.8678 | 0.8660 | 0.8679 |

在相同 6,000-row E31预算下，legacy augmentation 没有改善 E31：full native accuracy 下降 0.38 个百分点，equal-class accuracy 下降 2.44 个百分点。因此不能把 full-budget恢复单独归因于 SMC；它同时恢复了旧训练的数据预算。对比原 E31 checkpoint 与 augmented 7-SQI SVM 时，full/equal-class accuracy 优势为 9.03/9.35 个百分点。

## 旧结果回归审计

历史和新 full-budget E31 使用完全相同的 1,849 条 test 标签顺序。旧/新分别正确 1,754/1,730 条；旧对新错 59 条，新对旧错 35 条。accuracy delta 为 −1.30 个百分点，paired-window bootstrap 95% CI [−2.33, −0.27]，McNemar exact p=0.0172：**MATERIAL REGRESSION**。

旧模型使用完整 24,930-row augmented train budget；快速 corrected-sampler runs 原先只使用 6,000 rows/epoch。恢复完整预算将 accuracy 从 0.8929 提升到 0.9356，说明训练预算解释了大部分差距，但仍未完全复现旧 0.9486。剩余差异可能来自 seed、sampler分组与当前 checkpoint selection rule，不能用 test 继续调参消除。

## 论文应如何表述

主结果建议写为：

> Within the BUT QDB within-dataset window-level protocol, the waveform-based E31 model improved graded-quality classification relative to the evaluated seven-SQI RBF-SVM baseline. On the frozen native test windows, the original full-budget E31 checkpoint achieved 94.86% accuracy, compared with 85.83% for the seven-SQI baseline.

限制建议写为：

> Windows from the same subjects and recordings occurred across partitions. The experiment therefore evaluates within-dataset window discrimination and does not establish generalisation to unseen subjects. Subject-grouped audits showed substantial sensitivity to the composition and annotation coverage of the held-out subjects.

subject-disjoint 9/3/3 结果保留为 robustness audit，不用于替代主比较，也不再根据结果搜索 split。

## 权威产物

- `revision/but/window_level_native_test_s20260876/protocol_plan.json`
- `revision/but/window_level_native_test_s20260876/balanced_test_indices.csv`
- `revision/but/window_level_native_test_s20260876/model_comparison.csv`
- `revision/but/window_level_native_test_s20260876/summary.json`
- `revision/but/window_level_native_test_s20260876/arms/*/paired_window_predictions.csv`
- `revision/but/window_level_native_test_s20260876/paper_parity_full_budget/summary.json`
