# BUT balanced-v3：Full E31 与 single-lead 7-SQI baseline

> 后续三个预冻结 subject splits 的敏感性实验显示，Full E31 的相对优势随 split 明显变化；完整结论见 `reports/but_e31_vs_svm_split_sensitivity.md`。因此本报告中的 balanced-v3 数字不得单独用于宣称稳定的通用优势。

> 协议角色已更新：subject-disjoint 结果仅作为 robustness audit；Chapter 4 的 BUT 主模型比较恢复为 within-dataset window-level protocol，见 `reports/but_window_level_recovery_report.md`。

## 协议冻结

本轮采用 **exploratory fixed subject-grouped holdout (balanced v3)**：train/validation/test subjects 分别为 `100,103,105,111,115,118,121,125,126` / `114,123,124` / `104,113,122`。split manifest SHA-256 为 `72bbccd204a85d979750d84a4b3f4cb76a0ed306a9597919e957168a5390af66`。validation 和 test 仅含 native BUT，test 使用全部 408 个合格窗口，未做 test subsampling。

这里没有使用 Set-A 的序贯粒子 SMC。BUT 的均衡发生在 train-only sampler：先均匀选择 good、medium、bad，再在类别内均匀选择 subject/donor；期望类别质量均为 1/3，native/generated 质量为 65.55%/34.45%，并关闭额外 class weighting。generated samples 跟随 donor subject 归组。

balanced-v3 是在发现原 subject-111 holdout 极端失衡后确定的 post-hoc split，因此与旧 split 均只作为探索性 fixed subject-grouped holdout，不作为独立确认性证据；现已冻结，不再继续搜索 split 或训练协议。

## Full E31 三个 seeds

Full E31 严格使用 `query mean → direct 3-class softmax`。checkpoint 仅按 validation maximum balanced accuracy 选择。

| Seed | Accuracy | Macro-F1 | Balanced accuracy | Good recall | Medium recall | Bad recall |
|---:|---:|---:|---:|---:|---:|---:|
| 20260876 | 0.9093 | 0.8816 | 0.8791 | 0.9440 | 0.6933 | 1.0000 |
| 20260877 | 0.9387 | 0.9155 | 0.9138 | 0.9680 | 0.7733 | 1.0000 |
| 20260878 | 0.9412 | 0.9199 | 0.9276 | 0.9560 | 0.8267 | 1.0000 |
| Mean ± SD | 0.9297 ± 0.0177 | 0.9057 ± 0.0209 | 0.9068 ± 0.0250 | 0.9560 ± 0.0120 | 0.7644 ± 0.0671 | 1.0000 ± 0.0000 |

三个 seed 的概率平均集成达到 accuracy 0.9412、macro-F1 0.9228、balanced accuracy 0.9244；recall 为 good 0.9600、medium 0.8133、bad 1.0000，confusion matrix（行是真值 good/medium/bad）为 `[[240,10,0],[9,61,5],[0,0,83]]`。

### 六-seed稳定性追加审计

保持 split、sampler、模型和 checkpoint 规则不变，追加 seeds 20260879–20260881，accuracy 分别为 0.9240、0.8897、0.9044。全部六个 seed 的 accuracy 为 0.9179 ± 0.0203，中位数 0.9167；原 seed 20260876 的 0.9093 距均值仅 −0.42 SD，且不满足 1.5-IQR 离群规则，因此不能作为“极端 seed”删除。主要波动来自 medium recall（六-seed SD 0.0924）。

六-seed概率 ensemble 的 accuracy 为 0.9363、macro-F1 0.9144、balanced accuracy 0.9187，confusion matrix 为 `[[239,11,0],[8,60,7],[0,0,83]]`。原三-seed 0.9412 结果作为预先完成的正式矩阵保留；六-seed结果作为稳定性审计并列报告，不选择或省略任何已完成 seed。

## 论文口径 single-lead baseline

两种 baseline 均直接使用 7 个真实 SQI：iSQI、bSQI、pSQI、sSQI、kSQI、fSQI、basSQI，没有复制或扩展为伪 84-SQI。缺失值和 StandardScaler 参数仅从 train 拟合。

- RBF-SVM：固定 `C=1.0`、`gamma=0.14`、无 class weight。
- LM-MLP：`7-8-1` one-vs-rest，Levenberg–Marquardt、MSE，以 validation accuracy 选择。

| Model | Accuracy | Macro-F1 | Balanced accuracy | Good recall | Medium recall | Bad recall |
|---|---:|---:|---:|---:|---:|---:|
| Full E31（三 seed ensemble） | **0.9412** | **0.9228** | **0.9244** | **0.9600** | 0.8133 | 1.0000 |
| 7-SQI RBF-SVM | 0.9044 | 0.8867 | 0.9200 | 0.8800 | **0.8800** | 1.0000 |
| 7-SQI LM-MLP | 0.8676 | 0.8552 | 0.8969 | 0.8240 | 0.8667 | 1.0000 |

Full E31 相对 RBF-SVM 的 accuracy/macro-F1/balanced accuracy 分别提高 3.68/3.61/0.44 个百分点；相对 LM-MLP 分别提高 7.35/6.76/2.76 个百分点。Full E31 的总体 accuracy 和 macro-F1 最佳，但 medium recall 低于两个 SQI baseline，不能隐去这一边界取舍。

RBF-SVM confusion matrix 为 `[[220,30,0],[1,66,8],[0,0,83]]`；LM-MLP 为 `[[206,43,1],[4,65,6],[0,0,83]]`。由于 test 只有 3 个 subjects，subject-cluster 区间仍较宽，且 bad 窗口的 subject 覆盖有限，结果应继续标为 exploratory。

## Full E31 与 RBF-SVM 的逐窗口配对审计

固定比较三-seed Full E31 ensemble（0.9412）与确定性 7-SQI RBF-SVM（0.9044）。408 个相同 test windows 中，E31/SVM 分别正确 384/369 条；E31 对而 SVM 错 35 条，SVM 对而 E31 错 20 条，共同正确 349 条，共同错误 4 条，因此净差为 15 条。

| Subject | Model | N | Accuracy | 3-class macro-F1 | Good recall | Medium recall | Bad recall |
|---|---|---:|---:|---:|---:|---:|---:|
| 104 | Full E31 | 121 | 0.8926 | 0.5741 | 1.0000 | 0.6286 | N/A |
| 104 | RBF-SVM | 121 | 0.8512 | 0.5628 | 0.8721 | 0.8000 | N/A |
| 113 | Full E31 | 144 | 0.9306 | 0.5982 | 0.9153 | 1.0000 | N/A |
| 113 | RBF-SVM | 144 | 0.8750 | 0.5512 | 0.8559 | 0.9615 | N/A |
| 122 | Full E31 | 143 | 0.9930 | 0.9857 | 1.0000 | 0.9286 | 1.0000 |
| 122 | RBF-SVM | 143 | 0.9790 | 0.9561 | 0.9565 | 0.9286 | 1.0000 |

为保持定义一致，per-subject macro-F1 固定按 good/medium/bad 三类计算；subject 104 和 113 没有 native bad 真值，因此 bad recall 为 N/A，缺失类对三类 macro-F1 贡献为零。

净增按 subject 分别为 104：+5、113：+8、122：+2，三个 test subjects 都为正，但主要证据仍来自 104/113。按真值类别分解为 good：+20、medium：−5、bad：0；因此 15 条净增没有集中在 medium，E31 的优势来自 good，而 medium 上反而净少 5 条。bad 的 83 条全部由两个模型正确分类，不能形成模型间证据。

这项配对审计说明优势并非完全由单一 subject 驱动，但只有 3 个独立 subject，不能据此宣称稳定的跨受试者通用优势；subject-cluster bootstrap 在 3 clusters 下仅作描述性不确定性提示。

RBF-SVM 的 0.9044 可以从逐 subject 结果复现，并未发现配对错位。其 subject accuracy 为 0.8512、0.8750、0.9790，equal-subject accuracy 为 0.9018；高分部分受 subject 122 的 83 个 bad windows 全部正确影响，但简单等 subject 后仍接近 0.90。因此当前证据更支持“这个 split 上 7-SQI baseline 本身较强”，而不是实现异常。

## 权威输出

- Full E31 六-seed稳定性审计：`revision/but/balanced_subject_holdout_v3/full_gate_summary.json`
- 原三-seed冻结汇总：`revision/but/balanced_subject_holdout_v3/full_gate_summary_3seed_frozen.json`
- 原三-seed冻结预测：`revision/but/balanced_subject_holdout_v3/full_ensemble_predictions_3seed_frozen.npz`
- 六-seed离群诊断：`revision/but/balanced_subject_holdout_v3/full_six_seed_stability_audit.json`
- 7-SQI baselines：`revision/but/balanced_subject_holdout_v3/paper_single7_baselines/summary.json`
- E31 vs SVM paired audit：`revision/but/balanced_subject_holdout_v3/paired_full3_vs_rbf_svm_audit/`
- 协议冻结：`revision/but/balanced_subject_holdout_v3/exploratory_protocol_freeze.json`
