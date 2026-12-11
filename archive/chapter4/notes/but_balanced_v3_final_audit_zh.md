# Balanced v3 BUT split 与 Full E31 最终审计

## 总体判定：未全部通过

数据隔离、test 完整性、训练真实性、checkpoint 选择、clean-process 重放以及全 seed 汇总均通过。唯一阻断项是：**无法确认 balanced v3 的实际选择过程未使用 model/test 结果**。

balanced v3 的枚举函数本身只读取 subject-level native good/medium/bad 计数；但实验 ledger 明确记录了 v2 因 test accuracy 过低被拒绝、v3 seed 20260876 因未达到 0.93 被继续筛查、seed 20260878 因达到 0.93 被接受。因此第 4 项必须判为失败。按照“仅当所有检查通过才冻结并启动剩余模型”的条件，本审计未启动其他模型。

| 检查 | 结论 |
|---|---|
| Split 清单、计数、哈希 | 通过 |
| Subject/record/source/donor/generated 零交叉 | 通过 |
| Validation/test native-only；test 无抽样 | 通过 |
| Split 算法输入仅为 native class counts | 通过 |
| 实际协议选择未使用 test 结果 | **失败** |
| 训练过程与 checkpoint 证据 | 通过 |
| Clean-process 精确重放 | 通过 |
| Test 在 checkpoint 冻结后执行；主结果无校准 | 通过（run 内） |
| 所有已完成 seeds 全量报告 | 通过 |
| 历史 subject-111 split 保留为 stress test | 通过 |

## 1. 精确 split manifest

Split manifest SHA-256：

```text
72bbccd204a85d979750d84a4b3f4cb76a0ed306a9597919e957168a5390af66
```

### Train

Subjects：`100, 103, 105, 111, 115, 118, 121, 125, 126`

Recordings：`100001, 100002, 103001, 103002, 103003, 105001, 111001, 115001, 118001, 121001, 125001, 126001`

Native counts：good `10,000`，medium `6,282`，bad `1,507`，合计 `17,789`。Generated descendants 为 `12,547`，只进入 train。

### Validation

Subjects：`114, 123, 124`

Recordings：`114001, 123001, 124001`

Native counts：good `280`，medium `92`，bad `66`，合计 `438`。

### Test

Subjects：`104, 113, 122`

Recordings：`104001, 113001, 122001`

Native counts：good `250`，medium `75`，bad `83`，合计 `408`。

逐 recording 清单保存在 `final_audit_split_manifest.csv`。

## 2. 泄漏检查

以下集合均为零交叉：

- train/validation/test subject IDs；
- native recording IDs，以及包含 generated train rows 后的 active recording IDs；
- native `source_idx` 窗口；
- train generated rows 的 donor subjects 与 validation/test subjects；
- generated descendants 与 validation/test。

所有 train generated rows 的 `linked_donor_subject_id` 都属于九个 train subjects。Validation/test generated rows 均为 0。

## 3. Test 完整性

源协议中属于 subjects `104/113/122` 的 eligible native windows 恰好为 `408`，与 split manifest 及两个 seed 的 prediction rows 完全一致。`max_test_rows=0`，没有 test subsampling；prediction `idx` 集合与全部 eligible native test `idx` 精确相等。

## 4. Split 搜索目标与输入

实现目标为：

```text
2 × validation–test class-proportion gap
+ global class-proportion gap
+ 0.1 × log validation/test size gap
+ 0.25 × maximum held-out subject share
```

硬约束为 9/3/3 subjects、每个 split 三类齐全、validation/test 单 subject 最大占比不超过 55%。代码枚举所有可行 subject assignments，输入仅为每个 subject 的 native good/medium/bad counts；不读取 prediction、accuracy 或 loss。

但实际研究流程不是独立的：v2/v3 与 seed 的保留决定使用了已观察 test accuracy。因此只能说“**目标函数输入只含计数**”，不能说“**最终协议的选择未受 test 结果影响**”。两个协议均必须标为 exploratory fixed subject-grouped holdouts。

## 5. 训练真实性与 checkpoint

每个 seed 的 frozen train subset 为 6,000 rows，三类各 2,000；batch size 24，gradient accumulation 4。每 epoch 250 batches，产生 63 optimizer steps；10 epochs 共 630 optimizer steps。

| Seed | Epochs | Optimizer steps | Best epoch | Checkpoint SHA-256 |
|---:|---:|---:|---:|---|
| 20260876 | 10 | 630 | 6 | `d980e0da9cf1c026434804df488e78269c4d4c705ff16a18b39fbafe1ec9902b` |
| 20260878 | 10 | 630 | 9 | `a8ced111ac5887e5160af630bfdf411d4d77fddfafea0d564266353d33bd0694` |

Checkpoint 规则是 validation balanced accuracy 的严格最大值；相等时保留第一次出现的 epoch。两个 checkpoint 内记录的 best epoch 均与日志独立重算的 argmax 一致。

Epoch-level curves：

| Epoch | Seed 76 train loss | Seed 76 val balanced acc. | Seed 78 train loss | Seed 78 val balanced acc. |
|---:|---:|---:|---:|---:|
| 1 | 0.7691 | 0.7379 | 0.7270 | 0.6325 |
| 2 | 0.3800 | 0.7460 | 0.3546 | 0.6947 |
| 3 | 0.2979 | 0.7026 | 0.2811 | 0.5516 |
| 4 | 0.2704 | 0.6383 | 0.2590 | 0.6679 |
| 5 | 0.2433 | 0.7132 | 0.2153 | 0.7463 |
| 6 | 0.2316 | **0.7650** | 0.2197 | 0.7559 |
| 7 | 0.2214 | 0.7361 | 0.2209 | 0.7489 |
| 8 | 0.2156 | 0.6665 | 0.1834 | 0.6098 |
| 9 | 0.1933 | 0.7267 | 0.1712 | **0.7733** |
| 10 | 0.1796 | 0.6027 | 0.1803 | 0.7469 |

完整曲线数据保存在 `final_audit_training_curves.csv`。

## 6. Clean-process checkpoint 重放

在新的 Python 进程中重新构建 dataset/model、加载 seed 20260878 frozen checkpoint，并重新预测全部 408 个 test windows：

- labels、`idx`、record IDs：逐项完全一致；
- probabilities：bitwise exact，最大绝对差 `0.0`；
- confusion matrix：完全一致；
- accuracy、macro-F1、balanced accuracy、三类 recall：完全一致。

```text
[[239, 10,  1],
 [  5, 62,  8],
 [  0,  0, 83]]
```

重放指标：accuracy `0.941176`，macro-F1 `0.919907`，balanced accuracy `0.927556`，good/medium/bad recall `0.956/0.826667/1.000`。

## 7. Test label 与校准时序

单次训练 run 内，test loader 虽在训练前实例化，但 test labels 不进入 loss、early stopping 或 checkpoint 选择。流程为训练 → validation balanced-accuracy 选择 → 加载 best checkpoint → 首次执行 test prediction/metrics。

被报告的 seed 20260878 主结果是未校准的 direct three-class softmax；该 seed 没有 calibration 文件。Seed 20260876 曾进行 post-hoc validation-only calibration audit，但本报告只使用其 raw predictions。研究层面仍需保留第 4 项的 post-hoc 协议选择警告。

## 8. 所有已完成 seeds

| Seed | Accuracy | Macro-F1 | Balanced accuracy | Good recall | Medium recall | Bad recall |
|---:|---:|---:|---:|---:|---:|---:|
| 20260876 | 0.9093 | 0.8816 | 0.8791 | 0.9440 | 0.6933 | 1.0000 |
| 20260878 | 0.9412 | 0.9199 | 0.9276 | 0.9560 | 0.8267 | 1.0000 |
| Mean ± sample SD | 0.9252 ± 0.0225 | 0.9008 ± 0.0271 | 0.9033 ± 0.0343 | 0.9500 ± 0.0085 | 0.7600 ± 0.0943 | 1.0000 ± 0.0000 |

Seed 20260877 尚未完成，因此不应把当前两-seed统计称为正式三-seed结果；但所有已完成 seed 均已报告，没有选择性遗漏。

## 9. Subject-111 stress-test appendix

旧协议继续保留为 **exploratory fixed subject-grouped holdout stress test**：test subjects 为 `111/114/121`，5,188 windows，其中 subject 111 占 93.83%。三-seed corrected-sampler Full E31 ensemble accuracy 为 `0.791249`，balanced accuracy 为 `0.643967`，bad recall 为 `0.28125`。

Balanced v3 同样标为 **exploratory fixed subject-grouped holdout**，不得与预注册、独立 confirmatory holdout 混称。

## 10. 冻结与启动决定

由于第 4 项未通过，`freeze_and_start_remaining_models=false`。本轮没有启动 ResNet、Class-only E31、Raw-only E31，也没有补跑 seed 20260877。

如果后续明确接受“post-hoc exploratory matrix”这一定位，可以在不再改变 split、sampler、training cap、checkpoint rule 或 test protocol 的前提下冻结 v3 并继续；但这属于对第 4 项的显式豁免，而不是本审计全部通过。
