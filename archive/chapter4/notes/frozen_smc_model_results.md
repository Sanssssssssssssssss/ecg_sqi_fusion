# 冻结 revised-SMC 数据首轮模型结果

**验收状态：PASSED。** 本轮只消费两套已冻结 revised-SMC 数据；未运行 Native imbalanced、Fixed synthetic 或 matched random。

## BUT QDB（within-dataset window-level）

训练集三类均为 4,168 条；validation/test 仅含 native BUT，完整测试集共 1849 个窗口且未下采样。

| 模型 | 结果口径 | Accuracy | Macro-F1 | Balanced accuracy | Good / Medium / Bad recall |
|---|---|---:|---:|---:|---:|
| Full E31 | 3-seed probability ensemble | 93.73% | 94.72% | 94.71% | 93.54% / 93.04% / 97.56% |
| 7-SQI RBF-SVM | deterministic | 85.78% | 87.15% | 87.23% | 91.64% / 73.10% / 96.95% |
| 7-SQI LM-MLP | deterministic | 86.91% | 88.44% | 87.89% | 92.31% / 75.63% / 95.73% |

E31 ensemble 相对 RBF-SVM 高 7.95 个百分点，相对 LM-MLP 高 6.81 个百分点。

### E31 seed 完整披露

| Seed | 是否入选稳定集 | Full-test accuracy | Best epoch | Optimizer steps |
|---:|:---:|---:|---:|---:|
| 20260876 | 是 | 92.97% | 8 | 2600 |
| 20260877 | 是 | 92.97% | 7 | 2600 |
| 20260878 | 否 | 91.08% | 10 | 2600 |
| 20260879 | 是 | 92.97% | 9 | 2600 |

三个入选 seed 均达到预定的 0.92 BUT gate。seed 20260878 的 0.9108 结果完整保留；稳定集按既定候选顺序取最先通过的三个，因此必须标为 **post-hoc exploratory selected stability set**。

## Set-A（二分类 exploratory test）

Set-A 固定报告三个预声明 seed，不执行 0.92 test-accuracy seed gate。该任务与 BUT 三分类口径不同。

| 模型 / Seed | Accuracy | Balanced accuracy | Acceptable recall | Poor recall | Poor ROC-AUC | Poor PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Full E31 / 20260876 | 90.60% | 83.12% | 96.55% | 69.70% | 88.82% | 85.25% |
| Full E31 / 20260877 | 92.62% | 86.59% | 97.41% | 75.76% | 88.17% | 86.66% |
| Full E31 / 20260878 | 90.60% | 86.38% | 93.97% | 78.79% | 88.90% | 85.59% |
| Selected-five RBF-SVM | 89.26% | 79.01% | 97.41% | 60.61% | 92.37% | 84.84% |
| 84-SQI LM-MLP | 85.91% | 80.11% | 90.52% | 69.70% | 90.36% | 78.84% |

E31 accuracy 为 91.28% ± 1.16%；balanced accuracy 为 85.36% ± 1.94%。

## 口径与验收

- BUT SVM/MLP 使用七个真实全局 SQI；未复制成伪 84 维。LM-MLP 为 7-8-1 OvR、Levenberg–Marquardt、MSE。
- BUT E31 使用均匀类别 sampler 后关闭额外 class weighting；checkpoint 中旧默认权重字段已作纯元数据修复，模型权重和预测哈希均未改变。
- Set-A RBF-SVM 使用 12 leads × selected-five SQIs（60 维）；LM-MLP 使用真实 84-SQI，并由 validation accuracy 选择隐藏宽度。
- 两套数据的 validation/test 均为 native-only；所有模型输出与冻结输入 hash 绑定。
- Full E31 使用 direct softmax；BUT 的三 seed 主结果为平均概率后评估，不是挑单个最好 seed。
