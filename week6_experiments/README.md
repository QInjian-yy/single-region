# 第六周实验

CAMELYON16 Seed123 五折实验。本周归档两组 Sharpen-Less + ConvNeXt-Tiny 编码器初始学习率实验，分别为 `2.5e-6` 和 `1.25e-6`。两组沿用第五周 Sharpen-Less 对应折的划分、WSI 标签、HDD 原始 LR 图像和 Top-4 HR 取块缓存。训练种子为 `1`，SR 关闭。

Test AUC 为五折均值 ± 样本标准差，Δ AUC 以上周 Test AUC 最优的 Sharpen-Less（ResNet18）为参照。Val AUC 和各项百分比均为五折均值，肿瘤 F1 按肿瘤正类计算。每折按验证 AUC 选 checkpoint，按验证集 BACC 选分类阈值。各列最高值以粗体标出，Test AUC 按均值比较。

## 五折汇总

| 实验 | 实验设置 | Test AUC | Δ AUC（百分点） | Val AUC | ACC (%) | BACC (%) | 肿瘤召回率 (%) | 特异度 (%) | 肿瘤 F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Sharpen-Less 基线](../week5_experiments/s123_rankattn_sharpen_less_hdd_5fold_20261130_012508/summary.json) | 第五周最优 Test AUC，ResNet18，`mix=0.05`，`temperature=0.925` | 0.868063 ± 0.037509 | — | 0.858785 | 79.15 | 78.52 | **75.00** | 82.04 | 74.59 |
| [ConvNeXt-Tiny 2.5e-6](s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737/summary.json) | 第六周，编码器初始 LR 为原版的 1/4 | **0.876549** ± 0.035904 | **+0.85** | 0.861082 | **82.44** | 79.91 | 66.25 | **93.56** | 75.44 |
| [ConvNeXt-Tiny 5e-6](../week5_experiments/s123_sharpen_less_convnext_enchalflr_hdd_5fold_20261204_005019/summary.json) | 第五周，编码器初始 LR 为原版的 1/2 | 0.857635 ± 0.048947 | −1.04 | 0.860630 | 79.64 | 78.13 | 70.00 | 86.25 | 73.61 |
| [ConvNeXt-Tiny 1e-5](../week5_experiments/s123_sharpen_less_convnext_tiny_hdd_5fold_20261203_151818/summary.json) | 第五周，ConvNeXt-Tiny 原学习率 | 0.850691 ± 0.060550 | −1.74 | **0.867799** | 81.96 | **80.29** | 71.25 | 89.32 | **76.41** |
| [ConvNeXt-Tiny 1.25e-6](s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849/summary.json) | 第六周，编码器初始 LR 为原版的 1/8 | 0.847105 ± 0.054856 | −2.10 | 0.863195 | 80.66 | 77.92 | 63.12 | 92.72 | 72.50 |

## 逐折 Test AUC

| 实验 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sharpen-Less 基线 | 0.863451 | **0.874668** | **0.898604** | 0.806516 | 0.897079 |
| ConvNeXt-Tiny 2.5e-6 | 0.898777 | 0.860705 | 0.879654 | **0.825133** | 0.918478 |
| ConvNeXt-Tiny 5e-6 | **0.907269** | 0.823138 | 0.880652 | 0.790226 | 0.886889 |
| ConvNeXt-Tiny 1e-5 | 0.827446 | 0.837766 | 0.888963 | 0.770612 | **0.928668** |
| ConvNeXt-Tiny 1.25e-6 | 0.882812 | 0.810173 | **0.898604** | 0.769614 | 0.874321 |

## ConvNeXt-Tiny 编码器学习率

同一 ConvNeXt-Tiny 骨干上，`2.5e-6` 的五折平均 Test AUC 较上周的 `1e-5` 和 `5e-6` 分别高 2.59 和 1.89 个百分点。相对 Sharpen-Less 基线，`2.5e-6` 在 Fold 0、3、4 提高，在 Fold 1、2 下降。编码器初始 LR 进一步降至 `1.25e-6` 后，平均 Test AUC 较 `2.5e-6` 下降 2.94 个百分点。

按各自验证集选出的阈值，在五折合计的 393 张测试切片上，Sharpen-Less 误报 42 张正常切片、漏检 40 张肿瘤切片。`2.5e-6` 的误报和漏检分别为 15 张和 54 张，`1.25e-6` 分别为 17 张和 59 张。`2.5e-6` 相对基线的 ACC 和 BACC 分别提高 3.29 和 1.38 个百分点，肿瘤召回率下降 8.75 个百分点。结果适用于这套五折划分和当前训练种子。

## 记录说明

两组 YAML 记录基础编码器 LR `1e-5`。归档的 Python 入口在创建 AdamW 时将编码器参数组的初始 LR 分别乘以 `0.25` 和 `0.125`，并在首个优化器更新前校验学习率。分类头初始 LR 为 `2e-4`。 [1/4 LR 入口](s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737/inputs/multiscale_sharpen_less_convnext_encquarterlr_train.py) · [1/8 LR 入口](s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849/inputs/multiscale_sharpen_less_convnext_enceighthlr_train.py)

各组包含五折汇总、训练入口与模型源码快照，以及每折的配置、数据来源、训练历史、验证预测、测试指标和逐张测试预测。 [第五周对照记录](../week5_experiments/README.md)
