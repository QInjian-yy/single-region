# 第五周实验

CAMELYON16 Seed123 五折实验。此目录收录五折平均 Test AUC 严格高于 RankAttn 基线（0.841456117）的 6 组实验。

Test AUC 为五折均值 ± 样本标准差，Δ AUC 以 RankAttn 为参照。Val AUC 和各项百分比均为五折均值。每折按验证 AUC 选 checkpoint，按验证集 BACC 选分类阈值。

## 五折汇总

| 实验 | WSI 池化设置 | Test AUC | Δ AUC（百分点） | Val AUC | ACC (%) | BACC (%) | 肿瘤召回率 (%) | 特异度 (%) | 肿瘤 F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RankAttn 基线](../week4_experiments/s123_hrk4_noema_scaleproj_lrselect_rankattn_5fold_20261127_101829/summary.json) | 原注意力池化 | 0.841456 ± 0.065621 | — | 0.866235 | 74.83 | 75.33 | 78.12 | 72.54 | 71.43 |
| [sharpen_less](s123_rankattn_sharpen_less_hdd_5fold_20261130_012508/summary.json) | `mix=0.05`，`temperature=0.925` | 0.868063 ± 0.037509 | +2.66 | 0.858785 | 79.15 | 78.52 | 75.00 | 82.04 | 74.59 |
| [meanmix05_sharpen](s123_rankattn_meanmix05_sharpen_hdd_5fold_20261129_142535/summary.json) | `mix=0.05`，`temperature=0.9` | 0.867633 ± 0.057560 | +2.62 | 0.850244 | 76.60 | 75.86 | 71.88 | 79.84 | 70.95 |
| [meanmix05](s123_rankattn_meanmix05_hdd_5fold_20261129_012213/summary.json) | `mix=0.05` | 0.857541 ± 0.036766 | +1.61 | 0.864878 | 79.39 | 77.70 | 68.75 | 86.65 | 73.12 |
| [sharpen_more](s123_rankattn_sharpen_more_hdd_5fold_20261130_012508/summary.json) | `mix=0.05`，`temperature=0.875` | 0.846960 ± 0.069820 | +0.55 | 0.864937 | 81.69 | 79.36 | 66.88 | 91.85 | 74.69 |
| [meanmix05_ctx](s123_rankattn_meanmix05_ctx_hdd_5fold_20261129_140442/summary.json) | `mix=0.05`，`context_mix=0.05`，`cosine_temperature=0.25` | 0.844762 ± 0.039953 | +0.33 | 0.868433 | 77.11 | 75.90 | 69.38 | 82.42 | 70.94 |
| [meanmix](s123_rankattn_meanmix_hdd_5fold_20261128_133429/summary.json) | `mix=0.1` | 0.843186 ± 0.024524 | +0.17 | 0.866247 | 77.87 | 77.32 | 74.38 | 80.26 | 73.03 |

## 逐折 Test AUC

| 实验 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RankAttn 基线 | 0.919837 | 0.747340 | 0.861702 | 0.809176 | 0.869226 |
| sharpen_less | 0.863451 | 0.874668 | 0.898604 | 0.806516 | 0.897079 |
| meanmix05_sharpen | 0.883832 | 0.873338 | 0.935505 | 0.776263 | 0.869226 |
| meanmix05 | 0.881793 | 0.827128 | 0.903923 | 0.815824 | 0.859035 |
| sharpen_more | 0.902174 | 0.735040 | 0.873670 | 0.824801 | 0.899117 |
| meanmix05_ctx | 0.857337 | 0.816489 | 0.907912 | 0.808511 | 0.833560 |
| meanmix | 0.841712 | 0.828125 | 0.865027 | 0.811503 | 0.869565 |

## 记录说明

本周各实验读取机械盘上的原始 LR 图像。RankAttn 基线的 LR 图像来自 SSD 镜像。各折划分、WSI 标签、训练配置和 Top-4 HR 缓存索引与对应基线记录一致。

`rankattn_step.json` 记录各折的池化设置与 HR 缓存索引哈希。`data_provenance.json` 记录实际缓存路径与数据来源。`run_info.json` 中的取块方法字段沿用了旧名称。
