# 第六周实验

CAMELYON16 Seed123 五折实验。本周归档三组 Sharpen-Less 实验。两组 ConvNeXt-Tiny 比较编码器初始学习率，一组 InceptionNeXt Tiny 评估更换骨干，并接入 FastRAM V1。三组使用相同的划分、WSI 标签、HDD 原始 LR 图像和 Top-4 HR 取块缓存。训练种子为 `1`，SR 关闭。

Test AUC 为五折均值 ± 样本标准差。Val AUC 和各项百分比均为五折均值，肿瘤 F1 按肿瘤正类计算。每折按验证 AUC 选 checkpoint，按验证集 BACC 选分类阈值。各列最高值以粗体标出，Test AUC 按均值比较。

## 五折汇总

| 实验 | 实验设置 | Test AUC | Val AUC | ACC (%) | BACC (%) | 肿瘤召回率 (%) | 特异度 (%) | 肿瘤 F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ConvNeXt-Tiny 2.5e-6](s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737/summary.json) | 编码器 1/4 LR | **0.876549** ± 0.035904 | 0.861082 | **82.44** | **79.91** | **66.25** | **93.56** | **75.44** |
| [ConvNeXt-Tiny 1.25e-6](s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849/summary.json) | 编码器 1/8 LR | 0.847105 ± 0.054856 | **0.863195** | 80.66 | 77.92 | 63.12 | 92.72 | 72.50 |
| [InceptionNeXt Tiny 2.5e-6](s123_sharpen_less_inceptionnext_tiny_encquarterlr_fastram_v1_5fold_20261205_161322/summary.json) | 更换骨干，FastRAM V1 | 0.835254 ± 0.051624 | 0.846931 | 80.40 | 77.48 | 61.88 | 93.09 | 71.83 |

## 逐折 Test AUC

| 实验 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt-Tiny 2.5e-6 | **0.898777** | **0.860705** | 0.879654 | **0.825133** | **0.918478** |
| ConvNeXt-Tiny 1.25e-6 | 0.882812 | 0.810173 | **0.898604** | 0.769614 | 0.874321 |
| InceptionNeXt Tiny 2.5e-6 | 0.816576 | 0.800199 | 0.889960 | 0.779588 | 0.889946 |

## ConvNeXt-Tiny 编码器学习率

`2.5e-6` 的五折平均 Test AUC 比 `1.25e-6` 高 2.94 个百分点，在 Fold 0、1、3、4 的 AUC 更高。`1.25e-6` 在 Fold 2 的 AUC 更高。

按各自验证集选出的阈值，在五折合计的 393 张测试切片上，`2.5e-6` 的误报和漏检分别为 15 张和 54 张，`1.25e-6` 分别为 17 张和 59 张。结果适用于这套五折划分和当前训练种子。

## InceptionNeXt Tiny 与 FastRAM V1

编码器采用 `inception_next_tiny.sail_in1k` 预训练权重，只解冻最后一个 stage，并固定 BatchNorm 统计。编码器初始 LR 直接设为 `2.5e-6`，分类头为 `2e-4`。与同学习率的 ConvNeXt-Tiny 相比，五折平均 Test AUC 低 4.13 个百分点，Fold 0 和 Fold 1 降幅最大。按各折验证集阈值，393 张测试切片中有 16 张正常切片误报、61 张肿瘤切片漏检。 [InceptionNeXt 配置记录](s123_sharpen_less_inceptionnext_tiny_encquarterlr_fastram_v1_5fold_20261205_161322/inputs/provenance.json)

FastRAM V1 为 LR 和 HR 共用的增强前像素缓存分配 8 GiB 上限。预取关闭。五折从第 2 轮起缓存命中率均为 100%，热缓存下平均 132.8 秒/轮，像素缓存峰值 7.83 GiB。 [Fold 0 性能日志](s123_sharpen_less_inceptionnext_tiny_encquarterlr_fastram_v1_5fold_20261205_161322/mil_fold_0/fold_0/perf_epochs.jsonl)

## 记录说明

两组 ConvNeXt-Tiny 的 YAML 记录基础编码器 LR `1e-5`。归档的 Python 入口在创建 AdamW 时将编码器参数组的初始 LR 分别乘以 `0.25` 和 `0.125`，并在首个优化器更新前校验学习率。分类头初始 LR 为 `2e-4`。 [1/4 LR 入口](s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737/inputs/multiscale_sharpen_less_convnext_encquarterlr_train.py) · [1/8 LR 入口](s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849/inputs/multiscale_sharpen_less_convnext_enceighthlr_train.py)

各组包含五折汇总，以及每折的配置、数据来源、训练历史、验证预测、测试指标和逐张测试预测。ConvNeXt-Tiny 两组附训练入口与模型源码快照，InceptionNeXt Tiny 附每折 FastRAM 性能日志。
