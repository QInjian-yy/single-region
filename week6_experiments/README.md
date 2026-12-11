# 第六周实验

CAMELYON16 Seed123 五折实验。本周归档九组已完成的 Sharpen-Less 实验，包含两组 ImageNet ConvNeXt-Tiny 学习率对照、一组 InceptionNeXt Tiny 骨干实验、一组 DINOv3 Mean+Std 实验、两组跨尺度残差注意力消融，以及三组官方特征读出实验；另附一项尚未启动的 UniConvNet-T 官方编码器替换实验源码。九组已完成实验使用相同的划分、WSI 标签、HDD 原始 LR 图像和 Top-4 HR 取块缓存。训练种子为 `1`，SR 关闭。

Test AUC 为五折均值 ± 样本标准差。Val AUC 和各项百分比均为五折均值，肿瘤 F1 按肿瘤正类计算。每折按验证 AUC 选 checkpoint，按验证集 BACC 选分类阈值。各列最高值以粗体标出，Test AUC 按均值比较。

## 五折汇总

| 实验 | 实验设置 | Test AUC | Val AUC | ACC (%) | BACC (%) | 肿瘤召回率 (%) | 特异度 (%) | 肿瘤 F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ConvNeXt-Tiny 2.5e-6](s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737/summary.json) | 编码器 1/4 LR | **0.876549** ± 0.035904 | 0.861082 | 82.44 | 79.91 | 66.25 | **93.56** | 75.44 |
| [ConvNeXt-Tiny 1.25e-6](s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849/summary.json) | 编码器 1/8 LR | 0.847105 ± 0.054856 | 0.863195 | 80.66 | 77.92 | 63.12 | 92.72 | 72.50 |
| [InceptionNeXt Tiny 2.5e-6](s123_sharpen_less_inceptionnext_tiny_encquarterlr_fastram_v1_5fold_20261205_161322/summary.json) | 更换骨干，FastRAM V1 | 0.835254 ± 0.051624 | 0.846931 | 80.40 | 77.48 | 61.88 | 93.09 | 71.83 |
| [DINOv3 · Mean+Std（1e-5）](s123_dinov3_encoderlr1e5_v1_5fold_20261207_211605/summary.json) | 编码器 LR `1e-5`，末层空间均值＋标准差，LR/HR 各 `1536→256`，FastRAM V1 | 0.613386 ± 0.066440 | 0.662845 | 59.26 | 57.61 | 48.75 | 66.48 | 47.68 |
| [跨尺度 A](s123_convnext_crossscale_a_v1_5fold_20261208_104731/summary.json) | 跨尺度残差注意力，FastRAM V1 | 0.864389 ± 0.049702 | 0.849445 | 82.71 | 80.73 | **70.00** | 91.45 | 76.70 |
| [跨尺度 B](s123_convnext_crossscale_b_v1_5fold_20261208_104731/summary.json) | 跨尺度残差注意力 + LR 逐通道门控，FastRAM V1 | 0.871251 ± 0.047757 | 0.850788 | **83.21** | **81.03** | 69.38 | 92.69 | 76.46 |
| [官方读出 A · ImageNet](s123_convnext_official_readout_a_v1_5fold_20261209_152310/summary.json) | ImageNet 权重，官方 GAP + 预训练末端 LayerNorm，768→256 投影，FastRAM V1 | 0.863928 ± 0.047703 | **0.866293** | 82.47 | 80.52 | **70.00** | 91.05 | **76.80** |
| [DINOv3 · 官方读出 B（2.5e-6）](s123_convnext_official_readout_b_v1_5fold_20261209_152310/summary.json) | 编码器 LR `2.5e-6`，官方 GAP＋预训练末端 LayerNorm，LR/HR 各 `768→256`，FastRAM V1 | 0.770185 ± 0.099609 | 0.781506 | 71.98 | 70.02 | 59.38 | 80.67 | 61.97 |
| [官方读出 C · EUPE](s123_convnext_official_readout_c_v1_5fold_20261209_152310/summary.json) | EUPE-ConvNeXt-T 权重，官方全局读出，768→256 投影，FastRAM V1 | 0.773647 ± 0.089894 | 0.806830 | 73.78 | 72.29 | 64.38 | 80.21 | 66.63 |

## 逐折 Test AUC

| 实验 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt-Tiny 2.5e-6 | **0.898777** | 0.860705 | 0.879654 | **0.825133** | 0.918478 |
| ConvNeXt-Tiny 1.25e-6 | 0.882812 | 0.810173 | 0.898604 | 0.769614 | 0.874321 |
| InceptionNeXt Tiny 2.5e-6 | 0.816576 | 0.800199 | 0.889960 | 0.779588 | 0.889946 |
| DINOv3 · Mean+Std（1e-5） | 0.615149 | 0.616689 | 0.702460 | 0.617686 | 0.514946 |
| 跨尺度 A | 0.859375 | **0.886968** | 0.880652 | 0.782247 | 0.912704 |
| 跨尺度 B | 0.881454 | 0.879654 | 0.876662 | 0.793551 | **0.924932** |
| 官方读出 A · ImageNet | 0.861413 | 0.854388 | **0.916223** | 0.791556 | 0.896060 |
| DINOv3 · 官方读出 B（2.5e-6） | 0.797215 | 0.787234 | 0.893949 | 0.754322 | 0.618207 |
| 官方读出 C · EUPE | 0.825408 | 0.777261 | 0.893285 | 0.687500 | 0.684783 |

## ConvNeXt-Tiny 编码器学习率

`2.5e-6` 的五折平均 Test AUC 比 `1.25e-6` 高 2.94 个百分点，在 Fold 0、1、3、4 的 AUC 更高。`1.25e-6` 在 Fold 2 的 AUC 更高。

按各自验证集选出的阈值，在五折合计的 393 张测试切片上，`2.5e-6` 的误报和漏检分别为 15 张和 54 张，`1.25e-6` 分别为 17 张和 59 张。结果适用于这套五折划分和当前训练种子。

## InceptionNeXt Tiny 与 FastRAM V1

编码器采用 `inception_next_tiny.sail_in1k` 预训练权重，只解冻最后一个 stage，并固定 BatchNorm 统计。编码器初始 LR 直接设为 `2.5e-6`，分类头为 `2e-4`。与同学习率的 ConvNeXt-Tiny 相比，五折平均 Test AUC 低 4.13 个百分点，Fold 0 和 Fold 1 降幅最大。按各折验证集阈值，393 张测试切片中有 16 张正常切片误报、61 张肿瘤切片漏检。 [InceptionNeXt 配置记录](s123_sharpen_less_inceptionnext_tiny_encquarterlr_fastram_v1_5fold_20261205_161322/inputs/provenance.json)

FastRAM V1 为 LR 和 HR 共用的增强前像素缓存分配 8 GiB 上限。预取关闭。五折从第 2 轮起缓存命中率均为 100%，热缓存下平均 132.8 秒/轮，像素缓存峰值 7.83 GiB。 [Fold 0 性能日志](s123_sharpen_less_inceptionnext_tiny_encquarterlr_fastram_v1_5fold_20261205_161322/mil_fold_0/fold_0/perf_epochs.jsonl)

## 两组 DINOv3 ConvNeXt-Tiny 的区别

两组使用同一份 `convnext_tiny.dinov3_lvd1689m` 预训练骨干特征权重，归档 SHA-256 一致。对应折共用 Seed123 划分和 Top-4 HR 缓存。分类头初始 LR 均为 `2e-4`，均使用 FastRAM V1 的 8 GiB 像素缓存，预取关闭。

- **Mean+Std 版（编码器 LR `1e-5`）**沿用 torchvision 骨干输出的末层特征图。对 768 个通道分别计算空间均值与标准差，拼接成 1536 维向量。LR 和 HR 各自用 `1536→256` 的投影。 [Mean+Std 版配置与权重来源](s123_dinov3_encoderlr1e5_v1_5fold_20261207_211605/inputs/provenance.json)
- **官方读出 B（编码器 LR `2.5e-6`）**调用 DINOv3 原生 `forward_features()`。末层特征经过全局平均池化（GAP）和预训练的末端 LayerNorm，得到 768 维向量。末端 LayerNorm 参与微调，LR 和 HR 各自用 `768→256` 的投影。 [B 组配置与权重来源](s123_convnext_official_readout_b_v1_5fold_20261209_152310/inputs/provenance.json)

官方读出 B 的五折平均 Test AUC 较 Mean+Std 版高 15.68 个百分点。两次运行同时改变了特征读出、投影输入维度和编码器初始 LR，单项改动的效果需要用独立消融测量。

### Mean+Std 版与 ImageNet 的对照

Mean+Std 版五折均完成验证选模和测试。逐张重算验证和测试 AUC 与归档一致。它与 ImageNet `2.5e-6` 组的对应验证和测试切片、标签、Region 数量、数据来源记录以及各折 HR Top-4 缓存一致。相对 ImageNet `2.5e-6`，五折验证 AUC 与测试 AUC 均逐折下降，均值分别低 19.82 和 26.32 个百分点。Fold 4 的 Test AUC 下降最多，从 0.918478 降到 0.514946。AUC 衡量连续预测分数的排序，下降反映这组配置对正常和肿瘤切片的区分变弱。

在各折验证集选出的阈值下，合计 393 张测试切片的误报由 15 张增到 78 张，漏检由 54 张增到 82 张。Fold 3 的阈值为 0.9155，漏检了 25/32 张肿瘤切片，敏感度为 21.88%。这说明不同折的阈值下错误分布也有明显差异。 [Fold 3 测试预测](s123_dinov3_encoderlr1e5_v1_5fold_20261207_211605/mil_fold_3/fold_3/test_predictions.csv)

与 ImageNet `2.5e-6` 相比，Mean+Std 版改变了预训练权重和编码器初始 LR。归档结论适用于 DINOv3 与 `1e-5` 的组合。两项变化各自的影响，以及 DINOv3 对现有冻结范围和特征读出的适配性，仍需独立对照验证。

## 跨尺度残差注意力 A/B

两组以 ImageNet ConvNeXt-Tiny `2.5e-6` 为直接对照。A 用 Region 的 LR 特征查询同一 Region 的四个聚合前 HR 特征，经过单头 64 维注意力及零初始化的输出投影，将残差加到原 Fusion 输出上。B 在注意力输出与输出投影之间加入由 LR 特征生成的逐通道 sigmoid 门控，借鉴论文的 G1 门控。A、B 分别新增 65,536 和 81,920 个参数，沿用 RankAttn、Fusion、Sharpen-Less 及原训练配方。两组均使用 LR/HR 共享 8 GiB 的 FastRAM V1，预取关闭。 [A 运行配置](s123_convnext_crossscale_a_v1_5fold_20261208_104731/inputs/provenance.json) · [B 运行配置](s123_convnext_crossscale_b_v1_5fold_20261208_104731/inputs/provenance.json) · [Gated Attention 论文](https://arxiv.org/abs/2505.06708)

A、B 的验证和测试预测重算 AUC 均与归档一致，相应各折的切片、标签、Region 数量和 Top-4 HR 缓存与基线一致。B 的五折平均 Test AUC 比 A 高 0.69 个百分点，在 Fold 0、3、4 更高。相对基线，A、B 的五折平均 Test AUC 分别低 1.22 和 0.53 个百分点。结果对应同一划分及训练种子。

按各折验证集选出的阈值，在合计 393 张测试切片上，A 有 20 张误报和 48 张漏检，B 有 17 张误报和 49 张漏检，基线有 15 张误报和 54 张漏检。逐轮日志记录注意力熵、HR 权重、残差强度与梯度范数，B 还记录门控分布。 [A Fold 0 诊断](s123_convnext_crossscale_a_v1_5fold_20261208_104731/mil_fold_0/fold_0/cross_attention_epochs.jsonl) · [B Fold 0 诊断](s123_convnext_crossscale_b_v1_5fold_20261208_104731/mil_fold_0/fold_0/cross_attention_epochs.jsonl)

## 官方特征读出 A/B/C

三组沿用历史最佳 ConvNeXt-Tiny + RankAttn + Sharpen-Less + FastRAM V1 下游训练配置，使用相同的 Seed123 划分、输入归一化、冻结范围、Encoder LR `2.5e-6`、Head LR `2e-4` 和 8 GiB 像素缓存。它们将原有末层 Mean + Std 池化（1536维）改为各自官方全局特征读出（GAP/末端 LayerNorm，768维），并把 LR、HR 独立投影调整为 `768→256`。SR 关闭，预取关闭。A 使用 torchvision ImageNet `IMAGENET1K_V1` 权重；B 使用 DINOv3 ConvNeXt-Tiny LVD-1689M 权重和对应官方末端归一化。 C 使用 `EUPE-ConvNeXt-T` 权重及官方 `forward_features()` 的 `x_norm_clstoken` 输出。

ImageNet A 的五折 Test AUC 为 `0.863928 ± 0.047703`，比历史最佳 `0.876549 ± 0.035904` 低 1.26 个百分点；Val AUC 均值为 `0.866293`，高于历史最佳的 `0.861082`。ACC 基本持平（82.47% 对 82.44%），BACC 为 80.52% 对 79.91%，肿瘤召回率为 70.00% 对 66.25%，特异度为 91.05% 对 93.56%。因此硬分类指标略有改善，但连续分数排序能力未提升。A 与历史最佳同时改变了池化、末端归一化和投影输入维度，不能把差异归因于某一个单独因素。

DINOv3 官方读出 B（编码器 LR `2.5e-6`）的五折 Test AUC 为 `0.770185 ± 0.099609`，比 ImageNet A 低 9.37 个百分点、比历史最佳低 10.64 个百分点；五折 Val AUC 均值为 `0.781506`。B 的 Test AUC 在 Fold 2 达到 `0.893949`，Fold 4 为 `0.618207`，折间波动较大。A 与 B 使用相同的官方读出和训练配方，主要差别是预训练权重来源，因此这组对照显示 DINOv3 初始化在当前设置下没有取得更好的五折结果；它不能单独解释 DINOv3 与不同归一化、微调策略的交互影响。

EUPE C 的五折 Test AUC 为 `0.773647 ± 0.089894`，比 DINOv3 B 高 0.35 个百分点，比 ImageNet A 低 9.03 个百分点。C 在 Fold 2 的 Test AUC 最高，为 `0.893285`。按各折验证集选出的阈值，393 张测试切片中有 46 张正常切片误报、57 张肿瘤切片漏检。 [C 配置与来源](s123_convnext_official_readout_c_v1_5fold_20261209_152310/inputs/provenance.json)

三组对应折的验证和测试切片、标签、Region 数量及 Top-4 HR 缓存一致。完整的 Val/Test 指标、逐张预测、训练历史、配置、数据来源和 FastRAM 性能记录保存在各自目录；模型 `.pth` 权重未上传。 [A 配置与来源](s123_convnext_official_readout_a_v1_5fold_20261209_152310/inputs/provenance.json) · [B 配置与来源](s123_convnext_official_readout_b_v1_5fold_20261209_152310/inputs/provenance.json)

## 记录说明

两组 ImageNet ConvNeXt-Tiny 学习率对照的 YAML 记录基础编码器 LR `1e-5`。归档的 Python 入口在创建 AdamW 时将编码器参数组的初始 LR 分别乘以 `0.25` 和 `0.125`，并在首个优化器更新前校验学习率。分类头初始 LR 为 `2e-4`。 [1/4 LR 入口](s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737/inputs/multiscale_sharpen_less_convnext_encquarterlr_train.py) · [1/8 LR 入口](s123_sharpen_less_convnext_enceighthlr_hdd_5fold_20261204_195849/inputs/multiscale_sharpen_less_convnext_enceighthlr_train.py)

各组包含五折汇总，以及每折的配置、数据来源、训练历史、验证预测、测试指标和逐张测试预测。两组学习率对照附训练入口与模型源码快照。InceptionNeXt Tiny、DINOv3 ConvNeXt-Tiny 、跨尺度 A/B 和官方特征读出 A/B/C 附每折 FastRAM 性能日志。

## UniConvNet-T 官方 Encoder（代码已归档，尚未训练）

新增 [UniConvNet-T 独立实验源码](uniconvnet_t_official/)，以五折 Test AUC `0.876549 ± 0.035904` 的历史最佳版本为基础，调用作者官方 UniConvNet-T、官方 `forward_features()`、Global Mean 和 LayerNorm；仅替换 Encoder/Readout，并将 LR/HR ScaleProj 输入改为 `512→256`。包含完整 Modified DCNv3 源码、许可证、权重来源与 SHA-256、验证脚本和服务器部署说明。**目前没有训练指标**；须先在服务器编译官方 CUDA 算子并通过 BF16 前向/反向和最大 WSI Bag 显存验证。预训练权重、数据和 checkpoint 均未归档。
