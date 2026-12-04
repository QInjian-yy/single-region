# 第五周实验

CAMELYON16 Seed123 五折实验。此目录收录此前五折平均 Test AUC 高于 RankAttn 基线（0.841456117）的 9 组实验，另收录以 Sharpen-Less 为直接对照的两组 RAConv 消融、两组 ConvNeXt-Tiny 编码器实验和 Cov05Rank 下游分类对照，并附上新取块器的五折验证记录。

Test AUC 为五折均值 ± 样本标准差，Δ AUC 以 RankAttn 为参照。Val AUC 和各项百分比均为五折均值。分类模型每折按验证 AUC 选 checkpoint，按验证集 BACC 选分类阈值。各指标列的最高值以粗体标出，Test AUC 按均值比较。

## 五折汇总

| 实验 | 实验设置 | Test AUC | Δ AUC（百分点） | Val AUC | ACC (%) | BACC (%) | 肿瘤召回率 (%) | 特异度 (%) | 肿瘤 F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RankAttn 基线](../week4_experiments/s123_hrk4_noema_scaleproj_lrselect_rankattn_5fold_20261127_101829/summary.json) | 原注意力池化 | 0.841456 ± 0.065621 | — | 0.866235 | 74.83 | 75.33 | **78.12** | 72.54 | 71.43 |
| [sharpen_less](s123_rankattn_sharpen_less_hdd_5fold_20261130_012508/summary.json) | `mix=0.05`，`temperature=0.925` | **0.868063** ± 0.037509 | **+2.66** | 0.858785 | 79.15 | 78.52 | 75.00 | 82.04 | 74.59 |
| [meanmix05_sharpen](s123_rankattn_meanmix05_sharpen_hdd_5fold_20261129_142535/summary.json) | `mix=0.05`，`temperature=0.9` | 0.867633 ± 0.057560 | +2.62 | 0.850244 | 76.60 | 75.86 | 71.88 | 79.84 | 70.95 |
| [ScaleChannel](s123_sharpen_less_scalechannel_hdd_5fold_20261201_102006/summary.json) | Sharpen-Less + 融合前通道门控（新增 16,912 参数） | 0.860550 ± 0.054587 | +1.91 | 0.858093 | 81.93 | 80.16 | 70.62 | 89.69 | 76.12 |
| [ConvNeXt-Tiny 5e-6](s123_sharpen_less_convnext_enchalflr_hdd_5fold_20261204_005019/summary.json) | Sharpen-Less，编码器初始学习率 `5e-6` | 0.857635 ± 0.048947 | +1.62 | 0.860630 | 79.64 | 78.13 | 70.00 | 86.25 | 73.61 |
| [meanmix05](s123_rankattn_meanmix05_hdd_5fold_20261129_012213/summary.json) | `mix=0.05` | 0.857541 ± 0.036766 | +1.61 | 0.864878 | 79.39 | 77.70 | 68.75 | 86.65 | 73.12 |
| [ConvNeXt-Tiny 1e-5](s123_sharpen_less_convnext_tiny_hdd_5fold_20261203_151818/summary.json) | Sharpen-Less，编码器初始学习率 `1e-5` | 0.850691 ± 0.060550 | +0.92 | 0.867799 | **81.96** | **80.29** | 71.25 | 89.32 | **76.41** |
| [RegionMoE](s123_sharpen_less_regionmoe_hdd_5fold_20261202_095933/summary.json) | Sharpen-Less + 融合前的三专家残差模块（新增 52,272 参数） | 0.847877 ± 0.031583 | +0.64 | 0.870703 | 77.89 | 76.96 | 71.88 | 82.05 | 72.59 |
| [sharpen_more](s123_rankattn_sharpen_more_hdd_5fold_20261130_012508/summary.json) | `mix=0.05`，`temperature=0.875` | 0.846960 ± 0.069820 | +0.55 | 0.864937 | 81.69 | 79.36 | 66.88 | **91.85** | 74.69 |
| [meanmix05_ctx](s123_rankattn_meanmix05_ctx_hdd_5fold_20261129_140442/summary.json) | `mix=0.05`，`context_mix=0.05`，`cosine_temperature=0.25` | 0.844762 ± 0.039953 | +0.33 | 0.868433 | 77.11 | 75.90 | 69.38 | 82.42 | 70.94 |
| [RAConv Global](s123_sharpen_less_rac_global_hdd_5fold_20261130_192946/summary.json) | Sharpen-Less + RAConv，同 WSI 的 LR 互连 | 0.843429 ± 0.053860 | +0.20 | 0.867017 | 81.17 | 78.92 | 66.88 | 90.96 | 74.30 |
| [dynamicrank](s123_sharpen_less_dynamicrank_hdd_5fold_20261130_105328/summary.json) | Sharpen-Less + `dynamicrank`（新增 8,208 参数） | 0.843246 ± 0.029914 | +0.18 | 0.874811 | 78.89 | 77.78 | 71.88 | 83.69 | 73.24 |
| [meanmix](s123_rankattn_meanmix_hdd_5fold_20261128_133429/summary.json) | `mix=0.1` | 0.843186 ± 0.024524 | +0.17 | 0.866247 | 77.87 | 77.32 | 74.38 | 80.26 | 73.03 |
| [Cov05Rank](s123_sharpen_less_cov05rank_hdd_5fold_20261201_172818/summary.json) | Sharpen-Less + Cov05Rank 取块器生成的 HR 缓存 | 0.833028 ± 0.070599 | -0.84 | **0.879604** | 80.66 | 78.58 | 67.50 | 89.66 | 73.50 |
| [RAConv Local](s123_sharpen_less_rac_local_hdd_5fold_20261130_192946/summary.json) | Sharpen-Less + RAConv，Region 内五节点图 | 0.822017 ± 0.061686 | -1.94 | 0.871485 | 79.65 | 77.35 | 65.00 | 89.69 | 72.29 |

## 逐折 Test AUC

| 实验 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RankAttn 基线 | 0.919837 | 0.747340 | 0.861702 | 0.809176 | 0.869226 |
| sharpen_less | 0.863451 | **0.874668** | 0.898604 | 0.806516 | 0.897079 |
| meanmix05_sharpen | 0.883832 | 0.873338 | **0.935505** | 0.776263 | 0.869226 |
| ScaleChannel | **0.924932** | 0.804854 | 0.900598 | 0.805519 | 0.866848 |
| ConvNeXt-Tiny 5e-6 | 0.907269 | 0.823138 | 0.880652 | 0.790226 | 0.886889 |
| meanmix05 | 0.881793 | 0.827128 | 0.903923 | 0.815824 | 0.859035 |
| ConvNeXt-Tiny 1e-5 | 0.827446 | 0.837766 | 0.888963 | 0.770612 | **0.928668** |
| RegionMoE | 0.882473 | 0.805519 | 0.857048 | **0.825798** | 0.868546 |
| sharpen_more | 0.902174 | 0.735040 | 0.873670 | 0.824801 | 0.899117 |
| meanmix05_ctx | 0.857337 | 0.816489 | 0.907912 | 0.808511 | 0.833560 |
| RAConv Global | 0.848845 | 0.784574 | 0.914561 | 0.796543 | 0.872622 |
| dynamicrank | 0.873302 | 0.832447 | 0.844082 | 0.798870 | 0.867527 |
| meanmix | 0.841712 | 0.828125 | 0.865027 | 0.811503 | 0.869565 |
| Cov05Rank | 0.873981 | 0.782912 | 0.886968 | 0.733710 | 0.887568 |
| RAConv Local | 0.841372 | 0.737367 | 0.886968 | 0.780585 | 0.863791 |

## RAConv 消融

两组均在 Sharpen-Less（温度 0.925、MeanMix 0.05）的 LR/HR 投影后加入受 H²-MIL 启发的双层注意力，各新增 34,304 个参数。Local 在每个 Region 内连接 1 个 LR 和 4 个 HR，Global 增加同一张 WSI 内的 LR↔LR 连接。两组沿用相同的五折配置和 HR 缓存。

以 Sharpen-Less 的 0.868063 为直接对照，Local 和 Global 的五折平均 Test AUC 分别变化 -4.60 和 -2.46 个百分点。Global 在 5/5 折高于 Local，五折均值高 2.14 个百分点。按各自验证集阈值，Global 的 393 张测试切片中有 21 张误报和 53 张漏检，Sharpen-Less 的对应数量为 42 和 40。

## ScaleChannel

在 Sharpen-Less 的 LR/HR 特征融合前，用同一张 WSI 的 Region 特征均值和最大值生成通道门控。两路统计量共享一个 512→16→512 的 MLP。五折沿用 Sharpen-Less 的训练配置和 Top-4 HR 缓存。

相对 Sharpen-Less，五折平均 Test AUC 下降 0.75 个百分点。按各自验证集选出的阈值，ScaleChannel 的 ACC 为 81.93%，BACC 为 80.16%。393 张测试切片合计少误报 18 张正常切片，多漏检 7 张肿瘤切片。

## RegionMoE

在 Sharpen-Less 的 LR/HR 拼接特征进入融合层前加入 3 个独立的专家网络。每个专家选择当前切片中路由得分最高的一半 Region，数量向上取整，再将加权后的专家输出加回对应 Region 的原始特征。各折使用与 Sharpen-Less 一致的划分、训练配置和 Top-4 HR 缓存索引。

以 Sharpen-Less 为直接对照，RegionMoE 的五折平均 Test AUC 下降 2.02 个百分点，折间标准差从 0.037509 降到 0.031583。Fold 0 和 Fold 3 改善，Fold 1 的降幅最大（−6.91 个百分点）。按各自验证集选出的阈值，两版均误报 42 张正常切片，RegionMoE 多漏检 5 张肿瘤切片。

## ConvNeXt-Tiny 编码器

两组均将 Sharpen-Less 的 ResNet18 换为 ConvNeXt-Tiny。编码器初始学习率从 `1e-5` 减半到 `5e-6` 后，五折平均 Test AUC 提高 0.69 个百分点。相对 Sharpen-Less，两组分别低 1.74 和 1.04 个百分点。减半组的 YAML 记录基础学习率 `1e-5`，实际训练入口在创建优化器后将编码器参数组的学习率减半，分类头初始学习率保持 `2e-4`。

## Cov05Rank 取块器与下游分类

取块器根据 LR 图像为每个 Region 的 32×32 个候选位置打分，再从原生 HR 区域裁出得分最高的 4 个 256×256 patch。训练时，病灶覆盖率达到 5% 的候选块为正样本，零覆盖为负样本，中间的部分覆盖块忽略。损失由掩码 BCE 和权重为 0.1 的困难负样本排序损失组成。[取块器源码](../E2E_MultiScale_OptIn/lr_lesion_selector_cov05_rank.py) · [五折启动脚本](../E2E_MultiScale_OptIn/launch_selector_cov05_rank_5fold.sh)

取块指标来自各折训练部分内单独划出的验证组。Hit@4 按 Region 计，四块中至少一块达到相应覆盖条件即记为命中。下表为五折均值。[取块器五折汇总](s123_selector_cov05_rank_hdd_5fold_20261201_100431/summary.json)

| 验证指标 | 原取块器 | Cov05Rank | 变化（百分点） |
| --- | ---: | ---: | ---: |
| Hit@4，任意病灶重叠 | 76.01% | 77.93% | +1.92 |
| Hit@4，覆盖率 ≥ 5% | 75.08% | 75.53% | +0.44 |
| Hit@4，覆盖率 ≥ 10% | 75.66% | 76.09% | +0.43 |
| 病灶 Region 的 Top-4 平均覆盖率 | 61.43% | 61.66% | +0.23 |

下游分类沿用 Sharpen-Less 的五折划分、训练配置和池化设置，改用 Cov05Rank 生成的逐折 HR 缓存。五折平均 Test AUC 从 0.868063 降至 0.833028（-3.50 个百分点），降幅主要来自 Fold 1 和 Fold 3。按各自验证集选出的阈值，393 张测试切片中的误报由 42 张降至 24 张，漏检由 40 张增至 52 张。[下游分类五折汇总](s123_sharpen_less_cov05rank_hdd_5fold_20261201_172818/summary.json)

## 参考文献与实验版本

下表中的实验以 Sharpen-Less 为直接对照，将参考文献中的模块思路或编码器适配到 CAMELYON16 Seed123 五折流程中。四篇论文的 PDF 收录在 [references](references/)。

| 参考文献 | 对应实验版本 | 实际改动 |
| --- | --- | --- |
| [H²-MIL（AAAI 2022）](references/H2-MIL_AAAI_2022.pdf) | [RAConv Local](s123_sharpen_less_rac_local_hdd_5fold_20261130_192946/summary.json)、[RAConv Global](s123_sharpen_less_rac_global_hdd_5fold_20261130_192946/summary.json) | 适配分辨率感知注意力卷积（RAConv）。Local 在同一 Region 内连接 LR 和 HR 节点，Global 再连接同一 WSI 内不同 Region 的 LR 节点。 |
| [CAMIL（Bioinformatics 2025）](references/CAMIL_Bioinformatics_2025.pdf) | [ScaleChannel](s123_sharpen_less_scalechannel_hdd_5fold_20261201_102006/summary.json) | 借鉴 MCAB 的通道注意力思路，用同一张切片内 Region 特征的均值和最大值生成 LR/HR 融合前的通道门控。 |
| [PAMoE（CVPR 2025）](references/PAMoE_CVPR_2025.pdf) | [RegionMoE](s123_sharpen_less_regionmoe_hdd_5fold_20261202_095933/summary.json) | 借鉴专家选择路由。三个专家各自选取得分最高的一半 Region，将加权输出加回原特征。 |
| [ConvNeXt（CVPR 2022）](references/ConvNeXt_CVPR_2022.pdf) | [ConvNeXt-Tiny 1e-5](s123_sharpen_less_convnext_tiny_hdd_5fold_20261203_151818/summary.json)、[ConvNeXt-Tiny 5e-6](s123_sharpen_less_convnext_enchalflr_hdd_5fold_20261204_005019/summary.json) | 用第一代 ConvNeXt-Tiny 替换 ResNet18 编码器，比较两种编码器初始学习率。 |

## 记录说明

`dynamicrank` 的直接对照是 Sharpen-Less。五折平均 Test AUC 为 0.843246，相对直接对照 0.868063 的变化为 -2.48 个百分点。

本周各实验读取机械盘上的原始 LR 图像。RankAttn 基线的 LR 图像来自 SSD 镜像。各折划分和 WSI 标签与对应基线记录一致。Cov05Rank 下游分类使用新取块器生成的 Top-4 HR 缓存。

`rankattn_step.json` 记录各折的池化设置与 HR 缓存索引哈希。`data_provenance.json` 记录实际缓存路径与数据来源。`run_info.json` 中的取块方法字段沿用了旧名称。
