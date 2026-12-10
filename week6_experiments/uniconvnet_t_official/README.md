# UniConvNet-T Official Encoder Ablation

This isolated Week 6 experiment starts from the historical ConvNeXt-Tiny EncQuarterLR + RankAttn + Sharpen-Less + FastRAM V1 run (`s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737`, five-fold Test AUC `0.876549 ± 0.035904`). It replaces the encoder with the authors' official UniConvNet-T and uses its own `forward_features()` readout (global mean plus pretrained LayerNorm). The LR/HR projection input changes from 1536 to 512; the existing downstream classifier path and training recipe are reused.

This folder is a source archive. It does not contain a dataset, pretrained checkpoint, model checkpoint, compiled extension, or other generated binary. The original pretrained checkpoint is tracked by its URL, size, and SHA-256 in [SOURCE_RECORD.md](SOURCE_RECORD.md), and is excluded from Git by the repository's `*.pth` ignore rule.

## Files

- `multiscale_sharpen_less_uniconvnet_model.py` and `multiscale_sharpen_less_uniconvnet_train.py`: isolated adapter and training entrypoint.
- `UniConvNet.py` and `ops_dcnv3/`: upstream model and complete Modified DCNv3 CUDA extension sources.
- `ops_dcnv3/src/cuda/dcnv3_im2col_cuda.cuh`: required CUDA include from the pinned upstream commit.
- `verify_uniconvnet_t.py`: server-side CUDA forward/backward, precision, optimizer, shape, and memory preflight.
- `archive_uniconvnet_t_official.py`: refreshes the archive from project code and byte-exact Git blobs at the pinned upstream commit; it inventories all text files instead of filtering source by extension.
- `launch_sharpen_less_uniconvnet_5fold.sh`: guarded sequential five-fold launcher.
- `UNICONVNET_T_DEPLOYMENT.md`: ordered server deployment and validation commands.
- `UNICONVNET_OFFICIAL_INSTALL.md` and `UNICONVNET_OFFICIAL_LICENSE`: upstream install notes and license.

## Parameter inventory

Counts were measured from the pinned official implementation and the local adapted model:

| Scope | Parameters |
| --- | ---: |
| Official UniConvNet-T classifier model, including unused 1000-class head | 30,325,652 |
| Encoder path used by WSI (`downsample_layers`, `stages`, official `norm`) | 29,812,652 |
| Complete WSI model | 30,341,937 |
| Trainable WSI parameters | 13,649,445 |
| Frozen WSI parameters | 16,692,492 |

The ImageNet classification head's 513,000 parameters are strictly loaded from the official checkpoint, then replaced by `Identity` because WSI inference calls `forward_features()` and does not use the class head.

## Important validation gate

The upstream CUDA implementation dispatches floating-point, double, and half types, but does not explicitly dispatch `BFloat16`. BF16 is not confirmed. The launch script runs the verifier before creating a Screen; if official DCNv3 compilation or BF16 forward/backward validation fails, stop and do not start the five-fold run. Do not modify the upstream operator to bypass this gate.

See [the deployment guide](UNICONVNET_T_DEPLOYMENT.md) for commands and validation boundaries.
