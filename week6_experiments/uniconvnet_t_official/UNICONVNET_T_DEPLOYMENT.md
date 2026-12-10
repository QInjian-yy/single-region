# UniConvNet-T deployment notes

This isolated experiment is based on `s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737` (Test AUC 0.876549). It calls the pinned upstream `UniConvNet_T` and `forward_features`; only the encoder/readout and ScaleProj input width change. The official source commit is `5d66e8954a9f4836856f2fb596b8e9358d87b2ad`.

## Checkpoint record

- Source (pinned HF revision `5f40800077da51282478d81845e527f85afba007`): <https://huggingface.co/ai-modelwithcode/UniConvNet/resolve/5f40800077da51282478d81845e527f85afba007/uniconvnet_t_1k_224_ema.pth>
- Local path: `pretrained_weights/uniconvnet_t_1k_224_ema.pth`
- File size: 487,338,201 bytes
- SHA-256: `F99D170A33140F1AF579606FD1D04B28527BA29568CA10B49D94AE47BEF2CC2B`
- The `.pth` checkpoint is intentionally excluded from Git by the existing `*.pth` ignore rule.

The locally stored `UniConvNet.py` was byte-for-byte compared to the official file at the pinned commit (SHA-256 `295B40B9822A9861E8CF3F835BAAE4E4F666964A9D65D3526206FA487F5A0EE0`). The complete upstream `ops_dcnv3` source tree and `INSTALL.md` were copied from that same commit without editing its CUDA implementation. Upstream `test.py` includes large timing benchmarks (N=512 and 100 repetitions); coordinate GPU availability before running the full script on a shared card.

## Isolated CUDA 12.1 environment (server, manual execution)

These commands do not alter `clam_latest` or the system CUDA symlink. They create a separate environment and install CUDA 12.1 Toolkit into that environment for extension compilation. The environment build has not been run from this local Windows workspace.

```bash
conda create -y -n uniconvnet_t --clone clam_latest
conda activate uniconvnet_t
conda install -y -c nvidia cuda-toolkit=12.1
```

The clone retains the server's PyTorch 2.4.1+cu121, torchvision 0.19.1+cu121 and timm 0.9.8 without changing `clam_latest`; verify those versions before compiling. If the clone does not report the expected versions, stop and resolve the environment first instead of upgrading the shared environment.

Use the existing `timm==0.9.8` only after the import smoke test below succeeds; the upstream INSTALL file names `timm==0.3.2`, while this project uses APIs tested against 0.9.8. `mmcv-full` is not imported by this encoder or the Modified DCNv3 operator source, so it is not included here.

```bash
cd /media/ub/shidang_plu/MT/py_project/yujian/double_wsi/CAMELYON16_WSI_DATA/E2E_MetaSR_GCSAM
export WSI_CODE="$PWD/E2E_MultiScale_OptIn"
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.6
export PYTHONPATH="$PWD:$WSI_CODE${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import torch, torchvision, timm
from torch.utils.cpp_extension import CUDA_HOME
print(torch.__version__, torchvision.__version__, timm.__version__)
print('torch CUDA:', torch.version.cuda, 'CUDA_HOME:', CUDA_HOME)
print('GPU:', torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())
assert torch.__version__.startswith('2.4.1') and torch.version.cuda == '12.1'
assert CUDA_HOME == __import__('os').environ['CONDA_PREFIX']
PY
```

Check available memory and disk space before compiling; do not stop other users' jobs. Compile the unmodified upstream extension in place:

```bash
cd "$WSI_CODE/ops_dcnv3"
python setup.py build install
cd "$PWD/../.."
python -c 'import DCNv3; from E2E_MultiScale_OptIn.UniConvNet import UniConvNet_T; print("DCNv3 import OK", UniConvNet_T)'
```

### DCNv3 datatype gate

The pinned CUDA source uses `AT_DISPATCH_FLOATING_TYPES_AND_HALF` in forward and backward. It does not dispatch `at::BFloat16`; BF16 compatibility is therefore **not established** and should be expected to fail at the custom op unless the runtime route keeps DCNv3 inputs in FP32/FP16. Do not alter the official kernel or replace the operator. First run the upstream unit test in a suitable GPU window:

```bash
cd "$WSI_CODE/ops_dcnv3"
python test.py
```

That upstream script is resource intensive. It tests float/double and then launches large timing loops. The encoder's BF16 end-to-end test is separate:

```bash
cd "$PWD"
python -B "$WSI_CODE/verify_uniconvnet_t.py" --device cuda:0 --precision bf16 --regions 2
```

If BF16 fails in DCNv3, stop before training. A possible math-preserving adapter is to disable autocast only around each official DCNv3 call and cast its inputs to FP32, then cast its output back to the enclosing autocast dtype. That adapter is not implemented here: it changes intermediate precision and requires output/gradient comparison plus full-wsi CUDA validation before use. Do not proceed until both FP32 and the chosen training precision pass forward/backward checks.

## Launch after validation

The launch script uses the isolated environment path `/home/ub/anaconda3/envs/uniconvnet_t/bin/python`, runs all five folds sequentially in separate Python subprocesses, and writes to a new timestamped `runs/` folder. Do not launch until the extension, strict weight load, shapes, optimizer groups and requested precision have passed `verify_uniconvnet_t.py`.

```bash
bash E2E_MultiScale_OptIn/launch_sharpen_less_uniconvnet_5fold.sh
```
