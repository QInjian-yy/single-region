# Source and checkpoint record

- Research baseline: `s123_sharpen_less_convnext_encquarterlr_hdd_5fold_20261204_094737`
- Baseline five-fold Test AUC: `0.876549 ± 0.035904`
- Official repository: <https://github.com/ai-paperwithcode/UniConvNet>
- Official source commit: `5d66e8954a9f4836856f2fb596b8e9358d87b2ad`
- Official Hugging Face model: <https://huggingface.co/ai-modelwithcode/UniConvNet>
- Checkpoint URL pinned to revision `5f40800077da51282478d81845e527f85afba007`: <https://huggingface.co/ai-modelwithcode/UniConvNet/resolve/5f40800077da51282478d81845e527f85afba007/uniconvnet_t_1k_224_ema.pth>
- Checkpoint filename: `uniconvnet_t_1k_224_ema.pth`
- Checkpoint size: `487338201` bytes
- Checkpoint SHA-256: `F99D170A33140F1AF579606FD1D04B28527BA29568CA10B49D94AE47BEF2CC2B`
- Official `UniConvNet.py` SHA-256: `295B40B9822A9861E8CF3F835BAAE4E4F666964A9D65D3526206FA487F5A0EE0`
- Missing CUDA include recovered from the pinned Git blob: `ops_dcnv3/src/cuda/dcnv3_im2col_cuda.cuh`
- `dcnv3_im2col_cuda.cuh` SHA-256: `A84313EBCAD7FFEE91E8F04BD8A287A932942FE83D38459088EE47DDE7AA025A`
- Operator source inventory: all 14 tracked, non-bytecode files under upstream `ops_dcnv3/` at the pinned commit. The upstream's four committed `__pycache__/*.pyc` artifacts are excluded.

The official Python, C++, CUDA, `.h`/`.cuh` headers, setup and test sources included here were read as raw Git blobs from the pinned upstream commit and copied without line-ending conversion or edits. `archive_uniconvnet_t_official.py` rechecks the complete tracked operator file set and regenerates `SHA256SUMS.txt`. The checkpoint hash is recorded for integrity verification, but the checkpoint itself is intentionally not part of this repository directory.

The original project training modules used by the entrypoint remain part of the existing `E2E_MetaSR_GCSAM` checkout; this archive does not duplicate or modify them.
