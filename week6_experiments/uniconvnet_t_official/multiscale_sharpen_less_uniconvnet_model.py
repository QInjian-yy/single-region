"""UniConvNet-T adapter for the isolated Week 6 Sharpen-Less experiment."""
from copy import deepcopy
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

os.environ["RANK_SHARPEN_NEXT"] = "sharpen_less"

from .UniConvNet import UniConvNet_T
from .multiscale_sharpen_less_convnext_model import ConvNeXtSharpenLessMIL, SETTINGS


class SharedUniConvNetTEncoder(nn.Module):
    """Thin wrapper; all feature computation/readout stays in the official model."""
    def __init__(self, config):
        super().__init__()
        self.model = UniConvNet_T(pretrained=False, drop_path_rate=0.0)
        dtype_types = {type(np.dtype(dtype)) for dtype in (np.float64, np.float32, np.int64, np.int32)}
        multiarray = np._core.multiarray if hasattr(np, "_core") else np.core.multiarray
        scalar = multiarray.scalar
        scalar_module = scalar.__module__
        # NumPy 2 moved the implementation to numpy._core, while these official
        # weights were pickled under NumPy 1's numpy.core module path.
        if scalar_module != "numpy.core.multiarray":
            scalar.__module__ = "numpy.core.multiarray"
        safe_globals = [argparse.Namespace, np.dtype, *dtype_types, scalar]
        previous_safe_globals = torch.serialization.get_safe_globals()
        torch.serialization.add_safe_globals(safe_globals)
        try:
            checkpoint = torch.load(Path(config["weights_path"]), map_location="cpu", weights_only=True)
        finally:
            scalar.__module__ = scalar_module
            torch.serialization.clear_safe_globals()
            if previous_safe_globals:
                torch.serialization.add_safe_globals(previous_safe_globals)
        state = checkpoint.get("model", checkpoint)
        expected = self.model.state_dict()
        loaded = self.model.load_state_dict(state, strict=True)
        self.load_audit = {
            "source_tensor_keys": len(state), "model_tensor_keys": len(expected),
            "missing_keys": list(loaded.missing_keys), "unexpected_keys": list(loaded.unexpected_keys),
            "official_norm_loaded": all(torch.equal(state[f"norm.{key}"], self.model.norm.state_dict()[key])
                                         for key in ("weight", "bias")),
            "unused_imagenet_head_keys": sorted(key for key in state if key.startswith("head.")),
        }
        self.model.head = nn.Identity()  # WSI uses forward_features, never the ImageNet head.
        self.model.requires_grad_(False)
        self.model.downsample_layers[3].requires_grad_(True)
        self.model.stages[3].requires_grad_(True)
        self.model.norm.requires_grad_(True)
        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        images = (images - self.input_mean) / self.input_std
        return self.model.forward_features(images)


class UniConvNetSharpenLessMIL(ConvNeXtSharpenLessMIL):
    """Reuse RankAttn/Fusion/MIL; only encoder and projection input width differ."""
    def __init__(self, config):
        # Reuse the archived constructor so its downstream modules consume the same
        # seed stream; the temporary ConvNeXt is random-initialized and immediately replaced.
        legacy_encoder = dict(config["shared_encoder"])
        legacy_encoder.update(backbone="convnext_tiny", trainable="last_stage",
                              stochastic_depth_prob=0.0, pretrained=False)
        super().__init__({**config, "shared_encoder": legacy_encoder})
        head = self.base.classifier_head
        with torch.random.fork_rng(devices=[]):
            self.base.encoder = SharedUniConvNetTEncoder(config["shared_encoder"])
            head.projection[0] = nn.LayerNorm(512)
            head.projection[1] = nn.Linear(512, 256, bias=False)
        head.hr_projection = deepcopy(head.projection)
        self.encoder_settings = deepcopy(config["shared_encoder"])

    def encode_multiscale(self, lr, hr, *, need_sr=False):
        if need_sr:
            raise ValueError("The reference experiment has SR disabled")
        if lr.shape[1:] != (3, 512, 512) or hr.shape != (lr.shape[0], 4, 3, 256, 256):
            raise ValueError("Expected native LR512 and four HR256 patches per Region")
        n = lr.shape[0]
        head, encoder = self.base.classifier_head, self.base.encoder
        # Official forward_features includes official spatial mean and final LayerNorm.
        lr_vec = encoder(lr)
        hr_vec = encoder(hr.reshape(4 * n, 3, 256, 256))
        lr_embedding = head.projection(lr_vec)
        hr_embedding = head.hr_projection(hr_vec).reshape(n, 4, 256)
        local_weights = self.patch_score(hr_embedding.float()).softmax(dim=1)
        hr_aggregate = (local_weights * hr_embedding.float()).sum(dim=1)
        residual = self.fusion(torch.cat((lr_embedding.float(), hr_aggregate), dim=1))
        fused = lr_embedding.float() + torch.sigmoid(self.fusion_logit) * residual
        return fused, None

    def architecture(self):
        data = super().architecture()
        data.update(type="c16-sharpen-less-uniconvnet-t-v1", shared_encoder="official_uniconvnet_t",
                    encoder_output_channels=512, encoder_output_dim=512, projection_input_dim=512,
                    encoder_readout="official_forward_features_global_mean_layernorm",
                    rankattn_step_variant={"name": "meanmix05_sharpen", **SETTINGS})
        return data
