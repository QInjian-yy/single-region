"""Isolated Sharpen-Less encoder ablation: shared ConvNeXt-Tiny, SR disabled.

Reuse the existing ScaleProj forward, RankAttn, fusion and Sharpen-Less MIL.
Only the encoder and the two projection input widths change.
"""
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torchvision.models import convnext_tiny

from models.shared_resnet_sr import SharedClassifierHead
from .multiscale_scale_projection_train import ScaleSpecificProjectionMIL
from .multiscale_selector_rank_attention_train import SelectorRankPatchScore
from . import multiscale_rankattn_sharpen_model as sharpen

FORMAT = "c16-sharpen-less-shared-convnext-tiny-no-sr-v1"
SETTINGS = {"mix": 0.05, "temperature": 0.925}


class SharedConvNeXtTinyEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if (config["backbone"] != "convnext_tiny"
                or config["trainable"] != "last_stage"
                or config["stochastic_depth_prob"] != 0.0):
            raise ValueError("Use ConvNeXt-Tiny, last-stage tuning and no stochastic depth")
        backbone = convnext_tiny(weights=None, stochastic_depth_prob=0.0)
        if config["pretrained"]:
            state = torch.load(Path(config["weights_path"]), map_location="cpu", weights_only=True)
            backbone.load_state_dict(state, strict=True)
        self.features = backbone.features
        self.features.requires_grad_(False)
        # Last downsampling (384 -> 768), then the last three ConvNeXt blocks.
        self.features[6:].requires_grad_(True)
        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        # No 224 resize/crop; retain LR512 and HR256 and the baseline normalization.
        x = (images - self.input_mean) / self.input_std
        # The reused ScaleProj path consumes only stages[-1]; SR is disabled.
        return (self.features(x),)


class ConvNeXtSharpenLessMIL(ScaleSpecificProjectionMIL):
    def __init__(self, config):
        # Do not construct the parent ResNet18 or any SR decoder.
        nn.Module.__init__(self)
        cls, ms = config["classification"], config["multiscale"]
        if (config["lambda_sr"] != 0 or config["ema_decay"] != 0
                or cls["pooling"] != ["attention"] or cls["embedding_dim"] != 256
                or cls.get("vib", {}).get("enabled", False)
                or cls.get("region_interaction", {}).get("enabled", False)
                or cls.get("spatial_topk_k", 0) != 0
                or ms["patches_per_region"] != 4 or ms["hr_patch_size"] != 256):
            raise ValueError("Expected the unchanged SR-off K4 Sharpen-Less recipe")
        self.k, self.patch_size = ms["patches_per_region"], ms["hr_patch_size"]
        self.base = nn.Module()
        self.base.encoder = SharedConvNeXtTinyEncoder(config["shared_encoder"])
        self.base.classifier_head = SharedClassifierHead(
            input_dim=768, embedding_dim=cls["embedding_dim"],
            hidden_dim=cls["attention_hidden_dim"], topk=cls["topk"],
            region_dropout=cls["region_dropout"], attention_dropout=cls["attention_dropout"],
            projection_dropout=cls["projection_dropout"], classifier_dropout=cls["classifier_dropout"],
            pooling=cls["pooling"],
        )
        head = self.base.classifier_head
        head.hr_projection = deepcopy(head.projection)
        # Empty parameter group for the unchanged optimizer API; no SR network.
        self.base.sr = nn.Module()
        self.patch_score = SelectorRankPatchScore(nn.Linear(256, 1))
        self.fusion = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, 256, bias=False),
        )
        self.fusion_logit = nn.Parameter(torch.tensor(-1.5))
        self.encoder_settings = deepcopy(config["shared_encoder"])
        # The existing installer captures this settings dictionary in its closure.
        # Restore its registry immediately; no original model or registry stays changed.
        variant = "meanmix05_sharpen"
        previous = sharpen.VARIANTS[variant]
        try:
            sharpen.VARIANTS[variant] = dict(SETTINGS)
            sharpen.install_mil_variant(head.mil, variant)
        finally:
            sharpen.VARIANTS[variant] = previous

    def encode_multiscale(self, lr, hr, *, need_sr=False):
        if need_sr:
            raise ValueError("This isolated experiment has no SR decoder")
        return super().encode_multiscale(lr, hr, need_sr=False)

    def architecture(self):
        return {
            "type": FORMAT, "shared_encoder": "convnext_tiny",
            "shared_lr_hr_encoder": True, "shared_lr_hr_projection": False,
            "encoder_settings": self.encoder_settings,
            "encoder_output_channels": 768, "projection_input_dim": 1536,
            "embedding_dim": 256, "hr_patches_per_region": 4, "hr_patch_size": 256,
            "hr_patch_selection": "lr-lesion-top4-v1",
            "hr_attention_rank_prior": [1.5, 0.5, -0.5, -1.5],
            "rankattn_step_variant": {"name": "meanmix05_sharpen", **SETTINGS},
            "sr_enabled": False, "sr_decoder_parameters": 0,
        }
