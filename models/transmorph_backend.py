"""
TransMorph registration backend using the 2D implementation from MORPH-LER.

The underlying model lives at modules/transmorph/ and is the 2D Swin-Transformer
based TransMorph. Its forward signature is:

    warped, flow = TransMorph(config)(img_A, img_B, warp_A=True)

where:
    - flow is a (B, 2, H, W) tensor of displacement in pixel units
    - img_A and img_B are (B, 1, H, W) single-channel images
    - config.img_size must match the spatial dims of the inputs

This wrapper conforms to BaseRegistrationNet:
    outputs = model(source, target)   # dict with 'warped_source' and 'deformation'
    warped  = model.warp(image, flow, mode='bilinear')
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add modules/ to the path so `import transmorph.configs` (used internally by
# transmorph.py) can resolve.
_MODULES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules")
if _MODULES_DIR not in sys.path:
    sys.path.insert(0, _MODULES_DIR)

from transmorph.transmorph import TransMorph, CONFIGS  # noqa: E402

from models.base_registration import BaseRegistrationNet
from models.spatial_transformer import warp_image


class TransMorphRegistration(BaseRegistrationNet):
    """
    TransMorph 2D registration backend.

    Args:
        img_size: (H, W) spatial size of input slices.
        config_name: which preset to use from modules/transmorph/configs.py.
            Default 'TransMorph' (15M params). Others include 'TransMorph-Small',
            'TransMorph-Tiny', 'TransMorph-Large'.

    Forward:
        Input:  source (B, 1, H, W), target (B, 1, H, W)
        Output: dict with
            'warped_source': (B, 1, H, W) source warped toward target
            'deformation':   (B, 2, H, W) pixel-space displacement field
    """

    def __init__(self, img_size=(256, 256), config_name='TransMorph'):
        super().__init__()

        if config_name not in CONFIGS:
            raise ValueError(
                f"Unknown TransMorph config '{config_name}'. "
                f"Available: {list(CONFIGS.keys())}"
            )

        # Override img_size in the config to match our input
        config = CONFIGS[config_name]
        config.img_size = tuple(img_size)
        self.img_size = tuple(img_size)

        self.net = TransMorph(config=config)

    def forward(self, source, target):
        """
        Register source to target.

        Args:
            source: (B, 1, H, W)
            target: (B, 1, H, W)

        Returns:
            dict:
                'warped_source':   (B, 1, H, W)
                'deformation':     (B, 2, H, W) pixel-space displacement field
                'flow_normalized': (B, 2, H, W) raw model output in [0,1] space
                                    (used internally by TransMorph's SpatialTransformer)
        """
        if tuple(source.shape[2:]) != self.img_size:
            raise ValueError(
                f"Input spatial size {tuple(source.shape[2:])} does not match "
                f"configured img_size {self.img_size}. Rebuild with matching img_size."
            )

        warped, flow_normalized = self.net(source, target, warp_A=True)

        # TransMorph's SpatialTransformer normalizes the identity grid by
        # max(arange(H), arange(W)) = max(H-1, W-1). The model's flow is in the
        # same scale. To obtain pixel-space displacements, multiply by that max.
        H, W = self.img_size
        scale = float(max(H - 1, W - 1))
        deformation = flow_normalized * scale

        return {
            'warped_source': warped,
            'deformation': deformation,
            'flow_normalized': flow_normalized,
        }

    def warp(self, image, deformation_field, mode='bilinear'):
        """
        Warp an image or mask by the deformation field.

        Uses our own spatial_transformer (pixel units, grid_sample) so that it
        can be applied to images at different resolutions and to label masks with
        nearest-neighbor interpolation.

        Args:
            image:             (B, C, H, W)
            deformation_field: (B, 2, H, W) in pixel units
            mode: 'bilinear' for images, 'nearest' for masks

        Returns:
            warped: (B, C, H, W)
        """
        padding_mode = 'border' if mode == 'bilinear' else 'zeros'
        return warp_image(image, deformation_field, mode=mode, padding_mode=padding_mode)
