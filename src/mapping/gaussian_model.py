#
# Adapted from 3D Gaussian Splatting (Copyright (C) 2023, Inria, GRAPHDECO research group) and
# 2D Gaussian Splatting. This software is free for non-commercial, research and evaluation use under the terms of
# the LICENSE.md file in this folder.
#
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

SH_C0 = 0.28209479177387814

def inverse_sigmoid(x):
    return torch.log(x / (1 - x))

def rgb2sh(rgb):
    return (rgb - 0.5) / SH_C0

@dataclass
class OptimizationParams:
    feature_lr: float = 0.0025
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    lambda_dssim: float = 0.2

class GaussianModel:
    """Planar Gaussians (2D surfels with two scales) of one mapping frame.

    The centers are not optimized directly: during mapping they are parameterized by the offset along the pixel rays
    (see Mapper.optimize), so the position parameter group has a learning rate of zero.
    """

    def __init__(self):
        self._xyz = torch.empty(0).cuda()
        self._features_dc = torch.empty(0).cuda()
        self._features_rest = torch.empty(0).cuda()
        self._scaling = torch.empty(0).cuda()
        self._rotation = torch.empty(0).cuda()
        self._opacity = torch.empty(0).cuda()
        self.optimizer = None

    def get_xyz(self):
        return self._xyz

    def get_scaling(self):
        return torch.exp(self._scaling)

    def get_rotation(self):
        return torch.nn.functional.normalize(self._rotation)

    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    def capture_dict(self) -> dict:
        return {
            "xyz": self._xyz.clone().detach().cpu(),
            "features_dc": self._features_dc.clone().detach().cpu(),
            "features_rest": self._features_rest.clone().detach().cpu(),
            "scaling": self._scaling.clone().detach().cpu(),
            "rotation": self._rotation.clone().detach().cpu(),
            "opacity": self._opacity.clone().detach().cpu(),
        }

    def restore_from_params(self, params: dict, training_args: OptimizationParams):
        self.training_setup(training_args)
        self.densification_postfix(
            params["xyz"], params["features_dc"], params["features_rest"],
            params["opacity"], params["scaling"], params["rotation"],
        )

    def training_setup(self, training_args: OptimizationParams):
        groups = [
            {"params": [self._xyz], "lr": 0.0, "name": "xyz"},
            {"params": [self._features_dc], "lr": training_args.feature_lr, "name": "f_dc"},
            {"params": [self._features_rest], "lr": training_args.feature_lr / 20.0, "name": "f_rest"},
            {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity"},
            {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling"},
            {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation"},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

    def add_points(self, points: np.ndarray, colors: np.ndarray, sq_scales: np.ndarray):
        """Add Gaussians at the given 3D points with RGB colors in [0, 1] and squared radii.
        Rotations are initialized randomly and opacities with 0.5."""
        xyz = torch.tensor(points).float().cuda()
        features = torch.zeros((xyz.shape[0], 3, 1)).float().cuda()
        features[:, :3, 0] = rgb2sh(torch.tensor(colors).float().cuda())

        sq_scales = torch.tensor(sq_scales).float().cuda().squeeze()
        scales = torch.log(torch.sqrt(sq_scales))[..., None].repeat(1, 2)
        rots = torch.rand((xyz.shape[0], 4), device="cuda")
        opacities = inverse_sigmoid(0.5 * torch.ones((xyz.shape[0], 1), dtype=torch.float, device="cuda"))

        self.densification_postfix(
            nn.Parameter(xyz.requires_grad_(True)),
            nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)),
            nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)),
            nn.Parameter(opacities.requires_grad_(True)),
            nn.Parameter(scales.requires_grad_(True)),
            nn.Parameter(rots.requires_grad_(True)),
        )
        self._features_rest.requires_grad = False  # zero-degree spherical harmonics only

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0
                )
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
            optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling,
                              new_rotation):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }
        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
