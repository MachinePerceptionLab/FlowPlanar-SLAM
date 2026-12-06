from typing import Optional

import torch
from torch.multiprocessing import Value
import lietorch
import droid_backends

from .droid_net import cvx_upsample
from .geom import projective_ops as pops

class DepthVideo:
    """Shared buffers of the key frames: timestamps, images, poses (w2c), disparities, features and confidences.

    All buffers live in shared memory, so that the tracking, backend, regular frame and mapping processes see the same map.
    Disparities are optimized at 1/8 resolution and upsampled to the image resolution after each update.
    """

    TENSORS = [
        "timestamp", "mapping_dirty", "images", "intrinsics", "poses", "disps", "disps_up", "disps_sens",
        "disps_clean", "confidence", "confidence_up", "fmaps", "nets", "inps",
    ]

    def __init__(self, cfg):
        self.cfg = cfg
        self.ready = Value("i", 0)
        self.counter = Value("i", 0)

        self.ht = ht = cfg.data.cam.H_out
        self.wd = wd = cfg.data.cam.W_out
        self.device = device = cfg.device
        self.scale_factor = s = 8
        self.model_id = 0  # pinhole camera
        buffer = cfg.tracking.buffer

        self.timestamp = torch.zeros(buffer, device=device, dtype=torch.float).share_memory_()
        # Frames whose disparities changed since the last map filtering
        self.mapping_dirty = torch.zeros(buffer, device=device, dtype=torch.bool).share_memory_()
        # Images are stored as uint8 to save memory
        self.images = torch.zeros(buffer, 3, ht, wd, device=device, dtype=torch.uint8).share_memory_()
        self.intrinsics = torch.zeros(buffer, 4, device=device, dtype=torch.float).share_memory_()
        self.poses = torch.zeros(buffer, 7, device=device, dtype=torch.float).share_memory_()  # w2c [t, q]
        self.poses[:] = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float, device=device)

        self.disps = torch.ones(buffer, ht // s, wd // s, device=device, dtype=torch.float).share_memory_()
        self.disps_up = torch.zeros(buffer, ht, wd, device=device, dtype=torch.float).share_memory_()
        # No depth sensor in the monocular setting: the prior disparities of the BA kernel stay zero
        self.disps_sens = torch.zeros(buffer, ht // s, wd // s, device=device, dtype=torch.float).share_memory_()
        # Disparities after the multi-view consistency filter, used for mapping
        self.disps_clean = torch.zeros(buffer, ht, wd, device=device, dtype=torch.float).share_memory_()
        # Confidence of the flow prior reduced over the edges of each frame
        self.confidence = torch.zeros(buffer, ht // s, wd // s, device=device, dtype=torch.float)
        self.confidence_up = torch.zeros(buffer, ht, wd, device=device, dtype=torch.float).share_memory_()

        self.fmaps = torch.zeros(buffer, 1, 128, ht // s, wd // s, dtype=torch.half, device=device).share_memory_()
        self.nets = torch.zeros(buffer, 128, ht // s, wd // s, dtype=torch.half, device=device).share_memory_()
        self.inps = torch.zeros(buffer, 128, ht // s, wd // s, dtype=torch.half, device=device).share_memory_()

    def get_lock(self):
        return self.counter.get_lock()

    def __deepcopy__(self, memo):
        new_instance = self.__class__(self.cfg)
        new_instance.ready = Value("i", self.ready.value)
        new_instance.counter = Value("i", self.counter.value)
        for attr in self.TENSORS:
            setattr(new_instance, attr, getattr(self, attr).clone().share_memory_())
        return new_instance

    def __item_setter(self, index, item):
        """item = (timestamp, image, pose, disp, intrinsic, fmap, net, inp); None entries are left untouched."""
        if isinstance(index, int) and index >= self.counter.value:
            self.counter.value = index + 1
        elif isinstance(index, torch.Tensor) and index.max().item() > self.counter.value:
            self.counter.value = index.max().item() + 1

        timestamp, image, pose, disp, intrinsic, fmap, net, inp = item
        self.timestamp[index] = timestamp
        self.images[index] = image
        if pose is not None:
            self.poses[index] = pose
        if disp is not None:
            self.disps[index] = disp
        if intrinsic is not None:
            # We optimize at 1/8 resolution, so intrinsics are stored at that scale
            self.intrinsics[index] = intrinsic / self.scale_factor
        if fmap is not None:
            self.fmaps[index] = fmap
        if net is not None:
            self.nets[index] = net
        if inp is not None:
            self.inps[index] = inp

    def __setitem__(self, index, item):
        with self.get_lock():
            self.__item_setter(index, item)

    def append(self, *item):
        with self.get_lock():
            self.__item_setter(self.counter.value, item)

    def remove(self, index) -> None:
        """Reset the given buffer entries, e.g. the slack buffer used to optimize regular frames."""
        self.timestamp[index] = 0.0
        self.images[index] = 0
        self.intrinsics[index] = 0.0
        self.poses[index] = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float, device=self.device)
        self.disps[index] = 1.0
        self.disps_up[index] = 0.0
        self.fmaps[index] = 0.0
        self.nets[index] = 0.0
        self.inps[index] = 0.0

    @staticmethod
    def pad_indices(indices: torch.Tensor, radius: int = 3) -> torch.Tensor:
        """Extend a set of frame indices by their neighbors within a radius (for the multi-view consistency check)."""
        last_frame = indices.max().item()
        padded = [
            torch.arange(max(0, ix - radius), min(last_frame + 1, ix + radius + 1), device=indices.device)
            for ix in indices
        ]
        return torch.unique(torch.cat(padded))

    def filter_map(
        self,
        idx: Optional[torch.Tensor] = None,
        radius: int = 2,
        mv_count_th: int = 2,
        bin_th: float = 0.1,
        min_disp_th: float = 0.01,
        hard_disp_th: float = 1e-3,
        conf_th: float = 0.1,
        multiview: bool = True,
        uncertainty: bool = True,
    ) -> None:
        """Filter the upsampled disparities by multi-view consistency (and optionally confidence) into disps_clean.

        min_disp_th is relative to the mean disparity of a frame, hard_disp_th is absolute (rejects depth > 1000).
        """
        with self.get_lock():
            if idx is None:
                (dirty_index,) = torch.where(self.mapping_dirty.clone())
            else:
                dirty_index = idx
            if len(dirty_index) == 0:
                return

            dirty_index = self.pad_indices(dirty_index, radius=radius)
            disps = torch.index_select(self.disps_up, 0, dirty_index).clone()
            intrinsics = self.intrinsics[0] * self.scale_factor
            if uncertainty:
                conf = torch.index_select(self.confidence_up, 0, dirty_index).clone()

        mask = torch.ones_like(disps, dtype=torch.bool)
        if multiview:
            thresh = bin_th * torch.ones_like(disps.mean(dim=[1, 2]))
            count = droid_backends.depth_filter(self.poses, self.disps_up, intrinsics, dirty_index, thresh)
            mask = mask & (count >= mv_count_th)
        if uncertainty:
            mask = mask & (conf > conf_th)

        inliers = torch.logical_and(disps > min_disp_th * disps.mean(dim=[1, 2], keepdim=True), disps > hard_disp_th)
        mask = mask & inliers
        disps[~mask] = 0.0
        self.disps_clean[dirty_index] = disps

    def get_depths(self, index: int):
        """Estimated depth map and the filtered depth map of a frame at image resolution (0 = invalid)."""
        with self.get_lock():
            est_disp = self.disps_up[index].clone()
            est_disp_clean = self.disps_clean[index].clone()
        est_depth = torch.where(est_disp > 0, 1.0 / est_disp, est_disp)
        est_depth_clean = torch.where(est_disp_clean > 0, 1.0 / est_disp_clean, est_disp_clean)
        return est_depth, est_depth_clean

    @staticmethod
    def format_indices(ii, jj, device="cuda"):
        """to device, long, {-1}"""
        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii)
        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj)
        ii = ii.to(device=device, dtype=torch.long).reshape(-1)
        jj = jj.to(device=device, dtype=torch.long).reshape(-1)
        return ii, jj

    def upsample(self, ix, mask):
        disps_up = cvx_upsample(self.disps[ix].unsqueeze(dim=-1), mask)  # [b, h, w, 1]
        self.disps_up[ix] = disps_up.squeeze()
        confidence_up = cvx_upsample(self.confidence[ix].unsqueeze(-1), mask)  # [b, h, w, 1]
        self.confidence_up[ix] = confidence_up.squeeze()

    def reproject(self, ii, jj):
        """project points from ii -> jj"""
        ii, jj = DepthVideo.format_indices(ii, jj, self.device)
        Gs = lietorch.SE3(self.poses[None, ...])
        coords, valid_mask = pops.projective_transform(Gs, self.disps[None, ...], self.intrinsics[None, ...], ii, jj)
        return coords, valid_mask

    @staticmethod
    def reduce_confidence(weights: torch.Tensor, ii: torch.Tensor):
        """Average the confidence maps of all edges that start at the same frame.

        weights: [num_edges, 2, ht // 8, wd // 8] confidences of the x- and y-components of the flow.
        """
        frames = ii.unique()
        reduced = [weights[frame == ii].mean(dim=0) for frame in frames]
        return torch.stack(reduced), frames

    def distance(self, ii=None, jj=None, beta=0.3, bidirectional=True):
        """frame distance metric, where distance = sqrt((u(ii) - u(jj->ii))^2 + (v(ii) - v(jj->ii))^2)"""
        return_matrix = False
        with self.get_lock():
            N = self.counter.value

        if ii is None:
            return_matrix = True
            ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")

        ii, jj = DepthVideo.format_indices(ii, jj)

        if bidirectional:
            poses = self.poses[: self.counter.value].clone()
            d1 = droid_backends.frame_distance(poses, self.disps, self.intrinsics[0], ii, jj, beta, self.model_id)
            d2 = droid_backends.frame_distance(poses, self.disps, self.intrinsics[0], jj, ii, beta, self.model_id)
            d = 0.5 * (d1 + d2)
        else:
            d = droid_backends.frame_distance(self.poses, self.disps, self.intrinsics[0], ii, jj, beta, self.model_id)

        if return_matrix:
            return d.reshape(N, N)
        return d

    def ba(self, target, weight, eta, ii, jj, t0=1, t1=None, iters=2, lm=1e-4, ep=0.1, motion_only=False):
        """Dense bundle adjustment (Eq. 2) with the CUDA kernel. Used by the frontend, backend and regular frame thread."""
        with self.get_lock():
            confidence, idx = self.reduce_confidence(weight, ii)
            self.confidence[idx] = torch.norm(confidence, dim=1)

            if t1 is None:
                t1 = max(ii.max().item(), jj.max().item()) + 1

            droid_backends.ba(
                self.poses,
                self.disps,
                self.intrinsics[0],
                self.disps_sens,
                target,
                weight,
                eta,
                ii,
                jj,
                t0,
                t1,
                iters,
                self.model_id,
                lm,
                ep,
                motion_only,
                False,  # do not optimize intrinsics
            )
            self.disps.clamp_(min=1e-3)
            self.mapping_dirty[t0:t1] = True
