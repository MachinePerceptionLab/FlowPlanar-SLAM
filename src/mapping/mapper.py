"""Per-frame planar Gaussian mapping.

Every mapping frame V_i gets its own set of Gaussians G_i: one planar Gaussian per pixel with valid depth, placed on
the pixel ray. G_i is optimized with the frame itself and its neighbors N(V_i) = {V_(i-1), V_(i-2)} (Eq. 3), where the
Gaussian centers can only move along the rays through a per-Gaussian offset beta.
"""
import cv2
import numpy as np
import torch
import torchvision

from .gaussian_model import GaussianModel, OptimizationParams
from .losses import l1_loss, ssim
from .render import get_render_settings, render_gaussian_model
from .utils import calc_psnr, compute_opt_views_distribution, create_point_cloud, np2torch

class Mapper:
    def __init__(self, cfg: dict, stream, intrinsics: np.ndarray, est_c2ws, est_depths, est_depths_clean):
        """
        cfg: the mapping config (configs/mapping/*.yaml)
        stream: the input image stream (src/datasets.py)
        intrinsics: 3x3 camera matrix at the output resolution
        est_c2ws, est_depths, est_depths_clean: estimated 4x4 c2w poses, depth maps and filtered depth maps of all
            frames, filled online by the regular frame tracking
        """
        self.stream = stream
        self.K = intrinsics
        self.height, self.width = stream.H_out, stream.W_out
        self.est_c2ws = est_c2ws
        self.est_depths = est_depths
        self.est_depths_clean = est_depths_clean

        self.iterations = cfg["iterations"]
        self.current_view_frac = cfg.get("current_view_frac", 0.4)
        self.num_neighbors = cfg.get("num_neighbors", 2)
        self.inpainted_depth_weight = cfg.get("inpainted_depth_weight", 0.2)
        self.opt = OptimizationParams(scaling_lr=cfg.get("scaling_lr", 0.005))

    def make_view(self, frame_id: int) -> dict:
        """Supervision of one frame: RGB, filtered depth, inpainted depth and camera."""
        color = self.stream[frame_id][1][0].permute(1, 2, 0).numpy()  # [H, W, 3] uint8 RGB
        depth = self.est_depths[frame_id]
        depth_inpainted = cv2.inpaint(depth, (depth == 0).astype(np.uint8), 3, cv2.INPAINT_NS)
        c2w = np.asarray(self.est_c2ws[frame_id])
        w2c = np.linalg.inv(c2w)
        return {
            "rgb": color,
            "c2w": c2w,
            "color": torchvision.transforms.ToTensor()(color).cuda(),
            "depth": np2torch(self.est_depths_clean[frame_id], device="cuda"),
            "depth_inpainted": depth_inpainted,
            "est_depth": np2torch(depth_inpainted, device="cuda"),
            "render_settings": get_render_settings(self.width, self.height, self.K, w2c),
        }

    def seed_gaussians(self, view: dict) -> GaussianModel:
        """One Gaussian per pixel, placed at the (inpainted) estimated depth, with the radius of the pixel footprint."""
        depth = view["depth_inpainted"]
        K = self.K
        pts = create_point_cloud(view["rgb"], depth, K, view["c2w"])
        sq_scales = ((depth / ((K[0, 0] + K[1, 1]) / 2)) ** 2).reshape(-1)

        ids = np.flatnonzero(depth.reshape(-1) > 0)
        pts, sq_scales = pts[ids].astype(np.float32), sq_scales[ids].astype(np.float32)

        gaussian_model = GaussianModel()
        gaussian_model.training_setup(self.opt)
        gaussian_model.add_points(pts[:, :3], pts[:, 3:] / 255.0, sq_scales)
        return gaussian_model

    def optimize(self, views: list, gaussian_model: GaussianModel, cam_center: np.ndarray) -> None:
        """Optimize G_i with Eq. 3. views[0] is the current frame, the others are its neighbors."""
        distribution = compute_opt_views_distribution(len(views), self.iterations,
                                                      self.current_view_frac * self.iterations)
        cam_center = torch.tensor(cam_center).float().cuda()
        points = gaussian_model.get_xyz().clone().detach()

        # Offset beta along the pixel rays: x = c + beta * (p - c)
        beta = torch.nn.Parameter(torch.ones((points.shape[0], 1), dtype=torch.float, device="cuda"))
        gaussian_model.optimizer.add_param_group({"params": beta, "lr": 0.01})

        def update_centers():
            gaussian_model._xyz = beta * points - (beta - 1) * cam_center

        lambda_dssim = self.opt.lambda_dssim
        for _ in range(self.iterations):
            update_centers()
            view_id = np.random.choice(np.arange(len(views)), p=distribution)
            view = views[view_id]
            render_pkg = render_gaussian_model(gaussian_model, view["render_settings"])
            image, depth = render_pkg["color"], render_pkg["depth"]

            # L_V and L_S on the whole image
            color_loss = (1.0 - lambda_dssim) * l1_loss(image, view["color"]) + lambda_dssim * (
                1.0 - ssim(image, view["color"]))

            # L_D on the filtered depth; on neighbors only where G_i is opaque (U_m)
            mask = (view["depth"] > 0) & (~torch.isnan(depth)).squeeze(0)
            if view_id > 0:
                mask = mask & (render_pkg["alpha"] > 0.98).squeeze(0)
            depth_loss = l1_loss(depth[:, mask], view["depth"][mask])
            # The remaining pixels are weakly supervised with the inpainted depth
            depth_loss += self.inpainted_depth_weight * l1_loss(depth[:, ~mask], view["est_depth"][~mask])

            (color_loss + depth_loss).backward()
            gaussian_model.optimizer.step()
            gaussian_model.optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            update_centers()

    def map_frame(self, frame_id: int) -> GaussianModel:
        """Build and optimize the Gaussians G_i of the mapping frame i."""
        view = self.make_view(frame_id)
        gaussian_model = self.seed_gaussians(view)
        neighbors = [self.make_view(j) for j in range(frame_id - 1, frame_id - 1 - self.num_neighbors, -1) if j >= 0]
        self.optimize([view] + neighbors, gaussian_model, view["c2w"][:3, 3])

        with torch.no_grad():
            image = render_gaussian_model(gaussian_model, view["render_settings"])["color"]
            psnr = calc_psnr(image, view["color"]).item()
        print(f"[Mapping] frame {frame_id}: {gaussian_model.get_xyz().shape[0]} Gaussians, PSNR {psnr:.2f}")
        return gaussian_model
