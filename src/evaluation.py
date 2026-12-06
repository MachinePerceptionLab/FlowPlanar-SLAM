import json
import os
from copy import deepcopy

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from evo.core import metrics, sync
from evo.core.trajectory import PoseTrajectory3D
from tqdm import tqdm

from .mapping.gaussian_model import GaussianModel, OptimizationParams
from .mapping.render import get_render_settings, render_gaussian_model

def evaluate_trajectory(est_c2w: np.ndarray, gt_c2w: np.ndarray, timestamps, save_dir: str, label: str,
                        monocular: bool = True) -> dict:
    """ATE RMSE of 4x4 c2w poses with evo. Monocular trajectories are aligned with Sim(3), otherwise SE(3).
    Frames with invalid ground truth (NaN / Inf) are skipped."""
    os.makedirs(save_dir, exist_ok=True)
    valid = [i for i in range(len(gt_c2w)) if np.isfinite(gt_c2w[i]).all()]
    stamps = np.array(timestamps, dtype=np.float64)[valid]
    traj_est = PoseTrajectory3D(poses_se3=[est_c2w[i] for i in valid], timestamps=stamps)
    traj_ref = PoseTrajectory3D(poses_se3=[gt_c2w[i] for i in valid], timestamps=stamps)
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)
    traj_est_aligned = deepcopy(traj_est)
    traj_est_aligned.align(traj_ref, correct_scale=monocular)

    ape_metric = metrics.APE(metrics.PoseRelation.translation_part)
    ape_metric.process_data((traj_ref, traj_est_aligned))
    stats = {key: float(value) for key, value in ape_metric.get_all_statistics().items()}
    with open(os.path.join(save_dir, f"ate_{label}.json"), "w") as f:
        json.dump(stats, f, indent=4)
    np.savetxt(os.path.join(save_dir, f"est_c2w_{label}.txt"), est_c2w.reshape(-1, 16)[:, :12])
    np.savetxt(os.path.join(save_dir, f"gt_c2w_{label}.txt"), gt_c2w.reshape(-1, 16)[:, :12])
    print(f"[Eval] ATE RMSE ({label}): {stats['rmse']:.4f} m")
    return stats

def compute_scale_and_shift(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Least-squares scale and shift that align the prediction to the target on the mask."""
    prediction, target, mask = prediction.double(), target.double(), mask.double()
    a_00 = torch.sum(mask * prediction * prediction)
    a_01 = torch.sum(mask * prediction)
    a_11 = torch.sum(mask)
    b_0 = torch.sum(mask * prediction * target)
    b_1 = torch.sum(mask * target)
    det = a_00 * a_11 - a_01 * a_01
    if det <= 0:
        return 0.0, 0.0
    scale = (a_11 * b_0 - a_01 * b_1) / det
    shift = (-a_01 * b_0 + a_00 * b_1) / det
    return scale.float().item(), shift.float().item()

def scale_shift_invariant_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    scale, shift = compute_scale_and_shift(prediction, target, mask)
    return F.l1_loss(scale * prediction[mask] + shift, target[mask]).item()

@torch.no_grad()
def evaluate_rendering(stream, submap_dir: str, est_c2ws, intrinsics: np.ndarray, save_dir: str,
                       device: str = "cuda:0") -> dict:
    """Render the Gaussians of each mapping frame from its estimated pose and compare with the input image.
    Reports PSNR, MS-SSIM, LPIPS and the scale-and-shift aligned depth L1 (if ground-truth depth is available)."""
    from pytorch_msssim import ms_ssim
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    lpips_model = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    render_dir = os.path.join(save_dir, "rendered_rgb")
    os.makedirs(render_dir, exist_ok=True)

    per_frame = {}
    for name in tqdm(sorted(os.listdir(submap_dir))):
        frame_id = int(name.split(".")[0])
        gaussian_model = GaussianModel()
        gaussian_model.restore_from_params(torch.load(os.path.join(submap_dir, name), map_location=device),
                                           OptimizationParams())

        _, image, gt_depth, _ = stream[frame_id]
        gt_color = image[0].float().to(device) / 255.0
        w2c = np.linalg.inv(np.asarray(est_c2ws[frame_id]))
        render_settings = get_render_settings(stream.W_out, stream.H_out, intrinsics, w2c)
        render_pkg = render_gaussian_model(gaussian_model, render_settings)
        color = torch.clamp(render_pkg["color"], 0.0, 1.0)

        result = {
            "psnr": (-10.0 * torch.log10(F.mse_loss(color, gt_color))).item(),
            "ms_ssim": ms_ssim(color[None], gt_color[None], data_range=1.0, size_average=True).item(),
            "lpips": lpips_model(color[None], gt_color[None]).item(),
        }
        if gt_depth is not None:
            gt_depth = gt_depth.to(device)
            result["depth_l1"] = scale_shift_invariant_l1(render_pkg["depth"][0], gt_depth, gt_depth > 0)
        per_frame[frame_id] = result

        rgb = (color.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(render_dir, f"{frame_id:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    keys = per_frame[next(iter(per_frame))].keys()
    results = {key: float(np.mean([r[key] for r in per_frame.values()])) for key in keys}
    with open(os.path.join(save_dir, "rendering_metrics.json"), "w") as f:
        json.dump({"mean": results, "per_frame": per_frame}, f, indent=4)
    print(f"[Eval] Rendering: {results}")
    return results
