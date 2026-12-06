import numpy as np
import torch

def np2torch(array: np.ndarray, device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(array).float().to(device)

def torch2np(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()

def compute_opt_views_distribution(num_views: int, iterations: int, current_view_iterations: float) -> np.ndarray:
    """Sampling probabilities of the views: the current view (index 0) gets current_view_iterations of the
    iterations, the neighboring views share the rest."""
    if num_views == 1:
        return np.array([1.0])
    prob = np.full(num_views, (iterations - current_view_iterations) / (num_views - 1))
    prob[0] = current_view_iterations
    return prob / prob.sum()

def create_point_cloud(image: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Back-project every pixel. Returns [H * W, 6] points (x, y, z, r, g, b) in world coordinates."""
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x = (u - intrinsics[0, 2] + 0.5) * depth / intrinsics[0, 0]
    y = (v - intrinsics[1, 2] + 0.5) * depth / intrinsics[1, 1]
    points = np.stack((x, y, depth, np.ones_like(depth)), axis=-1).reshape(-1, 4)
    points = (pose @ points.T).T[:, :3]
    return np.concatenate((points, image.reshape(-1, 3)), axis=-1)

def calc_psnr(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    mse = ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse)).mean()
