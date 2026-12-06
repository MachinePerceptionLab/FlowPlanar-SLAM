import torch

MIN_DEPTH = 0.001

def extract_intrinsics(intrinsics):
    """intrinsics: [..., N, 4] (fx, fy, cx, cy) -> fx, fy, cx, cy with shape [..., N, 1, 1]"""
    return intrinsics[..., None, None, :].unbind(dim=-1)

def coords_grid(ht, wd, device="cuda"):
    y, x = torch.meshgrid(
        torch.arange(ht).to(device).float(),
        torch.arange(wd).to(device).float(),
        indexing="ij",
    )
    return torch.stack([x, y], dim=-1)  # [ht, wd, 2]

def iproj(disps, intrinsics):
    """pinhole camera inverse projection"""
    ht, wd = disps.shape[-2:]
    fx, fy, cx, cy = extract_intrinsics(intrinsics)
    y, x = torch.meshgrid(
        torch.arange(ht).to(disps.device).float(),
        torch.arange(wd).to(disps.device).float(),
        indexing="ij",
    )
    i = torch.ones_like(disps)
    X = (x - cx) / fx
    Y = (y - cy) / fy
    return torch.stack([X, Y, i, disps], dim=-1)

def proj(Xs, intrinsics):
    """pinhole camera projection"""
    fx, fy, cx, cy = extract_intrinsics(intrinsics)
    X, Y, Z, _ = Xs.unbind(dim=-1)
    Z = torch.where(Z < 0.5 * MIN_DEPTH, torch.ones_like(Z), Z)
    x = fx * (X / Z) + cx
    y = fy * (Y / Z) + cy
    return torch.stack([x, y], dim=-1)

def projective_transform(poses, depths, intrinsics, ii, jj):
    """map points from ii -> jj

    poses: SE3 [batch, num, 7], depths: disparities [batch, num, h, w], intrinsics: [batch, num, 4]
    """
    X0 = iproj(depths[:, ii], intrinsics[:, ii])  # [batch, N, h, w, 4] with (x, y, 1, d)
    Gij = poses[:, jj] * poses[:, ii].inv()
    Gij.data[:, ii == jj] = torch.tensor([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], device=Gij.device)
    X1 = Gij[:, :, None, None] * X0
    x1 = proj(X1, intrinsics[:, jj])

    # exclude points too close to camera
    valid = ((X1[..., 2] > MIN_DEPTH) & (X0[..., 2] > MIN_DEPTH)).float()
    return x1, valid.unsqueeze(dim=-1)
