import torch
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from .gaussian_model import GaussianModel

def get_render_settings(w, h, intrinsics, w2c, near=0.01, far=100, sh_degree=0):
    """Rasterization settings for a pinhole camera with 3x3 intrinsics and a 4x4 w2c pose."""
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    w2c = torch.tensor(w2c).cuda().float()
    cam_center = torch.inverse(w2c)[:3, 3]
    viewmatrix = w2c.transpose(0, 1)
    opengl_proj = torch.tensor(
        [
            [2 * fx / w, 0.0, -(w - 2 * cx) / w, 0.0],
            [0.0, 2 * fy / h, -(h - 2 * cy) / h, 0.0],
            [0.0, 0.0, far / (far - near), -(far * near) / (far - near)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        device="cuda",
    ).float().transpose(0, 1)
    full_proj_matrix = viewmatrix.unsqueeze(0).bmm(opengl_proj.unsqueeze(0)).squeeze(0)
    return GaussianRasterizationSettings(
        image_height=h,
        image_width=w,
        tanfovx=w / (2 * fx),
        tanfovy=h / (2 * fy),
        bg=torch.tensor([0, 0, 0], device="cuda").float(),
        scale_modifier=1.0,
        viewmatrix=viewmatrix,
        projmatrix=full_proj_matrix,
        sh_degree=sh_degree,
        campos=cam_center,
        prefiltered=False,
        debug=False,
    )


def render_gaussian_model(gaussian_model: GaussianModel, render_settings) -> dict:
    """Splat the Gaussians. Returns the color [3, H, W], the (median) depth [1, H, W] and the alpha [1, H, W]."""
    means3D = gaussian_model.get_xyz()
    means2D = torch.zeros_like(means3D, dtype=means3D.dtype, requires_grad=True, device="cuda") + 0
    color, radii, allmap = GaussianRasterizer(raster_settings=render_settings)(
        means3D=means3D,
        means2D=means2D,
        opacities=gaussian_model.get_opacity(),
        colors_precomp=None,
        shs=gaussian_model.get_features(),
        scales=gaussian_model.get_scaling(),
        rotations=gaussian_model.get_rotation(),
        cov3D_precomp=None,
    )
    # allmap: expected depth, alpha, normal (3), median depth, distortion
    alpha = allmap[1:2]
    depth = torch.nan_to_num(allmap[5:6], 0, 0)
    return {"color": color, "depth": depth, "alpha": alpha, "radii": radii}
