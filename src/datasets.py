"""Image streams for tracking. Each item is (index, image [1, 3, H_out, W_out] uint8, depth or None, intrinsics).

Images are undistorted (if distortion coefficients are given), resized to (H_out + 2 H_edge, W_out + 2 W_edge) and
cropped by the edges. Intrinsics are adjusted accordingly. Ground-truth c2w poses (self.poses) are only used for evaluation.
"""
import glob
import json
import os
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset


def get_dataset(cfg: DictConfig, device="cuda:0"):
    return dataset_dict[cfg.data.dataset](cfg, device=device)

class BaseDataset(Dataset):
    def __init__(self, cfg: DictConfig, device: str = "cuda:0"):
        super(BaseDataset, self).__init__()
        self.name = cfg.data.dataset
        self.device = device
        self.png_depth_scale = cfg.data.get("png_depth_scale", None)
        self.stride = cfg.get("stride", 1)
        self.input_folder = cfg.data.input_folder

        self.color_paths = []
        self.depth_paths = None
        self.poses = None
        self.n_img = 0

        self.H, self.W = int(cfg.data.cam.H), int(cfg.data.cam.W)
        self.H_out, self.W_out = int(cfg.data.cam.H_out), int(cfg.data.cam.W_out)
        self.fx, self.fy = float(cfg.data.cam.fx), float(cfg.data.cam.fy)
        self.cx, self.cy = float(cfg.data.cam.cx), float(cfg.data.cam.cy)
        self.H_edge, self.W_edge = int(cfg.data.cam.H_edge), int(cfg.data.cam.W_edge)
        self.distortion = np.array(cfg.data.cam.distortion) if "distortion" in cfg.data.cam else None

    def apply_stride(self, t_stop=None) -> None:
        self.color_paths = self.color_paths[:t_stop][:: self.stride]
        if self.depth_paths is not None:
            self.depth_paths = self.depth_paths[:t_stop][:: self.stride]
        if self.poses is not None:
            self.poses = self.poses[:t_stop][:: self.stride]
        self.n_img = len(self.color_paths)

    def __len__(self) -> int:
        return self.n_img

    def depthloader(self, index: int):
        if self.depth_paths is None:
            return None
        depth_data = cv2.imread(self.depth_paths[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
        depth_data /= self.png_depth_scale
        depth_data[np.isnan(depth_data)] = 0.0
        return depth_data

    def __getitem__(self, index: int):
        color_data = cv2.imread(self.color_paths[index])
        if self.distortion is not None:
            K = np.eye(3)
            K[0, 0], K[0, 2], K[1, 1], K[1, 2] = self.fx, self.cx, self.fy, self.cy
            # undistortion is only applied on color image, not depth!
            color_data = cv2.undistort(color_data, K, self.distortion)

        H_out_with_edge, W_out_with_edge = (self.H_out + self.H_edge * 2, self.W_out + self.W_edge * 2)
        color_data = cv2.resize(color_data, (W_out_with_edge, H_out_with_edge))
        color_data = torch.from_numpy(color_data).permute(2, 0, 1)[[2, 1, 0], :, :]  # bgr -> rgb
        color_data = color_data.unsqueeze(dim=0)  # [1, 3, h, w]

        depth_data = self.depthloader(index)
        if depth_data is not None:
            depth_data = torch.from_numpy(depth_data).float()
            depth_data = F.interpolate(depth_data[None, None], (H_out_with_edge, W_out_with_edge), mode="nearest")[0, 0]
            if self.H_edge > 0:
                depth_data = depth_data[self.H_edge : -self.H_edge, :]
            if self.W_edge > 0:
                depth_data = depth_data[:, self.W_edge : -self.W_edge]

        intrinsic = torch.as_tensor([self.fx, self.fy, self.cx, self.cy]).float()
        intrinsic[0] *= W_out_with_edge / self.W
        intrinsic[1] *= H_out_with_edge / self.H
        intrinsic[2] *= W_out_with_edge / self.W
        intrinsic[3] *= H_out_with_edge / self.H

        # crop image edge, there are invalid values on the edge of the color image
        if self.H_edge > 0:
            color_data = color_data[:, :, self.H_edge : -self.H_edge, :]
            intrinsic[3] -= self.H_edge
        if self.W_edge > 0:
            color_data = color_data[:, :, :, self.W_edge : -self.W_edge]
            intrinsic[2] -= self.W_edge

        return index, color_data, depth_data, intrinsic

class Replica(BaseDataset):
    def __init__(self, cfg: DictConfig, device: str = "cuda:0"):
        super(Replica, self).__init__(cfg, device)
        self.color_paths = sorted(glob.glob(os.path.join(self.input_folder, "results/frame*.jpg")))
        self.depth_paths = sorted(glob.glob(os.path.join(self.input_folder, "results/depth*.png")))
        with open(os.path.join(self.input_folder, "traj.txt"), "r") as f:
            lines = f.readlines()
        self.poses = [np.array(list(map(float, lines[i].split()))).reshape(4, 4) for i in range(len(self.color_paths))]
        self.apply_stride()

class ScanNet(BaseDataset):
    def __init__(self, cfg: DictConfig, device: str = "cuda:0"):
        super(ScanNet, self).__init__(cfg, device)
        by_index = lambda x: int(os.path.basename(x)[:-4])
        self.color_paths = sorted(glob.glob(os.path.join(self.input_folder, "color", "*.jpg")), key=by_index)
        self.depth_paths = sorted(glob.glob(os.path.join(self.input_folder, "depth", "*.png")), key=by_index)
        self.poses = []
        for pose_path in sorted(glob.glob(os.path.join(self.input_folder, "pose", "*.txt")), key=by_index):
            with open(pose_path, "r") as f:
                rows = [list(map(float, line.split(" "))) for line in f.readlines()]
            self.poses.append(np.array(rows).reshape(4, 4))
        self.apply_stride()

class ScanNetPP(BaseDataset):
    """DSLR images of ScanNet++ (undistorted), restricted to the first frame_limit frames of the train split."""

    def __init__(self, cfg: DictConfig, device: str = "cuda:0"):
        super().__init__(cfg, device)
        frame_limit = cfg.data.get("frame_limit", -1)
        use_train_split = cfg.data.get("use_train_split", True)
        split = json.load(open(f"{self.input_folder}/dslr/train_test_lists.json", "r"))
        image_names = split["train"] if use_train_split else split["test"]

        cams_path = os.path.join(self.input_folder, "dslr", "nerfstudio", "transforms_undistorted.json")
        frames_metadata = json.load(open(cams_path, "r"))["frames" if use_train_split else "test_frames"]
        frame2idx = {frame["file_path"]: index for index, frame in enumerate(frames_metadata)}
        P = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]).astype(np.float32)
        self.depth_paths, self.poses = [], []
        for image_name in image_names:
            self.color_paths.append(os.path.join(self.input_folder, "dslr", "undistorted_images", image_name))
            self.depth_paths.append(
                os.path.join(self.input_folder, "dslr", "undistorted_depths", image_name.replace(".JPG", ".png"))
            )
            c2w = np.array(frames_metadata[frame2idx[image_name]]["transform_matrix"]).astype(np.float32)
            self.poses.append(P @ c2w @ P.T)
        self.apply_stride(None if frame_limit < 0 else int(frame_limit))

class TUM_RGBD(BaseDataset):
    def __init__(self, cfg: DictConfig, device: str = "cuda:0"):
        super(TUM_RGBD, self).__init__(cfg, device)
        self.color_paths, self.depth_paths, self.poses = self.loadtum(self.input_folder, frame_rate=32)
        self.apply_stride()

    @staticmethod
    def parse_list(filepath, skiprows=0):
        return np.loadtxt(filepath, delimiter=" ", dtype=np.str_, skiprows=skiprows)

    @staticmethod
    def associate_frames(tstamp_image, tstamp_depth, tstamp_pose, max_dt=0.08):
        """pair images, depths, and poses"""
        associations = []
        for i, t in enumerate(tstamp_image):
            j = np.argmin(np.abs(tstamp_depth - t))
            k = np.argmin(np.abs(tstamp_pose - t))
            if (np.abs(tstamp_depth[j] - t) < max_dt) and (np.abs(tstamp_pose[k] - t) < max_dt):
                associations.append((i, j, k))
        return associations

    def loadtum(self, datapath: str, frame_rate: int = -1):
        """read video data in tum-rgbd format"""
        pose_list = os.path.join(datapath, "groundtruth.txt")
        if not os.path.isfile(pose_list):
            pose_list = os.path.join(datapath, "pose.txt")

        image_data = self.parse_list(os.path.join(datapath, "rgb.txt"))
        depth_data = self.parse_list(os.path.join(datapath, "depth.txt")).astype("<U512")
        pose_data = self.parse_list(pose_list, skiprows=1)
        pose_vecs = pose_data[:, 1:].astype(np.float64)

        tstamp_image = image_data[:, 0].astype(np.float64)
        tstamp_depth = depth_data[:, 0].astype(np.float64)
        tstamp_pose = pose_data[:, 0].astype(np.float64)
        associations = self.associate_frames(tstamp_image, tstamp_depth, tstamp_pose)

        indices = [0]
        for i in range(1, len(associations)):
            t0 = tstamp_image[associations[indices[-1]][0]]
            t1 = tstamp_image[associations[i][0]]
            if t1 - t0 > 1.0 / frame_rate:
                indices += [i]

        images, poses, depths = [], [], []
        inv_pose = None
        for ix in indices:
            (i, j, k) = associations[ix]
            images += [os.path.join(datapath, image_data[i, 1])]
            depths += [os.path.join(datapath, depth_data[j, 1])]
            # timestamp tx ty tz qx qy qz qw
            c2w = np.eye(4)
            c2w[:3, :3] = Rotation.from_quat(pose_vecs[k][3:]).as_matrix()
            c2w[:3, 3] = pose_vecs[k][:3]
            # Transform the trajectory, so that the first pose is the identity
            if inv_pose is None:
                inv_pose = np.linalg.inv(c2w)
                c2w = np.eye(4)
            else:
                c2w = inv_pose @ c2w
            poses += [c2w]
        return images, depths, poses

class KITTI(BaseDataset):
    """KITTI odometry (left color camera image_2). Intrinsics are read from calib.txt."""

    def __init__(self, cfg: DictConfig, device: str = "cuda:0"):
        super(KITTI, self).__init__(cfg, device)
        frame_limit = cfg.data.get("frame_limit", -1)
        self.color_paths = sorted(glob.glob(os.path.join(self.input_folder, "image_2/*.png")))
        # We assume all images have the same size
        self.H, self.W = cv2.imread(self.color_paths[0]).shape[:2]

        K = self.load_intrinsics(os.path.join(self.input_folder, "calib.txt"))
        self.fx, self.fy, self.cx, self.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        pose_path = os.path.join(self.input_folder, "pose_gt.txt")
        if os.path.exists(pose_path):
            self.poses = []
            with open(pose_path, "r") as f:
                for line in f.readlines():
                    c2w = np.eye(4)
                    c2w[:3, :] = np.array(list(map(float, line.split()))).reshape(3, 4)
                    self.poses.append(c2w)
        self.apply_stride(None if frame_limit < 0 else int(frame_limit))

    @staticmethod
    def load_intrinsics(file_path: str) -> np.ndarray:
        """Intrinsics of camera 2 from the rectified projection matrix P2 in calib.txt"""
        with open(file_path, "r") as calib_file:
            for line in calib_file.readlines():
                tokens = line.split(" ")
                if tokens[0] == "P2:":
                    return np.array([float(token) for token in tokens[1:]], dtype=np.float32).reshape(3, 4)[:3, :3]
        raise ValueError(f"No P2 in {file_path}")

dataset_dict: Dict[str, type] = {
    "replica": Replica,
    "scannet": ScanNet,
    "scannetpp": ScanNetPP,
    "tumrgbd": TUM_RGBD,
    "kitti": KITTI,
}
