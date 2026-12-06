import gc
from typing import List

import torch
import lietorch
from lietorch import SE3
from termcolor import colored
from tqdm import tqdm

from .factor_graph import FactorGraph

class _RegularFrameOptimizer:
    """Shared parts of regular frame tracking: the regular frames are temporarily appended to the end of the key frame
    buffer, initialized by interpolating the poses of the two enclosing key frames and connected to these key frames."""

    def __init__(self, net, video, device="cuda:0"):
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update
        self.video = video
        self.device = device
        # mean, std for image normalization
        self.MEAN = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.STDV = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    @torch.cuda.amp.autocast(enabled=True)
    def feature_encoder(self, image: torch.Tensor) -> torch.Tensor:
        return self.fnet(image)

    @torch.cuda.amp.autocast(enabled=True)
    def context_encoder(self, image: torch.Tensor):
        net, inp = self.cnet(image).split([128, 128], dim=2)
        return net.tanh().squeeze(dim=1), inp.relu().squeeze(dim=1)

    def check_buffer(self, batch_size: int) -> None:
        if len(self.video.timestamp) - self.video.counter.value < batch_size:
            raise Exception(colored("Buffer too small for the regular frames, please increase tracking.buffer!", "red"))

    def insert(self, timestamps: List[int], images: List[torch.Tensor], intrinsics: List[torch.Tensor],
               with_context: bool):
        """Append the regular frames to the buffer with linearly interpolated poses.
        Returns the buffer size N before insertion and the indices t0, t1 of the enclosing key frames."""
        tt = torch.tensor(timestamps, device=self.device)
        images = torch.stack(images, dim=0)
        intrinsics = torch.stack(intrinsics, 0)

        N = self.video.counter.value
        M = len(timestamps)
        ts = self.video.timestamp[:N]
        Ps = SE3(self.video.poses[:N])

        # location of each timestamp in the key frame buffer
        t0 = torch.tensor([ts[ts <= t].shape[0] - 1 for t in timestamps])
        t1 = torch.where(t0 < N - 1, t0 + 1, t0)

        # linear interpolation of the poses between the enclosing key frames
        dt = ts[t1] - ts[t0] + 1e-5
        dP = Ps[t1] * Ps[t0].inv()
        v = dP.log() / dt.unsqueeze(dim=-1)
        w = v * (tt - ts[t0]).unsqueeze(dim=-1)
        Gs = SE3.exp(w) * Ps[t0]

        inputs = images.to(self.device).float() / 255.0
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)
        fmap = self.feature_encoder(inputs)
        net, inp = self.context_encoder(inputs) if with_context else (None, None)

        # temporarily put the regular frames at the end of the key frame buffer
        self.video.counter.value += M
        self.video[N : N + M] = (tt, images[:, 0], Gs.data, 1.0, intrinsics, fmap, net, inp)
        return N, M, t0, t1

    def release(self, N: int, M: int) -> SE3:
        """Read out the optimized poses and remove the regular frames from the buffer again."""
        Gs = SE3(self.video.poses[N : N + M].clone())
        self.video.counter.value -= M
        self.video.remove(torch.arange(N, N + M))
        return Gs

class PoseTrajectoryFiller(_RegularFrameOptimizer):
    """Estimate the poses of all frames after tracking (used for the final trajectory evaluation).

    Each regular frame is connected to its two enclosing key frames and its pose is optimized with motion-only BA.
    """

    @torch.no_grad()
    def __call__(self, image_stream, batch_size: int = 8):
        """Returns the w2c poses of all frames [lietorch.SE3] and their timestamps."""
        self.check_buffer(batch_size)
        timestamps, images, intrinsics = [], [], []
        pose_list, all_timestamps = [], []

        for timestamp, image, _, intrinsic in tqdm(image_stream):
            # The first frame is fixed to the identity
            if timestamp == 0:
                first_pose = SE3(self.video.poses[0].clone())
                continue
            all_timestamps.append(timestamp)
            timestamps.append(timestamp)
            images.append(image)
            intrinsics.append(intrinsic)
            if len(timestamps) == batch_size:
                pose_list.append(self.__fill(timestamps, images, intrinsics))
                timestamps, images, intrinsics = [], [], []

        if len(timestamps) > 0:
            pose_list.append(self.__fill(timestamps, images, intrinsics))

        return lietorch.cat([first_pose[None]] + pose_list, dim=0), [0] + all_timestamps

    def __fill(self, timestamps, images, intrinsics) -> SE3:
        N, M, t0, t1 = self.insert(timestamps, images, intrinsics, with_context=False)

        graph = FactorGraph(self.video, self.update)
        graph.add_factors(t0.cuda(), torch.arange(N, N + M).cuda())
        graph.add_factors(t1.cuda(), torch.arange(N, N + M).cuda())
        for _ in range(6):
            graph.update(N, N + M, motion_only=True)

        Gs = self.release(N, M)
        torch.cuda.empty_cache()
        gc.collect()
        return Gs

class RegularFrameTracker(_RegularFrameOptimizer):
    """Online tracking of regular frames (second tracking thread).

    A batch of consecutive regular frames is connected to the two enclosing key frames with bidirectional edges, and
    their poses and depth maps are optimized with Eq. 2 while the key frames stay fixed. The depth maps are filtered by
    multi-view consistency and handed to the mapping module.
    """

    def __init__(self, net, video, filter_params, device="cuda:0"):
        super().__init__(net, video, device)
        self.filter_params = filter_params
        self.est_depths = []
        self.est_depths_clean = []

    def _store_depths(self, idx: int) -> None:
        est_depth, est_depth_clean = self.video.get_depths(idx)
        self.est_depths.append(est_depth.cpu().numpy())
        self.est_depths_clean.append(est_depth_clean.cpu().numpy())

    @torch.no_grad()
    def __call__(self, image_stream, begin_idx: int, batch_size: int = 8):
        """Track the frames [begin_idx, begin_idx + batch_size). Returns w2c poses [lietorch.SE3] and timestamps."""
        self.check_buffer(batch_size)
        timestamps, images, intrinsics = [], [], []
        pose_list = []

        for index in range(begin_idx, min(begin_idx + batch_size, len(image_stream))):
            timestamp, image, _, intrinsic = image_stream[index]
            # The first frame is fixed to the identity and uses the depth of the first key frame
            if timestamp == 0:
                first_pose = SE3(self.video.poses[0].clone())
                self._store_depths(0)
                continue
            timestamps.append(timestamp)
            images.append(image)
            intrinsics.append(intrinsic)

        if len(timestamps) > 0:
            pose_list.append(self.__fill(timestamps, images, intrinsics))

        if begin_idx == 0:
            return lietorch.cat([first_pose[None]] + pose_list, dim=0), [0] + timestamps
        return lietorch.cat(pose_list, dim=0), timestamps

    def __fill(self, timestamps, images, intrinsics) -> SE3:
        N, M, t0, t1 = self.insert(timestamps, images, intrinsics, with_context=True)
        new = torch.arange(N, N + M).cuda()

        graph = FactorGraph(self.video, self.update, upsample=True)  # upsample to get the depth maps
        graph.add_factors(t0.cuda(), new)
        graph.add_factors(t1.cuda(), new)
        graph.add_factors(new, t0.cuda())
        graph.add_factors(new, t1.cuda())
        for _ in range(16):
            graph.update(N, N + M, motion_only=False)

        self.video.filter_map(**self.filter_params)

        # Frames that coincide with a key frame take the depth of the key frame
        kf_timestamps = [self.video.timestamp[idx].item() for idx in range(0, N)]
        for idx in range(N, N + M):
            t = self.video.timestamp[idx].item()
            self._store_depths(kf_timestamps.index(t) if t in kf_timestamps else idx)

        return self.release(N, M)
