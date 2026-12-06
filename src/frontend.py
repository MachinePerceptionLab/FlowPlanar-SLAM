import gc

import torch
from termcolor import colored
from lietorch import SE3

from .factor_graph import FactorGraph
from .motion_filter import MotionFilter

class FrontendWrapper(torch.nn.Module):
    """Key frame tracking: motion filter + local bundle adjustment over the key frame graph."""

    def __init__(self, cfg, slam):
        super(FrontendWrapper, self).__init__()
        self.cfg = cfg
        self.device = cfg.device
        self.net = slam.net
        self.video = slam.video

        # filter incoming frames so that there is enough motion
        self.window = cfg.tracking.frontend.window
        self.motion_filter = MotionFilter(self.net, self.video, thresh=cfg.tracking.motion_filter.thresh, device=self.device)
        self.optimizer = Frontend(self.net, self.video, self.cfg)
        self.count = 0

    def info(self, msg: str):
        print(colored("[Frontend] " + msg, "yellow"))

    @torch.no_grad()
    def forward(self, timestamp, image, intrinsic, len_stream):
        """Add a new key frame if there is enough motion and run a local bundle adjustment."""
        self.optimizer.len_stream = len_stream
        self.motion_filter.track(timestamp, image, intrinsic, len_stream)
        self.optimizer()
        self.count = self.optimizer.count

class Frontend:
    def __init__(self, net, video, cfg):
        self.video = video
        self.device = video.device
        self.update_op = net.update

        # Free the cache when the GPU memory runs low (reduces memory, but increases run-time)
        self.release_cache = cfg.tracking.frontend.get("release_cache", False)

        self.is_initialized = False
        self.count = 0
        self.max_age = cfg.tracking.frontend.get("max_age", 25)
        self.warmup = cfg.tracking.get("warmup", 8)

        self.beta = cfg.tracking.get("beta", 0.3)
        self.max_factors = cfg.tracking.frontend.get("max_factors", 100)
        self.nms = cfg.tracking.frontend.get("nms", 2)
        self.keyframe_thresh = cfg.tracking.frontend.get("keyframe_thresh", 4.0)
        self.window = cfg.tracking.frontend.get("window", 25)
        self.thresh = cfg.tracking.frontend.get("thresh", 16.0)
        self.radius = cfg.tracking.frontend.get("radius", 2)

        self.steps1 = cfg.tracking.frontend.get("steps1", 4)
        self.steps2 = cfg.tracking.frontend.get("steps2", 2)
        self.iters = cfg.tracking.frontend.get("iters", 4)

        # Local optimization window
        self.t0, self.t1 = 0, 0
        self.graph = FactorGraph(
            video, net.update, device=cfg.device, corr_impl="volume", max_factors=self.max_factors, upsample=True
        )

    def info(self, msg: str):
        print(colored("[Frontend] " + msg, "yellow"))

    def __update(self):
        """add edges, perform update"""
        self.t1 += 1

        # Remove old factors if we already computed a correlation volume
        if self.graph.corr is not None:
            self.graph.rm_factors(self.graph.age > self.max_age, store=True)

        # Connect the new key frames to the key frames within the temporal radius and to close key frames in the window
        self.graph.add_proximity_factors(
            self.t1 - 5, max(self.t1 - self.window, 0), self.radius, self.nms, self.beta, self.thresh, remove=True
        )

        # Local bundle adjustment over the current window
        for _ in range(self.steps1):
            self.graph.update(t0=None, t1=None, iters=self.iters, use_inactive=True)

        d = self.video.distance([self.t1 - 3], [self.t1 - 2], beta=self.beta, bidirectional=True)

        # If the distance is too small, remove the last keyframe
        if d.item() < self.keyframe_thresh and self.video.timestamp[self.t1 - 1] != self.len_stream - 1:
            self.graph.rm_keyframe(self.t1 - 2)
            with self.video.get_lock():
                self.video.counter.value -= 1
                self.t1 -= 1
        else:
            t0 = max(1, self.graph.ii.min().item() + 1)
            t1 = max(self.graph.ii.max().item(), self.graph.jj.max().item()) + 1
            self.info("Running frontend over [{}, {}] with {} factors.".format(t0, t1, self.graph.ii.numel()))
            for _ in range(self.steps2):
                self.graph.update(t0=None, t1=None, iters=self.iters, use_inactive=True)

        if self.release_cache:
            used_mem, total_mem = torch.cuda.mem_get_info(device=self.device)
            if used_mem >= 0.8:
                torch.cuda.empty_cache()
                gc.collect()

        # Initialize the next pose with a constant velocity model
        dP = SE3(self.video.poses[self.t1 - 1]) * SE3(self.video.poses[self.t1 - 2]).inv()
        self.video.poses[self.t1] = (dP * SE3(self.video.poses[self.t1 - 1])).vec()
        self.video.disps[self.t1] = self.video.disps[self.t1 - 1].mean()
        self.count += 1

    def __initialize(self):
        """initialize the SLAM system"""
        self.t0, self.t1 = 0, self.video.counter.value

        # build edges between nearby (radius <= 3) frames within the local window [t0, t1]
        self.graph.add_neighborhood_factors(self.t0, self.t1, r=3)
        for _ in range(8):
            self.graph.update(t0=1, t1=None, use_inactive=True)

        self.graph.add_proximity_factors(t0=0, t1=0, rad=2, nms=2, thresh=self.thresh, remove=False)
        for _ in range(8):
            self.graph.update(t0=1, t1=None, use_inactive=True)

        self.video.poses[self.t1] = self.video.poses[self.t1 - 1].clone()
        self.video.disps[self.t1] = self.video.disps[self.t1 - 4 : self.t1].mean()

        self.is_initialized = True
        with self.video.get_lock():
            self.video.ready.value = 1
            self.video.mapping_dirty[: self.t1] = True

        self.graph.rm_factors(self.graph.ii < self.warmup - 4, store=True)

    def __call__(self):
        """main update"""
        if not self.is_initialized and self.video.counter.value == self.warmup:
            self.__initialize()
            self.info("Initialized!")
        elif self.is_initialized and self.t1 < self.video.counter.value:
            self.__update()
