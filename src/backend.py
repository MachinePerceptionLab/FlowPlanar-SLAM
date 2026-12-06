import gc
from typing import Optional

import torch
from omegaconf import DictConfig
from termcolor import colored

from .factor_graph import FactorGraph

class BackendWrapper(torch.nn.Module):
    """Global bundle adjustment over the latest key frames (and over all key frames after tracking)."""

    def __init__(self, cfg: DictConfig, slam):
        super(BackendWrapper, self).__init__()
        self.cfg = cfg
        self.device = cfg.device
        self.net = slam.net
        self.video = slam.video

        # Start optimizing globally after warmup frontend steps
        self.warmup = max(cfg.tracking.backend.get("warmup", 15), cfg.tracking.warmup)
        # Final refinement over all keyframes after tracking
        self.do_refinement = cfg.tracking.backend.get("do_refinement", False)
        # Number of latest key frames in the global bundle adjustment (avoids OOM)
        self.max_window = cfg.tracking.backend.get("window", 200)
        self.steps = cfg.tracking.backend.get("steps", 4)
        self.iters = cfg.tracking.backend.get("iters", 2)

        self.count = 0
        self.optimizer = Backend(self.net, self.video, self.cfg)

    def info(self, msg: str) -> None:
        print(colored("[Backend] " + msg, "blue"))

    def forward(self):
        """Run the global bundle adjustment over the latest max_window key frames."""
        with self.video.get_lock():
            cur_t = self.video.counter.value
        t_start = max(0, cur_t - self.max_window)
        t_end = cur_t

        _, n_edges = self.optimizer.dense_ba(t_start, t_end, self.steps, self.iters, motion_only=False)
        self.info("Full BA: [{}, {}]; Using {} edges!".format(t_start, t_end, n_edges))
        self.count += 1

class Backend:
    """Dense bundle adjustment over a window of key frames. A new factor graph is built for each call, edges are added
    by proximity and flow distance, and the correlation is computed on the fly to save memory."""

    def __init__(self, net, video, cfg):
        self.video = video
        self.device = cfg.device
        self.update_op = net.update

        self.beta = cfg.tracking.get("beta", 0.7)  # Balance rotation and translation for distance computation
        self.thresh = cfg.tracking.backend.get("thresh", 20.0)
        self.radius = cfg.tracking.backend.get("radius", 2)
        self.max_factor = cfg.tracking.backend.get("max_factor_mult", 16)
        self.nms = cfg.tracking.backend.get("nms", 0)

    def info(self, msg: str) -> None:
        print(colored("[Backend] " + msg, "blue"))

    @torch.no_grad()
    def dense_ba(self, t_start: int = 0, t_end: Optional[int] = None, steps: int = 8, iters: int = 2,
                 motion_only: bool = False):
        """Dense bundle adjustment over the key frames in [t_start, t_end)."""
        with self.video.get_lock():
            if t_end is None:
                t_end = self.video.counter.value
        n = t_end - t_start
        max_factors = self.max_factor * n

        graph = FactorGraph(self.video, self.update_op, self.device, "alt", max_factors, upsample=True)
        # The frontend keeps adding key frames while the backend runs: bound the graph by t_end, since the BA kernel
        # only allocates blocks for [t_start, t_end) and edges outside this range would be written out of bounds.
        n_edges = graph.add_proximity_factors(
            rad=self.radius, nms=self.nms, beta=self.beta, thresh=self.thresh, remove=False, max_t=t_end
        )
        out_of_range = (graph.ii >= t_end) | (graph.jj >= t_end)
        if out_of_range.any():
            graph.rm_factors(out_of_range, store=False)
        if n_edges > max_factors:
            self.info("Warning. Already going above the max. number of factors from proximity alone")

        # Use t_start + 1 to always fix the first pose
        graph.update_lowmem(t0=t_start + 1, t1=t_end, steps=steps, iters=iters, max_t=t_end, motion_only=motion_only)

        graph.clear_edges()
        del graph
        torch.cuda.empty_cache()
        gc.collect()
        return n, n_edges
