import gc
import os
from collections import OrderedDict
from copy import deepcopy
from time import perf_counter, sleep
from typing import List

import numpy as np
import torch
import torch.multiprocessing as mp
from lietorch import SE3
from omegaconf import DictConfig, OmegaConf
from termcolor import colored
from tqdm import tqdm

from .backend import BackendWrapper
from .depth_video import DepthVideo
from .droid_net import DroidNet
from .evaluation import evaluate_rendering, evaluate_trajectory
from .frontend import FrontendWrapper
from .trajectory_filler import PoseTrajectoryFiller, RegularFrameTracker

class SLAM:
    """Monocular SLAM with deep flow priors and per-pixel planar Gaussians. The system runs in parallel processes:
        - Key frame tracking: motion filter + local bundle adjustment over the key frame graph (frontend)
        - Global bundle adjustment over the latest key frames (backend)
        - Regular frame tracking: poses and depth maps of all frames, estimated between the enclosing key frames
        - Gaussian mapping: per-frame planar Gaussians, optimized with the frame and its neighbors (one or more GPUs)
    """

    def __init__(self, cfg: DictConfig, stream):
        self.cfg = cfg
        self.device = cfg.get("device", "cuda:0")
        self.output = cfg.data.output_folder
        os.makedirs(self.output, exist_ok=True)

        self.net = DroidNet()
        self.load_pretrained(cfg.tracking.pretrained)
        self.net.to(self.device).eval()
        self.net.share_memory()

        self.sleep_time = cfg.get("sleep_delay", 0.1)
        # Pause the global bundle adjustment when the GPU memory usage exceeds this fraction
        self.max_ram_usage = cfg.get("max_ram_usage", 0.8)

        self.video = DepthVideo(cfg)  # key frame buffers, shared between the processes
        self.frontend = FrontendWrapper(cfg, self)
        self.backend = BackendWrapper(cfg, self)
        self.backend_warmup = self.backend.warmup
        self.backend_freq = cfg.get("backend_every", 8)  # run the backend every k frontend updates
        self.backend_count = 0

        self.mapping_cfg = OmegaConf.to_container(cfg.mapping)
        self.filter_params = self.mapping_cfg["filter"]
        self.intrinsics = self.get_intrinsics(stream)
        self.submap_dir = os.path.join(self.output, "submaps")
        os.makedirs(self.submap_dir, exist_ok=True)

        # Life time of the processes
        self.num_running_thread = torch.zeros((1)).int().share_memory_()
        self.all_triggered = torch.zeros((1)).int().share_memory_()
        self.all_finished = torch.zeros((1)).int().share_memory_()
        self.counter_lock = mp.Lock()
        self.tracking_finished = torch.zeros((1)).int().share_memory_()
        self.backend_can_start = torch.zeros((1)).int().share_memory_()
        self.sema_backend = mp.Semaphore(1)

        # Results of the regular frame tracking: poses (c2w), depth maps and filtered depth maps of all frames
        manager = mp.Manager()
        self.est_c2w_ls = manager.list()
        self.est_depths_ls = manager.list()
        self.est_depths_clean_ls = manager.list()
        self.tstamps_ls = manager.list()
        # The regular frame tracking starts once the key frame tracking has reached this frame
        self.regular_start = int(0.3 * len(stream))
        self.regular_triggered = torch.zeros((1)).int().share_memory_()
        # The regular frame tracking and the backend do not run at the same time
        self.regular_can_run = torch.zeros((1)).int().share_memory_()
        self.regular_running = torch.zeros((1)).int().share_memory_()

    def info(self, msg: str) -> None:
        print(colored("[Main]: " + msg, "green"))

    @staticmethod
    def get_intrinsics(stream) -> np.ndarray:
        """3x3 camera matrix of the resized and cropped images."""
        fx, fy, cx, cy = stream.fx, stream.fy, stream.cx, stream.cy
        H, W = stream.H_out + 2 * stream.H_edge, stream.W_out + 2 * stream.W_edge
        intr = torch.as_tensor([fx, fy, cx, cy]).float()
        intr[0::2] *= W / stream.W
        intr[1::2] *= H / stream.H
        intr[2] -= stream.W_edge
        intr[3] -= stream.H_edge
        fx, fy, cx, cy = [v.item() for v in intr]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    def load_pretrained(self, pretrained: str) -> None:
        self.info(f"Load pretrained checkpoint from {pretrained}!")
        state_dict = OrderedDict([(k.replace("module.", ""), v) for (k, v) in torch.load(pretrained).items()])
        for key in ["update.weight.2.weight", "update.weight.2.bias", "update.delta.2.weight", "update.delta.2.bias"]:
            state_dict[key] = state_dict[key][:2]
        self.net.load_state_dict(state_dict)

    def _inc(self, counter: torch.Tensor) -> None:
        """Atomic += 1 on a shared counter."""
        with self.counter_lock:
            counter += 1

    def get_ram_usage(self) -> float:
        free_mem, total_mem = torch.cuda.mem_get_info(device=self.device)
        return 1 - (free_mem / total_mem)

    def tracking(self, rank: int, stream, sema_backend: mp.Semaphore) -> None:
        """Key frame tracking, which drives the whole system."""
        self.info("Frontend tracking thread started!")
        self._inc(self.all_triggered)
        while self.all_triggered < self.num_running_thread:
            pass

        t0 = perf_counter()
        for timestamp, image, _, intrinsic in tqdm(stream):
            old_count = self.frontend.count
            self.frontend(timestamp, image, intrinsic, len(stream))

            if timestamp >= self.regular_start:
                self.regular_triggered[0] = 1
            if self.frontend.count > self.backend_warmup and self.backend_can_start < 1:
                self.backend_can_start += 1

            if self.frontend.count > old_count:
                # Hold the regular frame tracking before a backend call
                if self.frontend.count % self.backend_freq > self.backend_freq - 2:
                    self.regular_can_run[0] = 0
                if self.frontend.count % self.backend_freq == 0 and self.frontend.count > self.backend_warmup + 1:
                    sema_backend.release()
                    self.regular_can_run[0] = 0

        dt = perf_counter() - t0
        self.info(f"Ran Frontend {self.frontend.count} times!")
        with open(os.path.join(self.output, "timing_tracking.txt"), "w") as f:
            f.write(f"frames {len(stream)}\nseconds {dt:.3f}\ntracking_fps {len(stream) / dt:.4f}\n"
                    f"max_mem_allocated_GiB {torch.cuda.max_memory_allocated(self.device) / 1024**3:.3f}\n")
        del self.frontend
        torch.cuda.empty_cache()
        gc.collect()

        self.tracking_finished += 1
        self._inc(self.all_finished)
        self.info("Frontend Tracking done!")
        # Make sure that the backend never blocks again
        for _ in range(1000):
            sema_backend.release()

    def ram_safeguard_backend(self, min_ram: float = 0.5) -> None:
        """Pause the global bundle adjustment when the GPU memory runs low and resume it once there is room again."""
        used_mem = self.get_ram_usage()
        if used_mem > self.max_ram_usage and self.backend is not None:
            print(colored(f"[Main]: Warning: Deleting Backend due to high memory usage [{used_mem} %]!", "red"))
            self.backend_count = self.backend.count
            del self.backend
            self.backend = None
            gc.collect()
            torch.cuda.empty_cache()
        elif self.backend is None and used_mem <= min_ram:
            self.info("Reinstantiating Backend ...")
            self.backend = BackendWrapper(self.cfg, self)
            self.backend.count = self.backend_count
            self.backend.to(self.device)

    def global_ba(self, rank: int, sema_backend: mp.Semaphore) -> None:
        """Global bundle adjustment every backend_every frontend updates, and twice over all key frames at the end."""
        self.info("Backend thread started!")
        self._inc(self.all_triggered)

        while self.tracking_finished < 1:
            if self.backend_can_start < 1:
                continue
            sema_backend.acquire()
            sleep(self.sleep_time)
            while self.regular_running[0].item() == 1:
                sleep(0.1)

            self.ram_safeguard_backend()
            if self.backend is None:
                continue
            self.backend()
            self.regular_can_run[0] = 1

        sleep(self.sleep_time)
        self.regular_can_run[0] = 0
        while self.regular_running[0].item() == 1:
            sleep(0.1)
        self.ram_safeguard_backend()

        if self.backend is not None:
            self.info(f"Ran Backend {self.backend.count} times before refinement!")
            if self.backend.do_refinement:
                with self.video.get_lock():
                    t_end = self.video.counter.value
                self.backend.info(f"Optimize full map: [0, {t_end}]!")
                for _ in range(2):
                    self.backend.optimizer.dense_ba(t_start=0, t_end=t_end, steps=6)
            del self.backend
            torch.cuda.empty_cache()
            gc.collect()

        self._inc(self.all_finished)
        self.info("Backend done!")
        self.regular_can_run[0] = 1

    def regular_frame_tracking(self, rank: int, stream, batch_size: int = 8) -> None:
        """Track all frames in batches while the key frame tracking runs. Each batch is optimized against a filtered
        copy of the current key frame graph, and the poses and depth maps are handed to the mapping processes."""
        self.info("Regular frame tracking thread started!")
        self._inc(self.all_triggered)
        while self.regular_triggered[0].item() < 1:
            pass

        def track_batch(begin_idx: int) -> None:
            while self.regular_can_run[0].item() < 1:
                sleep(0.1)
            self.regular_running[0] = 1
            video = deepcopy(self.video)
            video.filter_map(**self.filter_params)
            tracker = RegularFrameTracker(self.net, video, self.filter_params, device=self.device)
            est_w2c, tstamps = tracker(stream, begin_idx=begin_idx, batch_size=batch_size)
            est_c2w = est_w2c.inv().matrix().cpu().numpy()
            self.est_depths_ls.extend(tracker.est_depths)
            self.est_depths_clean_ls.extend(tracker.est_depths_clean)
            self.est_c2w_ls.extend([est_c2w[i] for i in range(est_c2w.shape[0])])
            self.tstamps_ls.extend(tstamps)
            del tracker, video
            torch.cuda.empty_cache()
            self.regular_running[0] = 0

        # Follow the key frame tracking with a lag of regular_start frames ...
        for timestamp in range(len(stream)):
            stream[timestamp]  # keeps pace with the key frame tracking
            if timestamp >= self.regular_start and (timestamp - self.regular_start) % batch_size == 0:
                track_batch(timestamp - self.regular_start)
        # ... and track the remaining frames after the final global bundle adjustment
        for idx in range(len(stream) - self.regular_start, len(stream)):
            if idx % batch_size == 0:
                track_batch(idx)

        self._inc(self.all_finished)
        self.info("Regular frame tracking done!")

    def gaussian_mapping(self, rank: int, stream, worker_id: int = 0, num_workers: int = 1, device=None) -> None:
        """Gaussian mapping. The mapping frames are mapped independently, so they can be distributed over several
        GPUs: worker `worker_id` maps the frames {k * map_every | k % num_workers == worker_id}."""
        from .mapping.mapper import Mapper

        device = device if device is not None else self.device
        torch.cuda.set_device(torch.device(device))
        self.info(f"Gaussian mapping started! (worker {worker_id + 1}/{num_workers} on {device})")
        self._inc(self.all_triggered)

        mapper = Mapper(self.mapping_cfg, stream, self.intrinsics, self.est_c2w_ls, self.est_depths_ls,
                        self.est_depths_clean_ls)
        while self.regular_triggered[0].item() < 1 or len(self.est_c2w_ls) == 0:
            sleep(0.01)
        sleep(10.0)

        t0, busy, n_frames = perf_counter(), 0.0, 0
        frame_ids = list(range(0, len(stream), self.mapping_cfg["map_every"]))[worker_id::num_workers]
        for frame_id in frame_ids:
            while len(self.est_c2w_ls) <= frame_id:
                sleep(0.1)
            t = perf_counter()
            gaussian_model = mapper.map_frame(frame_id)
            torch.save(gaussian_model.capture_dict(), os.path.join(self.submap_dir, f"{frame_id:06d}.ckpt"))
            torch.cuda.synchronize(device)
            busy += perf_counter() - t
            n_frames += 1

        suffix = "" if num_workers == 1 else f"_w{worker_id}"
        with open(os.path.join(self.output, f"timing_mapping{suffix}.txt"), "w") as f:
            f.write(f"device {device}\nframes {n_frames}\nwall_seconds {perf_counter() - t0:.3f}\n"
                    f"busy_seconds {busy:.3f}\nmapping_fps_busy {n_frames / max(busy, 1e-9):.4f}\n"
                    f"max_mem_allocated_GiB {torch.cuda.max_memory_allocated(device) / 1024**3:.3f}\n")
        self.info(f"Gaussian mapping done! (worker {worker_id + 1}/{num_workers})")
        self._inc(self.all_finished)

    def _mapping_processes(self, stream) -> List[mp.Process]:
        """One mapping process on `device`, or one per GPU in cfg.mapping_devices."""
        devs = self.cfg.get("mapping_devices", None)
        if not devs:
            return [mp.Process(target=self.gaussian_mapping, args=(2, stream), name="Gaussian Mapping")]
        devs = [d if isinstance(d, str) else f"cuda:{d}" for d in devs]
        return [
            mp.Process(target=self.gaussian_mapping, args=(2, stream, w, len(devs), d), name=f"Gaussian Mapping {w}")
            for w, d in enumerate(devs)
        ]

    def evaluate(self, stream) -> None:
        """ATE of the final trajectory, the online trajectory and the key frames, and the rendering quality."""
        eval_dir = os.path.join(self.output, "evaluation")
        os.makedirs(eval_dir, exist_ok=True)

        if stream.poses is not None:
            gt_c2w = np.stack(stream.poses).astype(np.float64)
            # Final trajectory: all frames re-estimated against the final key frame graph
            est_w2c, tstamps = PoseTrajectoryFiller(self.net, self.video, self.device)(stream)
            evaluate_trajectory(est_w2c.inv().matrix().cpu().numpy(), gt_c2w[tstamps], tstamps, eval_dir, "final")
            # Online trajectory of the regular frame tracking (the poses used for mapping)
            tstamps = list(self.tstamps_ls)
            evaluate_trajectory(np.stack(list(self.est_c2w_ls)), gt_c2w[tstamps], tstamps, eval_dir, "online")
            # Key frames
            n_kf = self.video.counter.value
            kf_tstamps = self.video.timestamp[:n_kf].int().cpu().tolist()
            est_kf = SE3(self.video.poses[:n_kf]).inv().matrix().cpu().numpy()
            evaluate_trajectory(est_kf, gt_c2w[kf_tstamps], kf_tstamps, eval_dir, "keyframes")
        else:
            self.info("No ground truth poses: skipping the trajectory evaluation.")

        evaluate_rendering(stream, self.submap_dir, list(self.est_c2w_ls), self.intrinsics, eval_dir, self.device)

    def run(self, stream) -> None:
        processes = [
            mp.Process(target=self.tracking, args=(0, stream, self.sema_backend), name="Frontend Tracking"),
            mp.Process(target=self.global_ba, args=(1, self.sema_backend), name="Backend"),
            *self._mapping_processes(stream),
            mp.Process(target=self.regular_frame_tracking, args=(3, stream), name="Regular Frame Tracking"),
        ]
        self.num_running_thread[0] += len(processes)
        for p in processes:
            p.start()

        start_time = perf_counter()
        while self.all_finished < self.num_running_thread:
            failed = [p for p in processes if p.exitcode not in (None, 0)]
            if failed:  # stop instead of waiting forever for a crashed process
                for p in processes:
                    p.terminate()
                raise RuntimeError(f"Process '{failed[0].name}' exited with code {failed[0].exitcode}")
            sleep(0.1)
        elapsed = perf_counter() - start_time
        self.info(f"Total time elapsed: {elapsed / 60:.2f} minutes, {len(stream) / elapsed:.2f} FPS")

        if self.cfg.get("evaluate", True):
            self.evaluate(stream)
        for p in processes:
            p.terminate()
            p.join()
        self.info("Done!")
