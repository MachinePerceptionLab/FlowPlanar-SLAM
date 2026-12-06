import gc

import numpy as np
import torch

from .modules import CorrBlock, AltCorrBlock
from .geom import projective_ops as pops

EPS = 1e-7

class FactorGraph:
    """Graph of frames connected by edges (i, j). Each edge carries a flow-prior correspondence target and confidence
    weights, which are refined by the update operator and used in dense bundle adjustment."""

    def __init__(
        self,
        video,
        update_op,
        device: str = "cuda:0",
        corr_impl: str = "volume",
        max_factors: float = -1.0,
        upsample: bool = False,
        max_distance: int = 200,
    ):
        self.video = video
        self.update_op = update_op
        self.device = device
        self.max_factors = max_factors
        self.corr_impl = corr_impl
        self.upsample = upsample
        # Max. distance between frames to consider adding edges
        self.max_distance = max_distance

        # operator at 1/8 resolution
        self.ht = ht = video.ht // 8
        self.wd = wd = video.wd // 8

        self.coords0 = pops.coords_grid(ht, wd, device)  # [ht, wd, 2]
        self.ii = torch.tensor([], dtype=torch.long, device=device)
        self.jj = torch.tensor([], dtype=torch.long, device=device)
        self.age = torch.tensor([], dtype=torch.long, device=device)

        self.corr, self.net, self.inp = None, None, None
        self.damping = 1e-6 * torch.ones_like(self.video.disps)

        self.target = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

        # inactive factors
        self.ii_inac = torch.tensor([], dtype=torch.long, device=device)
        self.jj_inac = torch.tensor([], dtype=torch.long, device=device)
        self.target_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)
        self.weight_inac = torch.zeros([1, 0, ht, wd, 2], device=device, dtype=torch.float)

    def __filter_repeated_edges(self, ii, jj):
        keep = torch.zeros(ii.shape[0], dtype=torch.bool, device=ii.device)
        eset = set(
            [(i.item(), j.item()) for i, j in zip(self.ii, self.jj)]
            + [(i.item(), j.item()) for i, j in zip(self.ii_inac, self.jj_inac)],
        )
        for k, (i, j) in enumerate(zip(ii, jj)):
            keep[k] = (i.item(), j.item()) not in eset
        return ii[keep], jj[keep]

    def clear_edges(self):
        self.rm_factors(self.ii >= 0)
        self.net = None
        self.inp = None

    @torch.cuda.amp.autocast(enabled=True)
    def add_factors(self, ii, jj, remove=False):
        """add edges to factor graph"""
        if not isinstance(ii, torch.Tensor):
            ii = torch.tensor(ii, dtype=torch.long, device=self.device)
        if not isinstance(jj, torch.Tensor):
            jj = torch.tensor(jj, dtype=torch.long, device=self.device)

        # remove duplicate edges
        ii, jj = self.__filter_repeated_edges(ii, jj)
        if ii.shape[0] == 0:
            return

        # place limit on number of factors
        if (
            self.max_factors > 0
            and self.ii.shape[0] + ii.shape[0] > self.max_factors
            and self.corr is not None
            and remove
        ):
            ix = torch.arange(len(self.age), device=self.device)[
                torch.argsort(self.age, descending=False).to(self.device)
            ]
            self.rm_factors(ix >= self.max_factors - ii.shape[0], store=True)

        net = self.video.nets[ii].to(self.device).unsqueeze(dim=0)

        # correlation volume for new edges
        if self.corr_impl == "volume":
            fmap1 = self.video.fmaps[ii, 0].to(self.device).unsqueeze(dim=0)  # [1, num, channel, height, width]
            fmap2 = self.video.fmaps[jj, 0].to(self.device).unsqueeze(dim=0)
            corr = CorrBlock(fmap1, fmap2)
            self.corr = corr if self.corr is None else self.corr.cat(corr)

            inp = self.video.inps[ii].to(self.device).unsqueeze(dim=0)
            self.inp = inp if self.inp is None else torch.cat([self.inp, inp], dim=1)

        with torch.cuda.amp.autocast(enabled=False):
            target, _ = self.video.reproject(ii, jj)  # [1, num, height, width, 2]
            weight = torch.zeros_like(target)

        self.ii = torch.cat([self.ii, ii], dim=0)
        self.jj = torch.cat([self.jj, jj], dim=0)
        self.age = torch.cat([self.age, torch.zeros_like(ii)], dim=0)

        # reprojection factors
        self.net = net if self.net is None else torch.cat([self.net, net], dim=1)
        self.target = torch.cat([self.target, target], dim=1)
        self.weight = torch.cat([self.weight, weight], dim=1)

    @torch.cuda.amp.autocast(enabled=True)
    def rm_factors(self, mask, store=False):
        """drop edges from factor graph"""
        # store estimated factors
        if store:
            self.ii_inac = torch.cat([self.ii_inac, self.ii[mask]], dim=0)
            self.jj_inac = torch.cat([self.jj_inac, self.jj[mask]], dim=0)
            self.target_inac = torch.cat([self.target_inac, self.target[:, mask]], dim=1)
            self.weight_inac = torch.cat([self.weight_inac, self.weight[:, mask]], dim=1)

        self.ii = self.ii[~mask]
        self.jj = self.jj[~mask]
        self.age = self.age[~mask]
        if self.corr_impl == "volume":
            self.corr = self.corr[~mask]
        if self.net is not None:
            self.net = self.net[:, ~mask]
        if self.inp is not None:
            self.inp = self.inp[:, ~mask]
        self.target = self.target[:, ~mask]
        self.weight = self.weight[:, ~mask]

    @torch.cuda.amp.autocast(enabled=True)
    def rm_keyframe(self, ix):
        """Remove key frame ix (too little motion) by shifting the next key frame into its place."""
        with self.video.get_lock():
            for attr in ["timestamp", "images", "mapping_dirty", "poses", "disps", "disps_up", "disps_sens",
                         "intrinsics", "disps_clean", "nets", "inps", "fmaps"]:
                buf = getattr(self.video, attr)
                buf[ix] = buf[ix + 1]

        m = (self.ii_inac == ix) | (self.jj_inac == ix)
        self.ii_inac[self.ii_inac >= ix] -= 1
        self.jj_inac[self.jj_inac >= ix] -= 1
        if torch.any(m):
            self.ii_inac = self.ii_inac[~m]
            self.jj_inac = self.jj_inac[~m]
            self.target_inac = self.target_inac[:, ~m]
            self.weight_inac = self.weight_inac[:, ~m]

        m = (self.ii == ix) | (self.jj == ix)
        self.ii[self.ii >= ix] -= 1
        self.jj[self.jj >= ix] -= 1
        self.rm_factors(m, store=False)

    def add_neighborhood_factors(self, t0: int, t1: int, r: int = 3) -> None:
        """add edges between neighboring frames within radius r"""
        ii, jj = torch.meshgrid(torch.arange(t0, t1), torch.arange(t0, t1), indexing="ij")
        ii = ii.reshape(-1).to(dtype=torch.long, device=self.device)
        jj = jj.reshape(-1).to(dtype=torch.long, device=self.device)
        keep = ((ii - jj).abs() > 0) & ((ii - jj).abs() <= r)
        self.add_factors(ii[keep], jj[keep])

    def add_proximity_factors(self, t0=0, t1=0, rad=2, nms=2, beta=0.25, thresh=16.0, remove=False, max_t=None):
        """Add edges between frames within a temporal radius rad, and between frames whose flow distance is below
        thresh (with non-maximum suppression nms)."""
        with self.video.get_lock():
            t = max_t if max_t is not None else self.video.counter.value
        ilen, jlen = t - t0, t - t1
        ii, jj = torch.meshgrid(torch.arange(t0, t), torch.arange(t1, t), indexing="ij")
        ii = ii.reshape(-1)
        jj = jj.reshape(-1)

        d = self.video.distance(ii, jj, beta=beta)
        d[ii - rad < jj] = np.inf
        d[d > self.max_distance] = np.inf
        d = d.reshape(ilen, jlen)

        # NMS suppresses neighboring edges around existing ones
        ii1 = torch.cat([self.ii, self.ii_inac], dim=0)
        jj1 = torch.cat([self.jj, self.jj_inac], dim=0)
        for i, j in zip(ii1.cpu().numpy(), jj1.cpu().numpy()):
            if (t0 <= i < t) and (t1 <= j < t):
                di, dj = i - t0, j - t1
                d[di, dj] = np.inf
                d[max(0, di - nms) : min(ilen, di + nms + 1), max(0, dj - nms) : min(jlen, dj + nms + 1)] = np.inf

        es = []
        # always build edges within the temporal radius [i - rad, i)
        for i in range(t0, t):
            for j in range(max(i - rad, 0), i):
                es.append((i, j))
                es.append((j, i))
                di, dj = i - t0, j - t1
                d[di, dj] = np.inf
                d[max(0, di - nms) : min(ilen, di + nms + 1), max(0, dj - nms) : min(jlen, dj + nms + 1)] = np.inf

        # add the remaining edges from small to large flow distance
        vals, ix = torch.sort(d.reshape(-1), descending=False)
        ix = ix[vals <= thresh].tolist()
        while len(ix) > 0:
            k = ix.pop(0)
            di, dj = k // jlen, k % jlen
            if d[di, dj].item() > thresh:
                continue
            if len(es) > self.max_factors:
                break
            i, j = ii[k], jj[k]
            es += [(i, j), (j, i)]
            d[max(0, di - nms) : min(ilen, di + nms + 1), max(0, dj - nms) : min(jlen, dj + nms + 1)] = np.inf

        ii, jj = torch.tensor(es, device=self.device).unbind(dim=-1)
        self.add_factors(ii, jj, remove)
        return len(self.ii)

    @torch.cuda.amp.autocast(enabled=True)
    def update(self, t0=None, t1=None, iters=4, use_inactive=False, lm=1e-4, ep=0.1, motion_only=False):
        """run update operator on factor graph"""
        # motion features
        with torch.cuda.amp.autocast(enabled=False):
            coords1, mask = self.video.reproject(self.ii, self.jj)
            motion = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
            motion = motion.permute(0, 1, 4, 2, 3).clamp(-64.0, 64.0)

        # correlation features
        corr = self.corr(coords1)
        self.net, delta, weight, damping, upmask = self.update_op(self.net, self.inp, corr, motion, self.ii, self.jj)

        if t0 is None:
            t0 = max(1, self.ii.min().item() + 1)
        t0 = max(1, t0)  # Always fix the first pose in the video!
        if t1 is None:
            t1 = max(self.ii.max().item(), self.jj.max().item()) + 1

        with torch.cuda.amp.autocast(enabled=True):
            self.target = coords1 + delta.float()  # Eq. 1: refined correspondence
            self.weight = weight.float()

            ht, wd, _ = self.coords0.shape
            self.damping[torch.unique(self.ii, sorted=True)] = damping

            if use_inactive:
                m = (self.ii_inac >= t0 - 3) & (self.jj_inac >= t0 - 3)
                ii = torch.cat([self.ii_inac[m], self.ii], dim=0)
                jj = torch.cat([self.jj_inac[m], self.jj], dim=0)
                target = torch.cat([self.target_inac[:, m], self.target], dim=1)
                weight = torch.cat([self.weight_inac[:, m], self.weight], dim=1)
            else:
                ii, jj, target, weight = self.ii, self.jj, self.target, self.weight

            damping_index = torch.arange(t0, t1).long().to(ii.device)
            damping_index = torch.unique(torch.cat([damping_index, ii], dim=0), sorted=True)
            damping = 0.2 * self.damping[damping_index].contiguous() + EPS

            target = target.view(-1, ht, wd, 2).permute(0, 3, 1, 2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0, 3, 1, 2).contiguous()

            self.video.ba(target, weight, damping, ii, jj, t0, t1, iters, lm, ep, motion_only)

            if self.upsample:
                self.video.upsample(torch.unique(self.ii, sorted=True), upmask)

        self.age += 1

    @torch.cuda.amp.autocast(enabled=False)
    def update_lowmem(self, t0=None, t1=None, iters=8, steps=2, max_t=None, lm: float = 5e-5, ep: float = 5e-2,
                      motion_only=False):
        """run update operator on factor graph - reduced memory implementation (global bundle adjustment)"""
        with self.video.get_lock():
            cur_t = self.video.counter.value

        sel_index = torch.arange(0, cur_t + 2)
        num, rig, ch, ht, wd = self.video.fmaps[sel_index].shape
        corr_op = AltCorrBlock(self.video.fmaps[sel_index].view(1, num * rig, ch, ht, wd))

        if t0 is None:  # the first keyframe (i.e., 0) should be fixed
            t0 = max(1, self.ii.min().item() + 1)
        t0 = max(1, t0)
        if t1 is None:
            t1 = max(self.ii.max().item(), self.jj.max().item()) + 1

        for step in range(steps):
            with torch.cuda.amp.autocast(enabled=False):
                coords1, mask = self.video.reproject(self.ii, self.jj)
                motion = torch.cat([coords1 - self.coords0, self.target - coords1], dim=-1)
                motion = motion.permute(0, 1, 4, 2, 3).clamp(-64.0, 64.0)

            s = 13  # This is 8 in original DROID-SLAM implementation
            for i in range(self.ii.min(), self.ii.max() + 1, s):
                v = (self.ii >= i) & (self.ii < i + s)
                if v.sum() < 1:
                    continue
                iis = self.ii[v]
                jjs = self.jj[v]
                corr1 = corr_op(coords1[:, v], rig * iis, rig * jjs + (iis == jjs).long())

                with torch.cuda.amp.autocast(enabled=True):
                    net, delta, weight, damping, upmask = self.update_op(
                        self.net[:, v], self.video.inps[None, iis], corr1, motion[:, v], iis, jjs
                    )
                    if self.upsample:
                        self.video.upsample(torch.unique(iis, sorted=True), upmask)

                self.net[:, v] = net
                self.target[:, v] = coords1[:, v] + delta.float()
                self.weight[:, v] = weight.float()
                self.damping[torch.unique(iis, sorted=True)] = damping

            del corr1, coords1, delta, upmask
            torch.cuda.empty_cache()
            gc.collect()

            damping_index = torch.arange(t0, t1).long().to(self.ii.device)
            damping_index = torch.unique(torch.cat([damping_index, self.ii], dim=0), sorted=True)
            damping = 0.2 * self.damping[damping_index].contiguous() + EPS

            target = self.target.view(-1, ht, wd, 2).permute(0, 3, 1, 2).contiguous()
            weight = self.weight.view(-1, ht, wd, 2).permute(0, 3, 1, 2).contiguous()

            # dense bundle adjustment, fix the first keyframe, while optimize within [1, t]
            self.video.ba(target, weight, damping, self.ii, self.jj, t0, t1, iters, lm, ep, motion_only)
