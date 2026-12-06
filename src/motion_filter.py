import torch
import lietorch

from .geom import projective_ops as pops
from .depth_video import DepthVideo
from .modules.corr import CorrBlock

class MotionFilter:
    """Extract features of incoming frames and add a frame as a new key frame if the flow to the last key frame is large
    enough."""

    def __init__(self, net: torch.nn.Module, video: DepthVideo, thresh: float = 2.5, device: str = "cuda:0"):
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.video = video
        self.thresh = thresh
        self.device = device
        self.count = 0

        # mean, std for image normalization
        self.MEAN = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.STDV = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    @torch.cuda.amp.autocast(enabled=True)
    def __context_encoder(self, image: torch.Tensor):
        """context features, image: [1, 1, 3, h, w] -> net, inp: [1, 128, h//8, w//8]"""
        net, inp = self.cnet(image).split([128, 128], dim=2)
        return net.tanh().squeeze(dim=0), inp.relu().squeeze(dim=0)

    @torch.cuda.amp.autocast(enabled=True)
    def __feature_encoder(self, image: torch.Tensor) -> torch.Tensor:
        """features for the correlation volume, image: [1, 1, 3, h, w] -> [1, 128, h//8, w//8]"""
        return self.fnet(image).squeeze(dim=0)

    @torch.cuda.amp.autocast(enabled=True)
    @torch.no_grad()
    def track(self, timestamp, image: torch.Tensor, intrinsic: torch.Tensor, len_stream: int):
        """main update operation - run on every frame in video"""
        scale_factor = self.video.scale_factor
        identity = lietorch.SE3.Identity(1).data.squeeze()

        _, _, imh, imw = image.shape
        ht, wd = imh // scale_factor, imw // scale_factor

        inputs = image.float().unsqueeze(dim=0).to(self.device) / 255.0
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)
        gmap = self.__feature_encoder(inputs)

        # always add the first frame
        if self.video.counter.value == 0:
            net, inp = self.__context_encoder(inputs[:, [0]])
            self.net, self.inp, self.fmap = net, inp, gmap
            self.video.append(timestamp, image[0], identity, 1.0, intrinsic, gmap, net[0], inp[0])
            return

        # approximate the flow magnitude to the last key frame with 1 update iteration
        coords0 = pops.coords_grid(ht, wd, device=self.device)[None, None]
        corr = CorrBlock(self.fmap[None, [0]], gmap[None, [0]])(coords0)
        _, delta, weight = self.update(self.net[None], self.inp[None], corr)

        # add a new key frame if there is enough motion (and always add the last frame)
        if delta.norm(dim=-1).mean().item() > self.thresh or timestamp == len_stream - 1:
            self.count = 0
            net, inp = self.__context_encoder(inputs[:, [0]])
            self.net, self.inp, self.fmap = net, inp, gmap
            self.video.append(timestamp, image[0], None, None, intrinsic, gmap, net[0], inp[0])
        else:
            self.count += 1
