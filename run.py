import os
import random

import hydra
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from src.datasets import get_dataset
from src.slam import SLAM

def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

@hydra.main(version_base=None, config_path="./configs/", config_name="slam")
def run_slam(cfg):
    output_folder = cfg.data.output_folder
    os.makedirs(output_folder, exist_ok=True)
    with open(os.path.join(output_folder, "config.yaml"), "w") as f:
        yaml.dump(OmegaConf.to_container(cfg), f, default_flow_style=False)

    setup_seed(43)
    torch.multiprocessing.set_start_method("spawn")

    stream = get_dataset(cfg, device=cfg.device)
    print(f"Running {cfg.data.input_folder} ({len(stream)} frames)")
    slam = SLAM(cfg, stream)
    slam.run(stream)

if __name__ == "__main__":
    run_slam()
