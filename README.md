<h1 align="center">RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations</h1>
<h3 align="center">Pengchong Hu · Zhizhong Han</h3>
<h3 align="center">AAAI 2027</h3>
<h3 align="center"><a href="">Paper</a> | <a href="https://machineperceptionlab.github.io/FlowPlanar-SLAM-Project/">Project Page</a></h3>

<details open="open">
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#dataset">Dataset</a></li>
    <li><a href="#run">Run</a></li>
    <li><a href="#evaluation">Evaluation</a></li>
    <li><a href="#acknowledgement">Acknowledgement</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#citation">Citation</a></li>
  </ol>
</details>

## Installation

The code was tested with Python 3.10, PyTorch 2.1.2 and CUDA 12.1 on RTX 4090 GPUs.

```bash
git clone https://github.com/MachinePerceptionLab/FlowPlanar-SLAM.git
cd FlowPlanar-SLAM

conda env create -f environment.yaml
conda activate flowplanar-slam

# Eigen (header only) for the CUDA extensions
git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git thirdparty/eigen

# droid_backends and lietorch
python setup.py install

# 2D Gaussian Splatting rasterizer (with a modified low-pass filter)
git clone https://github.com/g-truc/glm.git thirdparty/diff-surfel-rasterization/third_party/glm
pip install thirdparty/diff-surfel-rasterization --no-build-isolation
```

Download the pretrained DROID-SLAM weights [droid.pth](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view?usp=sharing) into `pretrained/`.

## Dataset

### Replica
```bash
bash scripts/download_replica.sh  # released by the authors of NICE-SLAM
```

### TUM-RGBD
```bash
bash scripts/download_tum.sh
```

### ScanNet
Follow the procedure on the [ScanNet](http://www.scan-net.org/) website and extract the color, depth and pose files from the `.sens` files with the [reader](https://github.com/ScanNet/ScanNet/tree/master/SensReader/python).

<details>
  <summary>[Directory structure of ScanNet (click to expand)]</summary>

```
  data
  └── ScanNet
      └── scans
          └── scene0000_00
              ├── color
              │   ├── 0.jpg
              │   └── ...
              ├── depth
              │   ├── 0.png
              │   └── ...
              └── pose
                  ├── 0.txt
                  └── ...
```
</details>

### ScanNet++
Follow the download and undistortion procedure of the DSLR images on the [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) website. We use the first 250 images of the train split, see `configs/data/ScanNetPP`.

<details>
  <summary>[Directory structure of ScanNet++ (click to expand)]</summary>

```
  data
  └── ScanNetPP
      └── data
          └── 2e74812d00
              └── dslr
                  ├── undistorted_images
                  ├── undistorted_depths
                  ├── nerfstudio
                  │   └── transforms_undistorted.json
                  └── train_test_lists.json
```
</details>

### KITTI
Download the [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) color images, calibration files and ground-truth poses.

<details>
  <summary>[Directory structure of KITTI (click to expand)]</summary>

```
  data
  └── KITTI
      └── 03
          ├── image_2
          ├── calib.txt
          └── pose_gt.txt  # poses/03.txt
```
</details>

## Run

### Replica
```bash
bash scripts/replica.sh
```

### TUM-RGBD
```bash
bash scripts/tum.sh
```

### ScanNet
```bash
bash scripts/scannet.sh
```

### ScanNet++
```bash
bash scripts/scannetpp.sh
```

### KITTI
```bash
bash scripts/kitti.sh
```

A single sequence can be run with, e.g.,
```bash
python run.py data=TUM_RGBD/fr1 tracking=tum mapping=tum \
  data.input_folder=data/TUM_RGBD/rgbd_dataset_freiburg1_desk \
  data.output_folder=outputs/TUM_RGBD/rgbd_dataset_freiburg1_desk
```

Since the mapping frames are mapped independently, the mapping can be distributed over several GPUs with `mapping_devices=[1,2,3]`.

## Evaluation

The tracking and rendering results are evaluated automatically at the end of each run and saved in `<output_folder>/evaluation`:

- `ate_final.json`: ATE RMSE [m] of all frames after the final global bundle adjustment (Sim(3) alignment)
- `ate_online.json`: ATE RMSE [m] of the online poses that are used for mapping
- `ate_keyframes.json`: ATE RMSE [m] of the key frames
- `rendering_metrics.json`: PSNR, MS-SSIM, LPIPS and depth L1 (after scale and shift alignment) of the mapping frames

The Gaussians of each mapping frame are saved in `<output_folder>/submaps`.

## Acknowledgement

Our code is built upon [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM), [DROID-Splat](https://github.com/ChenHoy/DROID-Splat), [DroidCalib](https://github.com/boschresearch/DroidCalib), [Gaussian-SLAM](https://github.com/VladimirYugay/Gaussian-SLAM), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting). We thank the authors for making their code available.

## License

This project is released under the [Apache License 2.0](LICENSE). The files `src/lib/droid.cpp` and `src/lib/droid_kernels.cu` are derived from [DroidCalib](https://github.com/boschresearch/DroidCalib) and remain under the [AGPL-3.0](licenses/AGPL-3.0.txt). Code from other projects keeps its original license, see [NOTICE](NOTICE) and [3rd-party-licenses.txt](3rd-party-licenses.txt).

## Citation

If you find our code or paper useful, please cite
```bibtex
@InProceedings{Hu2027flowplanar,
    author    = {Hu, Pengchong and Han, Zhizhong},
    title     = {RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations},
    booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
    year      = {2027}
}
```
