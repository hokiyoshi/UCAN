<p align="center">
  <h1 align="center">
<img width="200" src="figs/logo.png"> <br>
 UCAN: Unified Convolutional Attention Network  <br>  for Expansive Receptive Fields in Lightweight Super-Resolution</h1>
  <p align="center">
    Cao Thien Tan<sup>1,2,3</sup>
    ·
    Phan Thi Thu Trang <sup>3,5</sup>
    ·
    Do Nghiem Duc</a><sup>6</sup>
    ·
    Ho Ngoc Anh</a><sup>5</sup>
    ·
    Hanyang Zhuang</a><sup>4</sup>
    . <br>
    Nguyen Duc Dung</a><sup>2</sup>
  </p>
  <p align="center">
    <sup>1</sup>Ho Chi Minh City Open University &nbsp; &nbsp;   <sup>2</sup>AI Tech Lab, Ho Chi Minh City University of Technology  <br>
    <sup>3</sup>Code Mely AI Research Team &nbsp; &nbsp; <sup>4</sup>Global College, Shanghai Jiao Tong University <br> 
    <sup>5</sup>Ha Noi University of Science and Technology &nbsp; &nbsp;  <sup>6</sup>University of Manitoba   
  </p>
  <h3 align="center">
  CVPR 2026 - Poster
  </h3>
  <h3 align="center"><a href="https://arxiv.org/abs/2603.11680">[Paper]</a> | <a href="https://github.com/hokiyoshi/UCAN/releases/tag/1.0">[Pretrained Models]</a></h3>
</p>


---

> **Abstract:** *Hybrid CNN-Transformer architectures achieve strong results in image super-resolution, but scaling attention windows or convolution kernels significantly increases computational cost, limiting deployment on resource-constrained devices. We present UCAN, a lightweight network that unifies convolution and attention to expand the effective receptive field efficiently. UCAN combines window-based spatial attention with a Hedgehog Attention mechanism to model both local texture and long-range dependencies, and introduces a distillation-based large-kernel module to preserve high-frequency structure without heavy computation. In addition, we employ cross-layer parameter sharing to further reduce complexity. On Manga109 (4×), UCAN-L achieves 31.63 dB PSNR with only 48.4G MACs, surpassing recent lightweight models. On BSDS100, UCAN attains 27.79 dB, outperforming methods with significantly larger models. Extensive experiments show that UCAN achieves a superior trade-off between accuracy, efficiency, and scalability, making it well-suited for practical high-resolution image restoration.* 

## 📑 Contents

- [News](#-news)
- [Setup](#-setup)
- [Datasets](#-datasets)
- [Models](#-models)
- [Training](#-training)
- [Testing](#-testing)
- [Results](#-results)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)

## 🔥 News
- 2026-12: UCAN-L code and a faster inference mode (`fast`) are added.
- 2026-02: 🎉UCAN is accepted by CVPR 2026! This repo is released.

## 🛠️ Setup

- Python 3.10+
- PyTorch 2.0+ + Torchvision 0.15+
- NVIDIA GPU + [CUDA](https://developer.nvidia.com/cuda-downloads)

```bash
git clone https://github.com/hokiyoshi/UCAN.git
conda create -n UCAN python=3.10
conda activate UCAN
pip install -r requirements.txt
python setup.py develop
```

## 🗃️ Datasets

Training and testing sets can be downloaded as follows:

| Training Set                                                 |                         Testing Set                          |                        Visual Results                        |            Log             |             Weight             |
| :-----------------------------------------------------------: | :----------------------------------------------------------: | :----------------------------------------------------------: | :----------------------------------------------------------: |:----------------------------------------------------------: |
| [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (800 training images, 100 validation images) [organized training dataset DIV2K: [One Drive](https://1drv.ms/u/c/de821e161e64ce08/Eb1dyRMuCJBGjmtUUJd1j2EBbDhcSyHBYqUeqKjhuPb49Q?e=3RMxbs)] | Set5 + Set14 + BSD100 + Urban100 + Manga109 [complete testing dataset: [One Drive](https://1drv.ms/u/c/de821e161e64ce08/EUN4kTCUdBtNuvJnb2Jy3BkByBMErLIqpiQI4NG6HcAXWQ?e=3k5dGK)] | Updating | [x2](https://drive.google.com/file/d/1kFA8Tffv-7ZJIPclKoW0ATOEOUIpLF-q/view?usp=sharing), [x3](https://drive.google.com/file/d/1XbM5qYDg-C7hrvMlOGNBTR4GR2-G_hO2/view?usp=drive_link), [x4](https://drive.google.com/file/d/1ZUqvh0W42PMpRTo294d1Y3oqTS2EUH27/view?usp=sharing) | [Link](https://github.com/hokiyoshi/UCAN/releases/tag/1.0) |



## 💡 Models

| Method | #Param. (K) | MACs (G) | Dataset | PSNR (dB) | SSIM | Model Zoo |
| :----- | :---------: | :------: | :-----: | :-------: | :--: | :-------: |
| UCAN | 705 | 38.1 | Urban100 (x4) | 26.89 | 0.8097 | [GitHub Release](https://github.com/hokiyoshi/UCAN/releases/tag/1.0) |
| UCAN-L | 902 | 48.4 | Urban100 (x4) | 27.06 | 0.8134 | - |

MACs are computed for an output size of 1280x720.

UCAN has four residual groups of four HybridBlocks ([`ucan_arch.py`](basicsr/archs/ucan_arch.py)). UCAN-L has six groups of three and is built from the same blocks ([`ucan_l_arch.py`](basicsr/archs/ucan_l_arch.py)). In both, the groups work in pairs: the first group of a pair computes the attention maps and the second reuses them.

Results of both models on all benchmarks (PSNR/SSIM):

| Method | Scale | #Param. (K) | MACs (G) | Set5 | Set14 | BSDS100 | Urban100 | Manga109 |
| :----- | :---: | :---------: | :------: | :--: | :---: | :-----: | :------: | :------: |
| UCAN | x2 | 689 | 146.3 | 38.34/0.9618 | 34.27/0.9242 | 32.39/0.9025 | 33.22/0.9379 | 39.54/0.9790 |
| UCAN | x3 | 696 | 64.6 | 34.83/0.9308 | 30.72/0.8493 | 29.32/0.8121 | 29.15/0.8712 | 34.62/0.9508 |
| UCAN | x4 | 705 | 38.1 | 32.65/0.9010 | 28.95/0.7899 | 27.79/0.7454 | 26.89/0.8097 | 31.50/0.9200 |
| UCAN-L | x2 | 886 | 182.4 | 38.37/0.9619 | 34.19/0.9224 | 32.44/0.9031 | 33.39/0.9393 | 39.66/0.9789 |
| UCAN-L | x3 | 893 | 81.3 | 34.81/0.9311 | 30.75/0.8500 | 29.34/0.8127 | 29.29/0.8738 | 34.79/0.9516 |
| UCAN-L | x4 | 902 | 48.4 | 32.68/0.9015 | 28.99/0.7917 | 27.80/0.7459 | 27.06/0.8134 | 31.63/0.9212 |

## 🚀 Training

Download [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and unzip `DIV2K_train_HR.zip` and `DIV2K_train_LR_bicubic_X2.zip` (`X3`, `X4`) into `datasets/SR/DIV2K/`. The x2 model is trained from scratch. The x3 and x4 models are fine-tuned from the x2 model, which they load from `experiments/pretrained_models/` (`weight_final_x2.pth` for UCAN, `UCAN_L_x2.pth` for UCAN-L).

```bash
# UCAN, 2 GPUs, batch size 8 per GPU
torchrun --nproc_per_node=2 --master_port=4321 basicsr/train.py -opt options/Train/train_UCAN_x2.yml --launcher pytorch
torchrun --nproc_per_node=2 --master_port=4321 basicsr/train.py -opt options/Train/train_UCAN_x3.yml --launcher pytorch
torchrun --nproc_per_node=2 --master_port=4321 basicsr/train.py -opt options/Train/train_UCAN_x4.yml --launcher pytorch

# UCAN-L, 2 GPUs, batch size 8 per GPU
torchrun --nproc_per_node=2 --master_port=4321 basicsr/train.py -opt options/Train/train_UCAN_L_x2.yml --launcher pytorch
torchrun --nproc_per_node=2 --master_port=4321 basicsr/train.py -opt options/Train/train_UCAN_L_x3.yml --launcher pytorch
torchrun --nproc_per_node=2 --master_port=4321 basicsr/train.py -opt options/Train/train_UCAN_L_x4.yml --launcher pytorch

# one GPU, batch size 16
python basicsr/train.py -opt options/Train/train_UCAN_x2.yml --force_yml num_gpu=1 datasets:train:batch_size_per_gpu=16
```

The configs follow the training settings of the paper: 800K iterations for x2 and 400K for x3 and x4, Adam with a learning rate of 5e-4 halved at fixed milestones, batch size 16, 64x64 input patches, and L1, LDL and wavelet losses. Logs and checkpoints are written to `experiments/`. [`logs/train_UCAN_x2_sample.txt`](logs/train_UCAN_x2_sample.txt) is the log of a 600-iteration check run of the x2 config on two GPUs, as a sample of what training prints.

## 🧪 Testing

Place pretrained weights under `experiments/pretrained_models/`, then run:

```bash
# UCAN (weights: weight_final_x2.pth, weight_final_x3.pth, weight_final_x4.pth)
python basicsr/test.py -opt options/Test/test_UCAN_x2.yml
python basicsr/test.py -opt options/Test/test_UCAN_x3.yml
python basicsr/test.py -opt options/Test/test_UCAN_x4.yml

# UCAN-L (weights: UCAN_L_x2.pth, UCAN_L_x3.pth, UCAN_L_x4.pth)
python basicsr/test.py -opt options/Test/test_UCAN_L_x2.yml
python basicsr/test.py -opt options/Test/test_UCAN_L_x3.yml
python basicsr/test.py -opt options/Test/test_UCAN_L_x4.yml
```

### Fast inference

Both models have an optional faster inference path. It is off by default and is set with `fast` in the `network_g` section of a test config:

| `fast` | What it does |
| :----- | :----------- |
| `false` | Default path. |
| `true` | Skips the NaN/Inf checks, lets PyTorch use its fused kernel for the large-window attention and builds the position tables once per layer. No warm-up. |
| `triton` | As `true`, and compiles the network with `torch.compile`, which generates and autotunes [Triton](https://github.com/triton-lang/triton) kernels for the GPU. The compiler runs for the first two input sizes (about three to ten minutes each, longer for larger inputs), so this mode pays off when many images share a size. It falls back to `true` if Triton is not available. |

The compiled kernels are cached on disk and can take several GB. Set `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to choose where they are stored.

Time and peak GPU memory of one forward pass for a 1280x720 output, on an NVIDIA RTX 3090 with PyTorch 2.14 and Triton 3.8:

| Model | `fast` | x2 time (ms) | x2 memory (MB) | x3 time (ms) | x3 memory (MB) | x4 time (ms) | x4 memory (MB) |
| :---- | :----- | :----------: | :------------: | :----------: | :------------: | :----------: | :------------: |
| UCAN | `false` | 659 | 6893 | 294 | 3173 | 172 | 1848 |
| UCAN | `true` | 566 | 4991 | 251 | 2236 | 143 | 1406 |
| UCAN | `triton` | 287 | 3010 | 141 | 1244 | 79 | 777 |
| UCAN-L | `false` | 848 | 6423 | 381 | 2974 | 218 | 1678 |
| UCAN-L | `true` | 716 | 4019 | 319 | 1812 | 177 | 1103 |
| UCAN-L | `triton` | 407 | 2713 | 193 | 1249 | 105 | 664 |

The fast modes keep the benchmark scores. For both models at x2, x3 and x4 on the five test sets, SSIM is the same to four decimals and PSNR differs from the default path by at most 0.0006 dB; two runs of the default path differ from each other by up to 0.0004 dB. The autotuned kernels of `triton` were checked on B100 at x2 and x4. Training always uses the default path.

Comparison with other lightweight SR Transformers at x4:

<p align="center">
  <img width="720" src="figs/runtime_memory_x4.png">
</p>

Runtime and peak GPU memory at x4 for one 1280x720 output image on an NVIDIA RTX 3090. The number under each name is the PSNR on Manga109. Arrows show the change from plain PyTorch (`fast: false`) to `fast: triton`. SwinIR-light, HiT-SRF and ATD-light were run from their official code in plain PyTorch on the same GPU. PSNR values are those reported in the papers.

| Model | Time (ms) | Memory (MB) | PSNR on Manga109 (dB) |
| :---- | :-------: | :---------: | :-------------------: |
| SwinIR-light | 137 | 362 | 30.92 |
| HiT-SRF | 144 | 1343 | 31.26 |
| ATD-light | 208 | 660 | 31.48 |
| UCAN | 172 | 1848 | 31.50 |
| UCAN, `fast: triton` | 79 | 777 | 31.50 |
| UCAN-L | 218 | 1678 | 31.63 |
| UCAN-L, `fast: triton` | 105 | 664 | 31.63 |

## 📚 Results

Quantitative comparison with state-of-the-art lightweight SR methods (PSNR / SSIM), from Table 1 of the paper.

<details>
<summary>x2 (click to expand)</summary>

| Method | #Param. | MACs | Set5 | Set14 | BSDS100 | Urban100 | Manga109 |
| :----- | ------: | ---: | :--: | :---: | :-----: | :------: | :------: |
| MambaIR-light | 905K | 334.2G | 38.13 / 0.9610 | 33.95 / 0.9208 | 32.31 / 0.9013 | 32.85 / 0.9349 | 39.20 / 0.9782 |
| OmniSR | 772K | 194.5G | 38.22 / 0.9613 | 33.98 / 0.9210 | 32.36 / 0.9020 | 33.05 / 0.9363 | 39.28 / 0.9784 |
| SRFormer-light | 853K | 236.3G | 38.23 / 0.9613 | 33.94 / 0.9209 | 32.36 / 0.9019 | 32.91 / 0.9353 | 39.28 / 0.9785 |
| ATD-light | 753K | 380.0G | 38.29 / 0.9616 | 34.10 / 0.9217 | 32.39 / 0.9023 | 33.27 / 0.9375 | 39.52 / 0.9789 |
| HiT-SRF | 847K | 226.5G | 38.26 / 0.9615 | 34.01 / 0.9214 | 32.37 / 0.9023 | 33.13 / 0.9372 | 39.47 / 0.9787 |
| ASID-D8 | 732K | 190.5G | 38.32 / 0.9618 | 34.24 / 0.9232 | 32.40 / 0.9028 | 33.35 / 0.9387 | - |
| MambaIRV2-light | 774K | 286.3G | 38.26 / 0.9615 | 34.09 / 0.9221 | 32.36 / 0.9019 | 33.26 / 0.9378 | 39.35 / 0.9785 |
| RDN | 22123K | 5096.2G | 38.24 / 0.9614 | 34.01 / 0.9212 | 32.34 / 0.9017 | 32.89 / 0.9353 | 39.18 / 0.9780 |
| RCAN | 15445K | 3529.7G | 38.27 / 0.9614 | 34.12 / 0.9216 | 32.41 / 0.9027 | 33.34 / 0.9384 | 39.44 / 0.9786 |
| ESC | 947K | 592.0G | 38.35 / 0.9619 | 34.11 / 0.9223 | 32.41 / 0.9027 | 33.46 / 0.9395 | 39.54 / 0.9790 |
| **UCAN (ours)** | 689K | 146.3G | 38.34 / 0.9618 | 34.27 / 0.9242 | 32.39 / 0.9025 | 33.22 / 0.9379 | 39.54 / 0.9790 |
| **UCAN-L (ours)** | 886K | 182.4G | 38.37 / 0.9619 | 34.19 / 0.9224 | 32.44 / 0.9031 | 33.39 / 0.9393 | 39.66 / 0.9789 |

</details>

<details>
<summary>x3 (click to expand)</summary>

| Method | #Param. | MACs | Set5 | Set14 | BSDS100 | Urban100 | Manga109 |
| :----- | ------: | ---: | :--: | :---: | :-----: | :------: | :------: |
| MambaIR-light | 913K | 148.5G | 34.63 / 0.9288 | 30.54 / 0.8459 | 29.23 / 0.8084 | 28.70 / 0.8631 | 34.12 / 0.9479 |
| OmniSR | 780K | 88.4G | 34.70 / 0.9294 | 30.57 / 0.8469 | 29.28 / 0.8094 | 28.84 / 0.8656 | 34.22 / 0.9487 |
| SRFormer-light | 861K | 105.4G | 34.67 / 0.9296 | 30.57 / 0.8469 | 29.26 / 0.8099 | 28.81 / 0.8655 | 34.19 / 0.9489 |
| ATD-light | 760K | 168.0G | 34.74 / 0.9300 | 30.68 / 0.8485 | 29.32 / 0.8109 | 29.17 / 0.8709 | 34.60 / 0.9506 |
| HiT-SRF | 855K | 101.6G | 34.75 / 0.9300 | 30.61 / 0.8475 | 29.29 / 0.8106 | 28.99 / 0.8687 | 34.53 / 0.9502 |
| ASID-D8 | 739K | 86.4G | 34.84 / 0.9307 | 30.66 / 0.8491 | 29.32 / 0.8119 | 29.08 / 0.8706 | - |
| MambaIRV2-light | 781K | 126.7G | 34.71 / 0.9298 | 30.68 / 0.8483 | 29.26 / 0.8098 | 29.01 / 0.8689 | 34.41 / 0.9497 |
| RDN | 22308K | 2281.2G | 34.71 / 0.9296 | 30.57 / 0.8468 | 29.26 / 0.8093 | 28.80 / 0.8653 | 34.13 / 0.9484 |
| RCAN | 15629K | 1586.1G | 34.74 / 0.9299 | 30.65 / 0.8482 | 29.32 / 0.8111 | 29.09 / 0.8702 | 34.44 / 0.9499 |
| ESC | 955K | 267.6G | 34.84 / 0.9308 | 30.74 / 0.8493 | 29.34 / 0.8118 | 29.28 / 0.8739 | 34.66 / 0.9512 |
| **UCAN (ours)** | 696K | 64.6G | 34.83 / 0.9308 | 30.72 / 0.8493 | 29.32 / 0.8121 | 29.15 / 0.8712 | 34.62 / 0.9508 |
| **UCAN-L (ours)** | 893K | 81.3G | 34.81 / 0.9311 | 30.75 / 0.8500 | 29.34 / 0.8127 | 29.29 / 0.8738 | 34.79 / 0.9516 |

</details>

<details open>
<summary>x4 (click to expand)</summary>

| Method | #Param. | MACs | Set5 | Set14 | BSDS100 | Urban100 | Manga109 |
| :----- | ------: | ---: | :--: | :---: | :-----: | :------: | :------: |
| MambaIR-light | 924K | 84.6G | 32.42 / 0.8977 | 28.74 / 0.7847 | 27.68 / 0.7400 | 26.52 / 0.7983 | 30.94 / 0.9135 |
| OmniSR | 792K | 50.9G | 32.49 / 0.8988 | 28.78 / 0.7859 | 27.71 / 0.7415 | 26.64 / 0.8018 | 31.02 / 0.9151 |
| SRFormer-light | 873K | 62.8G | 32.51 / 0.8988 | 28.82 / 0.7872 | 27.73 / 0.7422 | 26.67 / 0.8032 | 31.17 / 0.9165 |
| ATD-light | 769K | 100.1G | 32.63 / 0.8998 | 28.89 / 0.7886 | 27.79 / 0.7440 | 26.97 / 0.8107 | 31.48 / 0.9198 |
| HiT-SRF | 866K | 58.0G | 32.55 / 0.8999 | 28.87 / 0.7880 | 27.75 / 0.7432 | 26.80 / 0.8069 | 31.26 / 0.9171 |
| ASID-D8 | 748K | 49.6G | 32.57 / 0.8990 | 28.89 / 0.7898 | 27.78 / 0.7449 | 26.89 / 0.8096 | - |
| MambaIRV2-light | 790K | 75.6G | 32.51 / 0.8992 | 28.84 / 0.7878 | 27.75 / 0.7426 | 26.82 / 0.8079 | 31.24 / 0.9182 |
| RDN | 22271K | 1309.2G | 32.47 / 0.8990 | 28.81 / 0.7871 | 27.72 / 0.7419 | 26.61 / 0.8028 | 31.00 / 0.9151 |
| RCAN | 15592K | 917.6G | 32.63 / 0.9002 | 28.87 / 0.7889 | 27.77 / 0.7436 | 26.82 / 0.8087 | 31.22 / 0.9173 |
| ESC | 968K | 149.2G | 32.68 / 0.9011 | 28.93 / 0.7902 | 27.80 / 0.7447 | 27.07 / 0.8144 | 31.54 / 0.9207 |
| **UCAN (ours)** | 705K | 38.1G | 32.65 / 0.9010 | 28.95 / 0.7899 | 27.79 / 0.7454 | 26.89 / 0.8097 | 31.50 / 0.9200 |
| **UCAN-L (ours)** | 902K | 48.4G | 32.68 / 0.9015 | 28.99 / 0.7917 | 27.80 / 0.7459 | 27.06 / 0.8134 | 31.63 / 0.9212 |

</details>

## 🙇 Citation

If you find the code helpful in your research or work, please consider citing the following paper.

```
@inproceedings{ucan2026,
  title     = {UCAN: Unified Convolutional Attention Network for Expansive Receptive Fields in Lightweight Super-Resolution},
  author    = {Cao Thien Tan and Phan Thi Thu Trang and Do Nghiem Duc and Ho Ngoc Anh and Hanyang Zhuang and Nguyen Duc Dung},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## 🥂 Acknowledgements
This work is based on [BasicSR](https://github.com/XPixelGroup/BasicSR), [HiT-SR](https://github.com/XiangZ-0/HiT-SR), [ESC](https://github.com/dslisleedh/ESC) and [MambaIRv2](https://github.com/csguoh/MambaIR). We thank them for their great work and for sharing the code.
