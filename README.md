<p align="center">
  <img src="docs/assets/banner-anime.png" alt="EviSAM3 anime banner with a remote sensing city map and animal expert mascots" width="100%">
</p>

<h1 align="center" id="evisam3">EviSAM3</h1>

<p align="center">
  <strong>Evidence-Driven SAM3 for Referring Remote Sensing Image Segmentation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NeurIPS_2026-Accepted-6366f1?style=flat-square" alt="Accepted at NeurIPS 2026">
  <a href="#getting-started"><img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT_%2B_third_party-64748b?style=flat-square" alt="MIT and third-party licenses"></a>
</p>

<p align="center">
  <a href="mailto:wiyhduan@mail.scut.edu.cn">Yuhang Duan</a><sup>1,2,*</sup> &nbsp;·&nbsp;
  <a href="mailto:wxs@mail.dlut.edu.cn">Xiaoshuai Wu</a><sup>1,*</sup> &nbsp;·&nbsp;
  <a href="mailto:zhangcq23@mails.tsinghua.edu.cn">Chengqi Zhang</a><sup>3</sup><br>
  <a href="mailto:lujc22@mails.tsinghua.edu.cn">Jincheng Lu</a><sup>4</sup> &nbsp;·&nbsp;
  Mingwei Zhang<sup>5</sup> &nbsp;·&nbsp;
  <a href="mailto:yuliu@dlut.edu.cn">Yu Liu</a><sup>1,†</sup>
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author
</p>

<details>
<summary><strong>Author affiliations</strong></summary>

1. School of Software Technology, Dalian University of Technology, Dalian, China
2. Shien-Ming Wu School of Intelligent Engineering, South China University of Technology, Guangzhou, China
3. Department of Energy and Power Engineering, Tsinghua University, Beijing, China
4. Department of Engineering Physics, Tsinghua University, Beijing, China
5. School of Computer Science and Technology, Dalian University of Technology, Dalian, China

</details>

<p align="center">
  <a href="#overview">Overview</a> &nbsp; / &nbsp;
  <a href="#method">Method</a> &nbsp; / &nbsp;
  <a href="#results">Results</a> &nbsp; / &nbsp;
  <a href="#getting-started">Getting started</a> &nbsp; / &nbsp;
  <a href="#citation">Citation</a>
</p>

---

## Overview

**Segment the object described in words, even when the scene makes the reference ambiguous.**

Referring remote sensing image segmentation takes an overhead image and a natural language expression as input, and predicts the mask of the referred target. Descriptions such as *“the rectangular building near the big green area”* require spatial and contextual reasoning across objects with different scales and orientations.

EviSAM3 adapts SAM3 through **progressive evidence integration** and **evidence-driven expert prompting**. Visual and linguistic cues accumulate across backbone layers, then guide specialized experts to refine segmentation prompts.

<p align="center">
  <img src="docs/assets/motivation.png" alt="Spatial and scale ambiguity in referring expressions, and evidence-driven adaptation" width="100%">
</p>

| Progressive evidence | Specialized experts | Foundation model adaptation |
| :--- | :--- | :--- |
| Integrate visual and linguistic cues through a momentum-updated evidence memory. | Route evidence to experts for details, elongated structures, and clutter. | Retain the SAM3 visual backbone while learning adapters and prompt refinements. |

## Method

<p align="center">
  <img src="docs/assets/framework.png" alt="EviSAM3 architecture: BEiT3 multimodal prior, evidence integration, and expert prompting" width="100%">
</p>

### Evidence Integration Module · EIM

A BEiT3 encoder provides a multimodal prior. Evidence Rectified Adapters introduce cross-modal interactions into the SAM3 image encoder, infer new evidence, and combine it with the evidence memory through momentum updates. The accumulated evidence progressively rectifies intermediate representations.

### Evidence-Driven Mixture-of-Experts · ED-MoE

The accumulated evidence controls expert routing and prompt refinement. A shared expert provides a base prediction, while three specialized experts contribute complementary cues:

| Expert | Focus | Implementation |
| :--- | :--- | :--- |
| **Detail** | Local structures and boundaries | Depthwise convolution |
| **Elongated** | Orientation-sensitive, elongated targets | Adaptive Rotated Convolution |
| **Clutter** | Target discrimination in complex backgrounds | Normalization and pointwise convolution |

Their outputs refine dense and sparse prompts for mask decoding.

**Core implementation:** [model](models/evf_sam3.py) · [evidence and expert modules](lib/evf_modules.py) · [rotated convolution](arc/adaptive_rotated_conv.py).

## Results

### Benchmark performance (%)

| Dataset | Split | Pr@0.5 | Pr@0.9 | oIoU | mIoU |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RRSIS-D | Validation | 83.45 | 32.36 | 81.38 | 71.25 |
| **RRSIS-D** | **Test** | **82.81** | **30.82** | **80.27** | **70.65** |
| RefSegRS | Validation | 98.14 | 83.53 | 92.44 | 91.32 |
| **RefSegRS** | **Test** | **89.93** | **45.95** | **86.51** | **80.56** |

### Comparison on test splits

| Method | RRSIS-D mIoU | RefSegRS mIoU |
| :--- | ---: | ---: |
| RMSIN | 64.20 | 62.58 |
| SAM3-LoRA | 59.81 | 58.11 |
| SAM3-Adapter | 63.39 | 58.54 |
| RS2-SAM2 | 66.72 | 73.90 |
| **EviSAM3** | **70.65** | **80.56** |
| **Gain over RS2-SAM2** | **+3.93 points** | **+6.66 points** |

Pr@t measures the percentage of samples with IoU above t. mIoU averages sample IoUs. oIoU divides total intersection by total union.

### Qualitative comparison

<p align="center">
  <img src="docs/assets/qualitative.png" alt="EviSAM3, RS2-SAM2, and SAM3-LoRA on large and tiny remote sensing targets" width="100%">
</p>

<p align="center">
  <sub>Examples from the paper covering large targets, tiny structures, and ambiguous referring expressions. Ground truth is blue; predictions are red.</sub>
</p>

## Getting started

Train on Linux with CUDA and NCCL using four NVIDIA H200 GPUs and four images per GPU.

### 1. Clone and prepare the environment

```bash
git clone https://github.com/YaofireJinglian/EviSAM3-final.git
cd EviSAM3-final
conda create -n evisam3 python=3.12 -y
conda activate evisam3
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install "numpy>=1.26,<2" Pillow PyYAML tqdm einops timm==1.0.15 fairscale==0.4.13 sentencepiece pycocotools scikit-image matplotlib
```

### 2. Prepare datasets and pretrained weights

| Resource | Source | Configuration |
| :--- | :--- | :--- |
| **RRSIS-D** | [Official RMSIN repository](https://github.com/Lsan2401/RMSIN) | [RRSIS-D config](configs/evisam3/rrsisd-evf-sam3.yaml) |
| **RefSegRS** | [Official RRSIS repository](https://github.com/zhu-xlab/rrsis) · [Dataset](https://huggingface.co/datasets/JessicaYuan/RefSegRS) | [RefSegRS config](configs/evisam3/refsegrs-evf-sam3.yaml) |
| **SAM3** | [Official repository](https://github.com/facebookresearch/sam3) · [Weights](https://huggingface.co/facebook/sam3) | `sam_checkpoint` |
| **BEiT3 Large** | [Official BEiT3 repository](https://github.com/microsoft/unilm/tree/master/beit3) | `encoder_pretrained` |
| **BEiT3 tokenizer** | [Official tokenizer instructions](https://github.com/microsoft/unilm/tree/master/beit3#text-tokenizer) | `beit3_spm` |

In each YAML file, replace all occurrences of `${DATA_ROOT}` and `${CKPT_ROOT}` with the absolute paths to the data and checkpoint directories.

```text
${DATA_ROOT}/
├── RRSIS-D/
│   ├── images/rrsisd/JPEGImages/
│   └── rrsisd/
│       ├── instances.json
│       └── refs(unc).p
└── RefSegRS/
    ├── images/<id>.tif
    ├── masks/<id>.tif
    ├── output_phrase_train.txt
    ├── output_phrase_val.txt
    └── output_phrase_test.txt

${CKPT_ROOT}/
├── sam3.pt
├── beit3_large_patch16_224.pth
└── beit3.spm
```

### 3. Train

Train each model for 60 epochs with AdamW. The base learning rate is `1e-5` for RRSIS-D and `5e-5` for RefSegRS. Each parameter group uses 10% of its initial learning rate for epochs 51–60.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/rrsisd.sh 4
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/refsegrs.sh 4
```

Training saves `model_epoch_best.pth` based on validation mIoU. To resume from the latest epoch, append `--resume outputs/rrsisd_evfsam3/model_epoch_last.pth` or `--resume outputs/refsegrs_evfsam3/model_epoch_last.pth` to the corresponding command.

### 4. Evaluate

Run validation and testing with the best checkpoint for each dataset.

```bash
for split in val test; do
  CUDA_VISIBLE_DEVICES=0 bash scripts/evaluation/rrsisd.sh outputs/rrsisd_evfsam3/model_epoch_best.pth "$split"
  CUDA_VISIBLE_DEVICES=0 bash scripts/evaluation/refsegrs.sh outputs/refsegrs_evfsam3/model_epoch_best.pth "$split"
done
```

The evaluator binarizes masks at 0.5 and reports Pr@0.5 through Pr@0.9, mIoU and oIoU. Multiply the output values by 100 to obtain percentages.

## Citation

If you use EviSAM3 in your research, please cite:

```bibtex
@inproceedings{duan2026evisam3,
  title     = {{EviSAM3}: Evidence-Driven {SAM3} for Referring
               Remote Sensing Image Segmentation},
  author    = {Duan, Yuhang and Wu, Xiaoshuai and Zhang, Chengqi
               and Lu, Jincheng and Zhang, Mingwei and Liu, Yu},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgements

We thank the developers of [SAM3](https://github.com/facebookresearch/sam3), [BEiT3 / UNILM](https://github.com/microsoft/unilm/tree/master/beit3), and the RRSIS benchmark datasets for their publicly available resources.

## License

[MIT license](LICENSE) · [SAM license](models/LICENSE)

## Contact

For questions about the paper: [Yuhang Duan](mailto:wiyhduan@mail.scut.edu.cn) or [Yu Liu](mailto:yuliu@dlut.edu.cn). For code questions, please [open an issue](https://github.com/YaofireJinglian/EviSAM3-final/issues).

<p align="right"><a href="#evisam3">Back to top ↑</a></p>
