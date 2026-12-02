<div align="center">

# Bridging the Thermal Gap: Data-Model Collaborative Transfer for Infrared Perception

**Zhu Liu · Qilong Zhao · Zhirui Fang · Benzhuang Zhang · Jinyuan Liu · Risheng Liu**

[![Paper](https://img.shields.io/badge/Journal-IEEE%20TPAMI-2563EB?style=for-the-badge)](#citation)
[![Tasks](https://img.shields.io/badge/Tasks-4-0891B2?style=for-the-badge)](#task-modules)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge)](#method-overview)
[![Artifacts](https://img.shields.io/badge/Artifacts-Code%20%26%20Checkpoints-7C3AED?style=for-the-badge)](#checkpoints-and-releases)

**A data-model collaborative framework for robust infrared visual perception.**

[Method](#method-overview) · [Tasks](#task-modules) · [Results](#reported-results) · [Setup](#setup) · [Checkpoints](#checkpoints-and-releases) · [Citation](#citation)

</div>

## Method overview

Infrared perception must handle low contrast, blur, sensor and optical noise, and changes in resolution. DMCT couples training-data construction with model transfer through four components:

- **Task-responsive data generation** learns weights over plausible infrared imaging variations to construct informative observations.
- **Formation-guided representation** derives complementary structure-dominant and response-detail cues from thermal images.
- **Thermal-aware model transfer** uses these cues to condition lightweight adapters while keeping the foundation-model backbone frozen.
- **Single-loop collaborative optimization** updates data generation and model transfer together without repeated inner-loop convergence.

The framework is evaluated on four peer tasks: infrared image enhancement, thermal depth estimation, small-target detection, and semantic segmentation.

<p align="center">
  <img src="assets/infrared_data_wall.png" alt="Infrared scenes and DMCT results for enhancement, depth estimation, small-target detection, and semantic segmentation" width="100%">
</p>
<p align="center"><sub>Infrared inputs · DMCT · enhancement · depth estimation · detection · segmentation</sub></p>

<p align="center">
  <img src="assets/framework_overview.png" alt="Overview of the data-model collaborative transfer framework" width="96%">
</p>
<p align="center"><sub>Task-responsive data generation · formation-guided representation · thermal-aware transfer</sub></p>

## Task modules

Each task has its own source folder, documentation, and artifact notes. Dataset images and masks are obtained from their providers unless noted otherwise.

| Task | Implementation | Included materials | Task page |
|:--|:--|:--|:--|
| **Infrared image enhancement** | DEAL-PAMI | Training, inference, and evaluation code; configs; two task checkpoints tracked with Git LFS. | [`tasks/infrared_image_enhancement/`](tasks/infrared_image_enhancement/) |
| **Thermal depth estimation** | MonoTher-Depth | Model and training/evaluation code; configs; MS2 split lists; checkpoint restoration utility. | [`tasks/depth_estimation/`](tasks/depth_estimation/) |
| **Small-target detection** | DMCT detector | Detector, NG/bilevel modules, dataset adapters, scripts, fixed split manifests, and run metadata. | [`tasks/small_target_detection/`](tasks/small_target_detection/) |
| **Semantic segmentation** | FMB Earth-Adapter | Adapter implementation, configs, training/evaluation utilities, and checkpoint records. | [`tasks/semantic_segmentation/`](tasks/semantic_segmentation/) |

See [`tasks/README.md`](tasks/README.md) for the repository map and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for bundled dependencies and their licenses.

## Reported results

The task results below are summarized from the final paper. Each task uses its own evaluation protocol and metrics.

### Infrared image enhancement

| Evaluation | LPIPS ↓ | MUSIQ ↑ | CL-IQA ↑ | MANIQA ↑ | FID ↓ |
|:--|--:|--:|--:|--:|--:|
| Stripe removal, moderate | **0.1238** | **49.66** | **0.2491** | **0.2657** | **43.01** |
| Stripe removal, severe | **0.2020** | **49.46** | **0.2512** | **0.2745** | **70.81** |
| Super-resolution, ×2 | **0.1957** | **49.59** | **0.2735** | **0.2911** | **66.61** |
| Super-resolution, ×4 | **0.2111** | **49.90** | **0.2877** | **0.3008** | **71.97** |

### Thermal depth estimation

MS2 thermal-depth results under motion blur:

| δ < 1.25 ↑ | δ < 1.25² ↑ | δ < 1.25³ ↑ | Abs Rel ↓ | RMSE ↓ | Log10 ↓ | RMSE log ↓ | SILog ↓ | Sq Rel ↓ |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **0.8849** | **0.9937** | **0.9997** | **0.1117** | **3.6234** | **0.0469** | **0.1384** | **12.3091** | **0.4776** |

### Small-target detection

| Dataset | mIoU | F1 | Pd | Fa (×10⁻⁶) |
|:--|--:|--:|--:|--:|
| NUDT-SIRST | **95.26** | 97.57 | 99.26 | 0.64 |
| IRSTD-1K | **66.40** | 79.81 | 92.26 | 20.19 |
| IRSTDID-SKY | **72.65** | 84.16 | 98.72 | 0.79 |
| Overall | **78.10** | 87.18 | 96.75 | 7.43 |

<p align="center"><img src="assets/results_overview.svg" alt="Reported results for small-target detection and FMB semantic segmentation" width="100%"></p>

### Semantic segmentation

| FMB evaluation setting | mIoU (%) |
|:--|--:|
| ×2 scaling factor | **52.03** |
| ×4 scaling factor | **51.13** |
| Moderate stripe noise | **50.93** |
| Severe stripe noise | **50.56** |

## Checkpoints and releases

Checkpoint distribution is organized by task. One public GitHub Release currently groups the small-target and FMB segmentation archives; enhancement checkpoints are in the repository through Git LFS, while the depth checkpoints are listed in the task inventory and are not Release assets.

| Task | Public checkpoint location | Inventory / integrity information |
|:--|:--|:--|
| **Infrared image enhancement** | Two `.pth` task checkpoints in [`tasks/infrared_image_enhancement/DEAL_PAMI/checkpoints/`](tasks/infrared_image_enhancement/DEAL_PAMI/checkpoints/) via Git LFS. | [`DEAL_PAMI/CHECKPOINTS.md`](tasks/infrared_image_enhancement/DEAL_PAMI/CHECKPOINTS.md) lists file sizes and SHA-256 values. |
| **Thermal depth estimation** | Two checkpoints are published in the [Thermal Depth Estimation Checkpoints Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/depth-estimation-checkpoints-2026-12-02), as four verified parts. | [`tasks/depth_estimation/release_support/`](tasks/depth_estimation/release_support/) includes the restore script, part manifest, original-file SHA-256 values, and attribution notes. |
| **Small-target detection** | Five task archives are in the [Ours Checkpoints and Run Records Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/ours-checkpoints-2026-11-12). | The Release includes a per-file manifest and run records; package links are listed in [`CHECKPOINT_RELEASE_NOTES.md`](CHECKPOINT_RELEASE_NOTES.md). |
| **Semantic segmentation** | Three FMB archives are in the [Ours Checkpoints and Run Records Release](https://github.com/QilongZhao-86/DMCT_InfraredVision/releases/tag/ours-checkpoints-2026-11-12). | Package links and recorded evaluations are listed in [`CHECKPOINT_RELEASE_NOTES.md`](CHECKPOINT_RELEASE_NOTES.md) and [`MODEL_CHECKPOINTS.md`](MODEL_CHECKPOINTS.md). |

The Ours Release manifest contains 39 checkpoint files across eight packages (five detection and three segmentation packages). The separate depth Release contains two model files, distributed as four parts. See [`MODEL_CHECKPOINTS.md`](MODEL_CHECKPOINTS.md) for task-level records and [`CHECKPOINT_SHA256SUMS.txt`](CHECKPOINT_SHA256SUMS.txt) for the repository's standalone checksum list.

## Setup

The task folders contain their own environment files, configuration templates, and usage notes. Start with the matching task page and set dataset, pretrained-weight, and output paths for the machine running the code. Dataset images and foundation-model weights are not bundled unless explicitly listed in the checkpoint table.

| Task | Start here |
|:--|:--|
| Infrared image enhancement | [`tasks/infrared_image_enhancement/README.md`](tasks/infrared_image_enhancement/README.md) |
| Thermal depth estimation | [`tasks/depth_estimation/README.md`](tasks/depth_estimation/README.md) |
| Small-target detection | [`tasks/small_target_detection/README.md`](tasks/small_target_detection/README.md) |
| Semantic segmentation | [`tasks/semantic_segmentation/README.md`](tasks/semantic_segmentation/README.md) |

Shared environment and dataset guidance: [`ENVIRONMENT.md`](ENVIRONMENT.md) · [`DATASETS.md`](DATASETS.md).

## Citation

Zhu Liu, Qilong Zhao, Zhirui Fang, Benzhuang Zhang, Jinyuan Liu, and Risheng Liu, “Bridging the Thermal Gap: Data-Model Collaborative Transfer for Infrared Perception,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*.

## License and third-party code

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the task-specific license files for third-party terms.
