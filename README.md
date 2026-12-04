# TopoHGNet: A Bidirectional Diagonal Graph and Prototype Hypergraph Network for Road Extraction from High-Resolution Remote Sensing Imagery

## Overview

A research framework for road network extraction and routable vector mapping from high-resolution aerial and satellite imagery. Narrow cross-sections, roadside tree canopies, high-rise cast shadows, and spectrally similar impervious surfaces make continuous street extraction difficult: local convolutional filters fragment occluded corridors, self-attention incurs quadratic memory growth on large tiles, sparse axial or single-diagonal graphs rely on zero-gradient hard thresholds, and fuzzy-clustering hypergraphs require sequential centroid updates. TopoHGNet retains a `1/8` maximum encoder stride within `2.20M` parameters (`0.91M` for `TopoHGNet-Tiny`). At shallow stages, **Bidirectional Diagonal Graph Construction (BDGC)** aggregates principal-diagonal, anti-diagonal, and orthogonal strip contexts through learnable sigmoid gates in linear time and memory. At deep stages, a single-pass **Prototype Hypergraph Block (PHB)** synthesizes soft vertex–hyperedge incidence matrices from Gram-decorrelated structural prototypes for associative spectral propagation, paired with an **Anisotropic Directional Strip Decoder (ADSD)**. The framework is evaluated across Massachusetts Roads (`1.0 m`), DeepGlobe (`0.5 m`), and four-continent SpaceNet-3 (`0.3 m`) benchmarks, as well as seamless WGS84 GeoJSON vector delivery and multi-kilometer origin–destination routing over `110.25 km²` of orthophotos.

![Overall architecture of TopoHGNet](assets/overview.png)

This project provides:

- **TopoHGNet** — A `1/8`-stride hybrid bidirectional diagonal graph and prototype hypergraph network (`topohgnet` and `topohgnet_tiny`) trained with corridor-weighted, skeleton-decoupled topology and orientation supervision.
- **Model Benchmarking** — Convolutional, Vision Transformer, vision graph, and directional road extraction baselines trained and scored under one unified protocol.
- **Topological & Stress Evaluation** — Global confusion-matrix pixel metrics alongside clDice, APLS, TOPO, and 2D digital Betti errors (`Δβ0`, `Δβ1`) across cross-sensor zero-shot transfer and canopy/shadow occlusion strata, with paired Wilcoxon signed-rank tests.
- **Data Pipeline** — Automated scripts that download, rasterize, and index Massachusetts Roads, DeepGlobe Road Extraction, and four-city SpaceNet-3 imagery into portable CSV manifests.
- **GeoJSON Vector Delivery & Routing** — Deterministic raster-to-vector graph extraction, RFC 7946 WGS84 `.geojson` export, cross-seam break analysis, and Dijkstra shortest-path routing evaluation across `0.5–2.8 km` urban trips.

## Repository Structure

```
TopoHGNet/
├── topohgnet/                    # Core models, training loop, losses, metrics and vectorization
│   ├── models/
│   │   ├── topohgnet.py          # TopoHGNet, TopoHGNet-Tiny, BDGC, PHB, ADSD and Stage-2/3 ablation blocks
│   │   └── baselines.py          # DeepLabV3+, D-LinkNet34, SGCN, SegFormer-B0, FRCFNet, MobileViG, HDRoad
│   ├── data.py                   # Manifest dataset, road-aware cropping, occlusion injection, threaded loader
│   ├── losses.py                 # BCE+Dice and hybrid topology-orientation supervision
│   ├── metrics.py                # Pixel metrics, clDice, APLS, TOPO, Betti errors, Wilcoxon test
│   ├── engine.py                 # Mixed-precision training, Gaussian sliding-window inference, profiler
│   └── vectorize.py              # Skeleton graph extraction, Douglas-Peucker GeoJSON export, OD routing
├── scripts/
│   ├── prepare_datasets.py       # Downloads, rasterizes and builds manifest.csv for all three datasets
│   ├── run_ablation.py           # 3-seed module/supervision decoupling and Stage-2/3 mechanism ablations
│   └── profile_efficiency.py     # Params, FLOPs, resolution VRAM scaling and FP16/CPU latency benchmark
├── train.py                      # Training and test-split evaluation of one model across seeds
├── eval.py                       # Re-evaluate a trained checkpoint (standard, zero-shot or occlusion)
├── export_geojson.py             # Seamless orthophoto mosaicking, RFC 7946 GeoJSON export and OD routing
├── requirements.txt              # Python package dependencies
└── assets/                       # Figures used in this README
```

## Methods

### TopoHGNet Architecture

TopoHGNet preserves `1/8` spatial resolution throughout the encoder so narrow `2–5 px` streets do not collapse below grid sampling, coupling three stages with gradient-decoupled supervision:

- **Stage-2 directional graph (`BDGC`, `H/4`):**
  - **Dual-axis diagonal anchor indexing.** Each node queries aspect-ratio-adaptive row and column anchors along both the principal (`NW–SE`) and anti-diagonal (`NE–SW`) manifolds, fused with `1×7` and `7×1` depthwise strip convolutions.
  - **Complementary soft sigmoid gating.** Step-function L1 pruning is replaced by smooth gates `g = σ(β(τ − d))` with learnable thresholds `τ` and sharpness `β`, allowing multi-hop feature interpolation across oblique canopy gaps without directional bias.
- **Stage-3 prototype hypergraph (`PHB`, `H/8`):**
  - **Gram-decorrelated prototype incidence.** Spatial and channel pre-filtering compress features to bottleneck width `K`, where `E` orthogonality-regularized structural prototypes synthesize a competitive-absolute soft incidence matrix `H` in a single forward pass.
  - **Associative spectral propagation.** Degree-normalized vertex-to-hyperedge gathering, residual hyperedge MLP mixing, and hyperedge-to-vertex broadcast run in `O(NEK)` operations with spatially gated LayerScale skip connections.
- **Stage-4 strip decoder & supervision (`ADSD`):** Multi-scale `H/8 → H/4 → H/2` skip fusion with `1×9`/`9×1` and `1×13`/`13×1` strip kernels feeds a primary road segmentation head and a stop-gradient-attenuated (`0.25 F + 0.75 sg(F)`) auxiliary skeleton head, preventing `1 px` centerline targets from eroding predicted road width.

Because `BDGC` indexes two anchors per manifold in `O(HW)` memory and `PHB` routes global context through `E = 24` prototypes rather than dense `N × N` attention matrices, full-tile inference scales linearly in GPU memory up to `2048 × 2048` while running `2.6–3.7×` faster in FP16 than iterative fuzzy-clustering hypergraphs.

### Baseline Models

| Model | `--model` | Key Characteristics |
|---|---|---|
| DeepLabV3+ | `deeplabv3p` | ResNet-50 encoder with atrous spatial pyramid pooling |
| D-LinkNet34 | `dlinknet34` | ResNet-34 encoder with cascaded dilated center block |
| SGCN | `sgcn` | Split depthwise separable convolutions with Sobel-guided graph reasoning |
| SegFormer-B0 | `segformer_b0` | Hierarchical Mix-Transformer encoder with lightweight MLP decoder |
| FRCFNet | `frcfnet` | Feature reassembly and multi-stage `1×9` / `9×1` strip context fusion |
| MobileViG | `mobilevig` | Sparse axial graph vision backbone (`SVGA`) with FPN head |
| HDRoad | `hdroad` | Hybrid squeezed axial self-attention and directional prior decoder |
| TopoHGNet-Tiny | `topohgnet_tiny` | Compact `0.91M`-parameter variant (`E = 16, K = 16`, 85.5 FPS in FP16) |
| **TopoHGNet** | `topohgnet` | Full `2.20M`-parameter hybrid `BDGC + PHB + ADSD` network (proposed) |

### Evaluation

- Global confusion-matrix pixel metrics accumulated over the full test split: Precision, Recall, F1, Road IoU, and mIoU
- Topological graph and skeleton metrics: Centerline Dice (`clDice`), bidirectional Average Path Length Similarity (`APLS`), subgraph reachability (`TOPO`), and 2D digital Betti number errors (`Δβ0` components, `Δβ1` loops)
- Stress strata: zero-shot cross-sensor transfer from `0.5 m` DeepGlobe to `1.0 m` Massachusetts and `0.3 m` SpaceNet-Shanghai, synthetic `0–40%` canopy/shadow road occlusions, and real low-luminance shadow/canopy corridors (`n = 77`)
- Operational GIS vector evaluation (`110.25 km²`): cross-seam break rate, `10 m` intersection Junction F1, simplified polyline APLS, and Dijkstra origin–destination (`OD`) route reachability and Success-weighted Path Length (`SPL`)
- Two-sided paired Wilcoxon signed-rank tests over per-tile test scores and three-seed (`42, 1024, 2025`) stability runs

## Results

Benchmark comparison across Massachusetts Roads (`1500 × 1500`, `1.0 m` GSD), SpaceNet-3 (`1300 × 1300`, `0.3 m` GSD across four cities), and DeepGlobe (`1024 × 1024`, `0.5 m` GSD). FLOPs are measured at `512 × 512`.

| Model | Params (M) | FLOPs (G) | Mass. IoU (%) | Mass. APLS (%) | Mass. TOPO (%) | SpaceNet-3 IoU (%) | SpaceNet-3 APLS (%) | DeepGlobe IoU (%) | DeepGlobe APLS (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+ | 26.68 | 36.90 | 59.97 | 71.85 | 85.87 | 36.88 | 50.47 | 53.58 | 59.54 |
| D-LinkNet34 | 31.10 | 33.59 | 61.73 | 78.02 | 87.67 | 38.36 | 55.99 | 55.73 | 62.47 |
| SGCN | 34.54 | 38.74 | 61.37 | 75.52 | 87.16 | 37.69 | 55.71 | 53.81 | 60.18 |
| SegFormer-B0 | 3.71 | 6.74 | 58.02 | 69.17 | 86.55 | 36.08 | 46.92 | 52.60 | 56.28 |
| FRCFNet | 4.40 | 25.06 | **62.33** | 79.11 | 87.23 | 38.55 | 54.36 | 54.73 | 58.14 |
| MobileViG | **0.29** | **1.16** | 60.97 | 74.59 | 86.64 | 39.92 | 56.27 | 55.04 | 59.27 |
| HDRoad | 2.94 | 9.00 | 62.22 | 75.85 | 88.16 | 40.06 | 58.16 | 56.62 | 62.00 |
| TopoHGNet-Tiny | 0.91 | 8.51 | 61.17 | 79.25 | 89.24 | 38.64 | 53.58 | 56.01 | 65.21 |
| **TopoHGNet** | 2.20 | 17.70 | 62.09 | **81.13** | **89.82** | **40.65** | **58.66** | **57.57** | **66.40** |

Across three seeds (`42, 1024, 2025`), **TopoHGNet** achieves `80.78 ± 0.47%` APLS and `89.34 ± 0.36%` TOPO on Massachusetts (vs. `76.85 ± 1.03%` and `87.75 ± 0.39%` for HDRoad), and `40.97 ± 0.30%` Road IoU and `59.53 ± 0.64%` APLS on SpaceNet-3.

End-to-end RFC 7946 GeoJSON vector road delivery and Dijkstra shortest-path routing across `110.25 km²` of held-out Massachusetts orthophotos and `1,985` cross-district OD trips (`0.5–2.8 km`):

| Method | Seam Break (%) ↓ | Junction F1 (%) ↑ | Vector APLS (%) ↑ | OD Reachability (%) ↑ | SPL (%) ↑ | OD Route Error (%) ↓ |
|---|---|---|---|---|---|---|
| D-LinkNet34 | 14.03 | 69.13 | 77.86 | 71.39 | 69.23 | 32.00 |
| SGCN | 14.21 | 65.87 | 76.48 | 68.26 | 65.53 | 35.89 |
| SegFormer-B0 | 16.36 | 61.75 | 71.33 | 51.34 | 49.12 | 51.96 |
| HDRoad | 14.87 | 69.79 | 76.62 | 64.43 | 62.59 | 38.42 |
| TopoHGNet (Hard tiling) | 20.93 | 69.97 | 76.87 | 72.29 | 69.90 | 31.48 |
| TopoHGNet-Tiny | 13.21 | 69.21 | 77.30 | 72.04 | 70.35 | 30.79 |
| **TopoHGNet (Seamless)** | **12.20** | **71.83** | **79.28** | **77.03** | **75.47** | **25.68** |

![Seamless GeoJSON vector delivery and shortest-path routing](assets/geojson_routing.png)

## Data

No data are redistributed here. All sources are public:

| Source | Content | Link |
|---|---|---|
| Massachusetts Roads | 1,171 aerial RGB orthophotos (`1500 × 1500`, `1.0 m` GSD) across urban, suburban and forested terrain | [cs.toronto.edu/~vmnih/data](https://www.cs.toronto.edu/~vmnih/data/) / [HuggingFace Mirror](https://huggingface.co/datasets/asolodin/massachusetts_roads_dataset) |
| DeepGlobe Road Extraction | 6,226 DigitalGlobe satellite tiles (`1024 × 1024`, `0.5 m` GSD) across Thailand, Indonesia and India | [deepglobe.org](http://deepglobe.org/) / [HuggingFace Mirror](https://huggingface.co/datasets/k4nnguyen/deepglobe-roads) |
| SpaceNet-3 Roads | 2,549 WorldView-3 pan-sharpened RGB tiles (`1300 × 1300`, `0.3 m` GSD) with vector road graphs across Las Vegas, Shanghai, Khartoum and Paris | [spacenet.ai/spacenet-roads-dataset](https://spacenet.ai/spacenet-roads-dataset/) / [HuggingFace Mirror](https://huggingface.co/datasets/micahter/spacenet-road-dataset) |

`scripts/prepare_datasets.py` writes one folder per benchmark (`data/massachusetts`, `data/deepglobe`, `data/spacenet`) containing `images/`, `masks/`, and a portable `manifest.csv` (`split,image_path,mask_path,graph_path,domain`). Splits follow `1,108 / 14 / 49` on Massachusetts, `4,500 / 500 / 1,226` on DeepGlobe, and city-stratified `1,784 / 255 / 510` (`70% / 10% / 20%`) on SpaceNet-3.

## Requirements

```
python>=3.10
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24.0
scipy>=1.10.0
scikit-image>=0.21.0
opencv-python>=4.8.0
Pillow>=10.0.0
networkx>=3.1
segmentation-models-pytorch>=0.3.3
thop>=0.1.1
pyarrow>=14.0.0
huggingface-hub>=0.20.0
```

Install the dependencies and editable package:

```bash
pip install -r requirements.txt
pip install -e .
```

> **Note:** A CUDA GPU is required for mixed-precision training and latency profiling. The reported runs used one NVIDIA GeForce RTX 3090 (24 GB) with PyTorch 2.5 built for CUDA 12.1, installed from [pytorch.org](https://pytorch.org/).

All paths are configurable via command-line flags and default to `./data` and `./outputs` inside or alongside the repository:

```
<workspace>/
├── TopoHGNet/        # this repository
├── data/             # written by scripts/prepare_datasets.py
└── outputs/          # checkpoints, JSON metrics and exported .geojson files
```

## Usage

### 1. Build the Data

```bash
python scripts/prepare_datasets.py --data-root ./data --datasets massachusetts deepglobe spacenet
```

### 2. Train TopoHGNet

```bash
python train.py --dataset massachusetts --model topohgnet --seeds 42 1024 2025 --data-root ./data
python train.py --dataset massachusetts --model topohgnet_tiny --seeds 42 --data-root ./data
python train.py --dataset spacenet --model topohgnet --seeds 42 1024 2025 --data-root ./data
python train.py --dataset deepglobe --model topohgnet --seeds 42 --data-root ./data
```

Each run writes `best_model.pth`, `train_history.json`, `metrics_test.json`, and `per_image_scores.json` to `outputs/<dataset>/<model>_s<seed>/`.

**Key hyperparameters** (command-line arguments of `train.py`):

| Parameter | Default | Description |
|---|---|---|
| `--epochs` | 32 / 26 / 15 | Training epochs for Massachusetts / SpaceNet-3 / DeepGlobe |
| `--batch-size` | 16 | Mini-batch size |
| `--crop-size` | 512 | Road-aware random training crop size (`65%` foreground-biased) |
| `--lr` | 1.2e-3 | Peak AdamW learning rate after 3-epoch linear warmup |
| `--weight-decay` | 1e-4 | AdamW weight decay |
| `--loss` | `hybrid_topo` | `hybrid_topo` for TopoHGNet variants, `bce_dice` for baselines |
| `--graph-mode` | `bdgc` | Stage-2 operator (`bdgc`, `bdgc_unidir`, `unidir_hard`, `svga`, `dagc`, `none`) |
| `--hypergraph-mode` | `phb` | Stage-3 operator (`phb`, `proxy_attn`, `fcm`, `none`) |
| `--decoder-mode` | `adsd` | Stage-4 decoder (`adsd`, `basic`, `plain`) |
| `--num-hyperedges` | 24 | Number of structural prototypes `E` in PHB (`16` in Tiny) |
| `--bottleneck-k` | 24 | Bottleneck feature width `K` in PHB (`16` in Tiny) |
| `--w-orth` | 0.03 | Weight on prototype Gram orthogonality loss |

### 3. Run Baselines, Stress Tests and Ablations

```bash
# Train comparison baselines under identical data splits
python train.py --dataset massachusetts --model hdroad --seeds 42 1024 2025 --data-root ./data
python train.py --dataset massachusetts --model dlinknet34 --seeds 42 --data-root ./data

# Canopy/shadow occlusion stress test (0%, 20%, 40%) on Massachusetts
python eval.py --model topohgnet --ckpt ./outputs/massachusetts/topohgnet_s42/best_model.pth \
  --dataset massachusetts --data-root ./data --occlusion-ratios 0.0 0.2 0.4

# Zero-shot cross-sensor transfer: DeepGlobe (0.5 m) -> SpaceNet-Shanghai (0.3 m)
python eval.py --model topohgnet --ckpt ./outputs/deepglobe/topohgnet_s42/best_model.pth \
  --dataset spacenet --domains Shanghai --data-root ./data

# 3-seed controlled module/supervision decoupling and Stage-2/Stage-3 mechanism ablations
python scripts/run_ablation.py --data-root ./data --output-dir ./outputs/ablation --suite all
```

### 4. Export GeoJSON Vector Networks and Evaluate Routing

```bash
# Single orthophoto -> WGS84 RFC 7946 GeoJSON centerlines and intersections
python export_geojson.py --model topohgnet \
  --ckpt ./outputs/massachusetts/topohgnet_s42/best_model.pth \
  --image ./data/massachusetts/test/images/mass_test_0030.jpg \
  --output-dir ./outputs/geojson

# Full 110.25 km^2 Massachusetts vector delivery and multi-kilometer Dijkstra OD routing
python export_geojson.py --model topohgnet \
  --ckpt ./outputs/massachusetts/topohgnet_s42/best_model.pth \
  --massachusetts-test-dir ./data/massachusetts/test \
  --mode seamless --output-dir ./outputs/geojson
```

### 5. Profile Runtime and Memory Scaling

```bash
python scripts/profile_efficiency.py --output ./outputs/efficiency_scaling.json
```

## Citation

The paper describing TopoHGNet is under review. Citation details will be added here.

## Acknowledgements

- [PyTorch](https://pytorch.org/) and [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models_pytorch) for deep learning and segmentation model components
- [NetworkX](https://networkx.org/) and [scikit-image](https://scikit-image.org/) for planar skeleton graph construction and shortest-path evaluation
- Massachusetts Roads, DeepGlobe Road Extraction, and SpaceNet-3 organizers for providing the open high-resolution remote sensing benchmarks
