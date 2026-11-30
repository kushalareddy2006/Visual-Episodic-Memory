# VIM — Intelligent Visual Episodic Memory System

**Turn first-person video into searchable visual memory.**

![Python](https://img.shields.io/badge/Python-Computer%20Vision-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Ego4D](https://img.shields.io/badge/Dataset-Ego4D-purple)

Academic course project | 23AID301 — Computer Vision | Amrita Vishwa Vidyapeetham, Bengaluru | 2026

## Website demonstration

[![VIM website demonstration preview](./VIM_Demo_Preview.jpg)](https://github.com/kushalareddy2006/Visual-Episodic-Memory/releases/download/v1.0/Demo_Website.mp4)

*Click the preview to download the full demonstration video.*

[![Download website demo](https://img.shields.io/badge/Demo-Download%20Video-red?logo=youtube&logoColor=white)](https://github.com/kushalareddy2006/Visual-Episodic-Memory/releases/download/v1.0/Demo_Website.mp4)

- [Download the complete website demonstration (MP4, 107.33 MB)](https://github.com/kushalareddy2006/Visual-Episodic-Memory/releases/download/v1.0/Demo_Website.mp4)
- [View release v1.0 and demonstration details](https://github.com/kushalareddy2006/Visual-Episodic-Memory/releases/tag/v1.0)

The video is hosted as a GitHub Release asset. Download it to watch locally. The application itself runs locally and is not a publicly hosted inference service.

## Overview

VIM is an evidence-grounded visual episodic memory prototype that indexes egocentric videos and retrieves relevant moments, object observations and visually similar object crops. Rather than repeatedly scanning an entire recording, it reuses timestamped detections, track histories and visual-language embeddings.

Example queries include “Where was the bottle last seen?”, “Show me all appearances of the bottle” and natural-language questions about past activities. Results are candidate evidence with timestamps, not guaranteed factual answers.

## Key features

- Video auditing, frame sampling and preprocessing with OpenCV.
- Pretrained Faster R-CNN and YOLO26 object detection.
- Multi-object tracking using ByteTrack and BoT-SORT.
- Appearance-based object matching using HSV, DINOv2 and CLIP.
- Natural-language temporal retrieval using frozen CLIP and a learned compact proposal ranker.
- Optional human-narration-assisted retrieval experiments.
- Image-plane spatial relationships and temporal activity experiments.
- Persistent visual memory using SQLite metadata and NumPy vectors.
- Local React/FastAPI interface for video uploads, indexing, search, evidence inspection and analytics.

## System architecture

```mermaid
flowchart TD
 A[First-person video] --> B[OpenCV sampling and timestamps]
 B --> C[YOLO26 / Faster R-CNN]
 B --> D[CLIP visual embeddings]
 C --> E[ByteTrack / BoT-SORT]
 E --> F[Appearance matching and 2D spatial context]
 D --> G[Temporal proposals and learned ranker]
 F --> H[SQLite and NumPy visual memory]
 G --> H
 H --> I[Query engine]
 Q[Text or reference image] --> I
 I --> J[Ranked intervals, frames and object observations]
 J --> K[React / FastAPI interface]
```

The diagram summarizes the notebook pipeline and application interface; experimental branches are not all part of the final selected visual ranker.

## Dataset availability

**Ego4D — Around the World in 3,000 Hours of Egocentric Video (CVPR 2022)**

- Official dataset documentation: **https://ego4d-data.org/docs/**
- Dataset homepage: https://ego4d-data.org/
- Episodic memory benchmark and baseline code: https://github.com/EGO4D/episodic-memory

The project uses a local subset of Ego4D, primarily its Natural Language Queries (NLQ) annotations. Obtain access through the official documentation, accept the applicable dataset terms and follow its download instructions for the required videos and annotations. The dataset is not redistributed in this repository. Pretrained weights, generated caches and local memory databases must be obtained or reconstructed separately.

| Dataset / experiment measure | Recorded count |
|---|---:|
| Local clips | 357 |
| Internal training clips | 217 |
| Development clips | 56 |
| Official validation clips available locally | 84 |
| NLQ annotation records | 3,908 |
| Valid annotation intervals | 3,904 |
| Successfully decoded samples at 5 FPS | 882,095 |
| Annotation candidate images | 2,016 |
| YOLO26s inference coverage | 100 clips / 248,452 frames |
| Expanded ranker fit questions | 599 |
| Independent NLQ evaluation | 93 questions / 12 clips |

Source-video grouping is used to reduce leakage between training and evaluation. The 2,016 candidate images are not fully labeled detection training data. The 357 clips were audited and decoded, but detection inference covered only a subset.

## Models and technologies

| Component | Implementation |
|---|---|
| Video processing | OpenCV |
| Object detection | Faster R-CNN, YOLO26n, YOLO26s |
| Tracking | ByteTrack, BoT-SORT |
| Appearance matching | HSV histograms, DINOv2-small, CLIP |
| Visual-language encoding | Frozen CLIP ViT-B/32, 512-dimensional vectors |
| Temporal ranking | Compact learned ranker, semantic score fusion |
| Experimental alternatives | TCN, logistic regression, narration retrieval, MiniLM |
| Storage | SQLite, NumPy exact vector search |
| Research environment | Python, PyTorch, torchvision, Ultralytics, Jupyter, pandas, Matplotlib |
| Application | FastAPI, React, TypeScript, Tailwind CSS, Recharts |

## Experimental results

Results below are from the course report and saved notebook experiments, not newly executed benchmarks.

### Object detection — labeled development pilot

12 manually annotated development images, 40 ground-truth boxes.Faster R-CNN(after optimization)

| Metric | Faster R-CNN | YOLO26n |
|---|---:|---:|
| Precision | 61.54% | 42.50% |
| Recall | 40.00% | 42.50% |
| F1 | 48.48% | 42.50% |
| Cached AP50 | 51.89% | 44.73% |
| Recorded mean CPU latency | 3,481.61 ms | 54.76 ms |

An exploratory confidence sweep increased Faster R-CNN F1 to 48.48% at threshold 0.875 on the same development labels. This is not independent validation. Cached AP is confidence-truncated and is not official COCO mAP. Detector fine-tuning was not established by the reported experiments.

### Independent natural-language query evaluation

Frozen visual-only models evaluated on 93 questions from 12 held-out official-validation clips.

| Metric | CLIP semantic | Original visual ranker | Expanded visual ranker |
|---|---:|---:|---:|
| R@1, tIoU 0.30 | 0.00% | 5.38% | 6.45% |
| R@1, tIoU 0.50 | 0.00% | 3.23% | 5.38% |
| R@5, tIoU 0.30 | 1.08% | 15.05% | 15.05% |
| R@5, tIoU 0.50 | 0.00% | 6.45% | **8.60%** |

Strict top-five recall increased by 2.15 percentage points (six to eight successful questions). Absolute recall remains low; this is not a full Ego4D benchmark or evidence of statistically significant superiority.

Human-narration-assisted retrieval achieved 25.81% R@5 at tIoU 0.30 and 16.13% at 0.50 on 31 reused development questions. These results are separate from the visual-only held-out evaluation.

## Repository structure

```text
Visual-Episodic-Memory/
├── Notebooks/                 # Research implementation and evaluation
├── VIM_Web_Application/
│   ├── backend/               # FastAPI, indexing, ranking, storage, ReID
│   ├── frontend/              # React / TypeScript interface
│   ├── tests/                 # Synthetic backend tests
│   ├── 27_Final_VIM_Web_Application.ipynb
│   ├── requirements.txt
│   ├── setup.bat
│   ├── start.bat
│   └── README.md
├── audit_ego4d_nlq.py
├── verify_vim_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Notebook workflow

| Stage | Purpose |
|---|---|
| Full-dataset notebooks | Audit, frame plans, preprocessing and partial detection inference |
| 01–03 | Dataset verification, annotations and detector input preparation |
| 04–08 | Detector comparison, configuration and timestamped detection |
| 09–12 | Tracking, instance matching, CLIP features and visual retrieval |
| 13–17 | NLQ ranking, temporal activity and spatial understanding |
| 18–20 | Persistent memory, query engine and artifact recovery |
| 21–25 | Ranking refinements, narration experiments, detection evaluation and training expansion |
| 26 | Final independent evaluation |
| 27 (application folder) | Application verification and launch workflow |

## Installation and execution

Clone the repository:

```powershell
git clone https://github.com/kushalareddy2006/Visual-Episodic-Memory.git
cd Visual-Episodic-Memory
```

### Research notebooks

Use a compatible Python environment with Jupyter and the dependencies listed in the repository. The root requirements file records the original environment and may require platform-specific adjustments. Obtain the authorized Ego4D data and matching model weights, configure local paths (original experiments used `E:\Computervision`), and execute prerequisite notebooks in dependency order. Reconstruct required caches and checkpoints before running the final evaluation. Do not use held-out results to select checkpoints.

### Web application (Windows / VS Code)

Install Node.js 20 or 22 LTS and use the working Python interpreter from the research notebooks. Open Notebook 27 and run its verification cells to check required artifacts and obtain the interpreter path.

From the cloned repository in PowerShell:

```powershell
$env:VIM_PROJECT_ROOT = (Get-Location).Path
cd VIM_Web_Application
# Set this only if python does not already point to the correct interpreter:
# $env:VIM_PYTHON = 'C:\path\to\python.exe'
.\setup.bat
.\start.bat
```

- Application: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Detailed instructions: [Application README](VIM_Web_Application/README.md)
- Synthetic backend tests: `python -m pytest -q tests` (from the application folder)

The application requires external data, compatible weights and notebook artifacts for real inference. It is designed for private, single-user local operation and should not be exposed publicly without authentication and security controls.

## Contribution and novelty

The main contribution is the integration of timestamped recognition, object histories, language-aligned representations, a trained temporal proposal ranker and persistent evidence retrieval. Cached features can be reused across questions. The project does not claim a new foundation model or superiority over published Ego4D methods.

## Limitations and future work

- Expand detector inference and verified box annotations; evaluate fine-tuning on unseen images.
- Validate tracking and physical identity with ground-truth trajectories and identity labels.
- Improve temporal proposal coverage and retrieval recall on the full official validation cohort.
- Extend image-plane spatial reasoning with camera motion, depth and pose.
- Improve uncertainty handling and automatic activity descriptions.
- Validate real application inference and end-to-end behavior on the target machine.

## Project team

- K. Kushala Reddy
- K. Dinesh Karthik
- S. Varshini

B.Tech — Artificial Intelligence and Data Science  
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Bengaluru

## References and acknowledgements

- Grauman et al., *Ego4D: Around the World in 3,000 Hours of Egocentric Video*, CVPR 2022.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- Ren et al., *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*, NeurIPS 2015.
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024.

Respect Ego4D access and redistribution terms and the licenses of third-party models and dependencies. Review notebook outputs and demonstration footage for restricted data and personal information before public sharing.
