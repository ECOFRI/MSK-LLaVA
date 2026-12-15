<h1 align="center">MSK-LLaVA</h1>

<p align="center">
  <strong>A Multi-Image Vision-Language Model for Fracture Detection<br>and Report Generation in Musculoskeletal Radiography</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.39669"><strong>Paper (arXiv)</strong></a> ·
  <a href="https://arxiv.org/pdf/2611.39669">PDF</a> ·
  <a href="https://huggingface.co/ECOFRI/MSK-LLaVA"><strong>🤗 Model weights</strong></a> ·
  <a href="#installation">Quick start</a> ·
  <a href="#supplemental-methods">Methods</a> ·
  <a href="#evaluation">Results</a> ·
  <a href="#citation">Citation</a>
</p>

---

MSK-LLaVA generates an English radiology report from **1-8 radiographs of the
same examination**, with one acquisition protocol and laterality label per
image. It combines **MSK-SigLIP**, a ConvNeXt-Large vision encoder adapted to
musculoskeletal radiographs, a two-layer MLP projector, and **Qwen3-1.7B**.

This repository provides a minimal inference implementation and three example
examinations: **foot, knee, and shoulder**.

| Multi-view input | Compact model | Training scale | Report output |
| :---: | :---: | :---: | :---: |
| **1-8** radiographs | **~1.93B** parameters | **1.22M** radiographs | **One** report per examination |

## Overview

<p align="center">
  <a href="assets/readme/figure-2-overview.png">
    <img src="assets/readme/figure-2-overview.png" width="100%" alt="Figure 2, panels 1 and 2: radiograph-specific report refinement and the MSK-LLaVA multi-image architecture">
  </a>
</p>

## Installation

Use **Python 3.10–3.12**. Clone or download this repository, then open a terminal
in its root directory.

Install PyTorch for your hardware first. For an NVIDIA GPU with a driver that
supports CUDA 12.9:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
```

If compatible PyTorch and torchvision are already installed, run only the second
command. See the [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)
for other CUDA or CPU builds. Dependencies are pinned to the inference environment.

## Model weights

The model repository is [ECOFRI/MSK-LLaVA](https://huggingface.co/ECOFRI/MSK-LLaVA).
To load it from Hugging Face, set this line in `example.py`:

```python
MODEL_PATH = "ECOFRI/MSK-LLaVA"
```

The loader downloads and caches the checkpoint automatically. For local
inference, the default setting is:

```python
MODEL_PATH = ROOT / "weight"
```

Place the complete checkpoint in `weight/`, including its safetensors shards
and index, configuration files, and all tokenizer files. Use this repository's
`load_model()` function for the custom ConvNeXt + Qwen3 checkpoint.

## Run the examples

```bash
python example.py
```

The script loads the model once, processes each examination separately, and
prints one report per examination. It uses CUDA when available and otherwise
falls back to CPU. Default generation uses **float32**, **greedy decoding**, and
up to **256 new tokens**. GPU inference is recommended.

| Examination | Image directory | Views used by `example.py` |
| --- | --- | --- |
| Foot | `images/example1/` | 6: bilateral AP, lateral, and oblique views |
| Knee | `images/example2/` | 4: bilateral AP and lateral views (`1.png`–`4.png`) |
| Shoulder | `images/example3/` | 6: bilateral axial, lateral, and AP views |

<details>
<summary><strong>Preview the runnable example images</strong></summary>

The following are representative views. Inference uses all images listed for
each examination in `example.py`.

| Foot (6 images) | Knee (4 images) | Shoulder (6 images) |
| :---: | :---: | :---: |
| ![Foot example](images/example1/3.png) | ![Knee example](images/example2/1.png) | ![Shoulder example](images/example3/4.png) |

</details>

### Example outputs

```text
[Foot]
There is a fracture at the base of the right fifth metatarsal bone. No acute fracture is identified in the left foot.

[Knee]
Severe osteoarthritis is present in both knees. A fracture of the right patella is identified. No acute fracture is identified in the left knee.

[Shoulder]
There is a fracture of the right distal clavicle. A calcific deposit is noted in the right shoulder, consistent with calcific tendinitis. No acute fracture is identified in the left shoulder.
```

These are model-generated reports supplied with the examples, not reference
diagnoses. Outputs may differ across hardware and software environments.

## Use your own images

Put images from one examination in a folder under `images/`, named `1.png`,
`2.png`, and so on. Then edit `EXAMPLES` in `example.py`:

```python
EXAMPLES = [
    ("My knee examination", "my_knee", [
        "Knee Right AP",      # images/my_knee/1.png
        "Knee Right Lateral", # images/my_knee/2.png
    ]),
]
```

Run `python example.py` again. Each entry contains a display name, an image
folder, and an ordered list of protocols. Keep each image paired with its
correct protocol and laterality. Use **1–8 images per examination**.

Use a supported protocol such as `Knee Right AP` or `Knee Right Lateral`.
The abbreviations `Rt.`, `Lt.`, `Lat.`, and `Obl.` are also accepted in place
of `Right`, `Left`, `Lateral`, and `Oblique`, including mixed forms such as
`Knee Rt. Lateral`. Both the input and `ALLOWED_PROTOCOLS` in `msk_llava.py`
are compared using the expanded terms. **Other case, punctuation, and whitespace
must match.** Unsupported names raise `ValueError` before image loading or
inference. `example.py` checks all protocol names before loading the checkpoint.

The example script expects numbered PNG files. The inference function also
accepts JPEG paths when called directly. Supported images include 8-bit
grayscale/RGB and 16-bit grayscale PNG. DICOM input is not supported; image
preprocessing is defined in `msk_llava.py` to match the checkpoint.

For direct use from another Python script in this repository:

```python
from msk_llava import generate_report, load_model

model, tokenizer = load_model("ECOFRI/MSK-LLaVA")
report = generate_report(
    model,
    tokenizer,
    images=["images/my_knee/1.png", "images/my_knee/2.png"],
    protocols=["Knee Right AP", "Knee Right Lateral"],
)
print(report)
```

We prepared images by applying DICOM windowing, correcting MONOCHROME1
polarity, and padding images to a square before resizing. The minimal
loader expects prepared PNG/JPEG images. It transposes the spatial axes to match
the training reader, resizes to 1024 x 1024, and normalizes 16-bit values with
`(x - 16250.71) / 17877.68`; both constants are divided by 256 for 8-bit input.
Grayscale channels are replicated to three channels. Prepare new images
consistently with the training workflow.

## Model details

| Component | Configuration |
| --- | --- |
| Model size | Approximately 1.93 billion parameters |
| Vision encoder | MSK-SigLIP, with a ConvNeXt-Large backbone |
| Encoder stages | Depths `[3, 3, 27, 3]`; channels `[192, 384, 768, 1536]` |
| Projector | Linear `1536 -> 2048`, GELU, linear `2048 -> 2048` |
| Language model | Qwen3-1.7B |
| Image resolution | 1024 x 1024 pixels per image |
| Input | Ordered radiographs with one protocol string per image |
| Output | One English free-text report per examination |

## Training

We trained MSK-LLaVA on **1,221,436 radiographs from 808,262 examinations**
collected at a single institution. Training combined fracture-supervised visual
adaptation, image-text alignment, and multimodal report fine-tuning. The final
stage used **3,000 expert-annotated examinations**. The institutional training
and test cohorts are not distributed with the model.

<p align="center">
  <a href="assets/readme/figure-2-training.png">
    <img src="assets/readme/figure-2-training.png" width="100%" alt="Figure 2, panel 3: fracture classification, image-text alignment, projector alignment, and full-model fine-tuning">
  </a>
</p>

## Supplemental methods

| Topic | Details | Section in supplement |
| --- | --- | :---: |
| [Data and preprocessing](docs/data_and_preprocessing.md) | Cohort composition, excluded protocols, DICOM conversion, normalization, and augmentation | 2 |
| [Report refinement and prompts](docs/prompts.md) | Report linkage, CT and MRI eligibility, prompt templates, worked examples, and JSON fields | 3 |
| [Model and training](docs/model_and_training.md) | Architecture, initialization, training schedule, checkpoint selection, and hardware | 1, 4 |
| [Encoder evaluation](docs/encoder_evaluation.md) | Checkpoints, dataset splits, zero-shot prompts, linear probes, and bootstrap intervals | 5 |
| [Comparator evaluation](docs/comparator_evaluation.md) | Report generation settings for each model, including image processing and decoding | 6 |
| [Report labeling and reader study](docs/labeler_and_reader_study.md) | Label validation, Grad-CAM overlays, reader randomization, and paired analyses | 7–9 |

We used the [two prompt templates](prompts/) to prepare training reports.
At inference, [`generate_report()`](msk_llava.py) builds a separate prompt
from the protocol labels supplied with the images.

## Evaluation

We evaluated report-derived fracture detection on internal and external test
cohorts. F1 scores are shown with 95% confidence intervals.

| Test set | Examinations | Fracture F1 |
| --- | ---: | ---: |
| Internal | 100 | 0.86 (0.76, 0.94) |
| External | 116 | 0.93 (0.88, 0.98) |

Of 100 internally evaluated reports, **57% were acceptable without revision**,
24% needed minor revision, and 19% needed major revision or were unacceptable.
Evaluation used BF16; the example implementation uses float32 and may produce
different outputs. See our [paper](https://arxiv.org/abs/2611.39669) for full
training and evaluation details.

## Intended use and limitations

MSK-LLaVA is intended for **noncommercial research** on musculoskeletal report
generation. It is not intended for autonomous diagnosis, triage, or treatment
decisions. Generated reports require qualified expert review.

## License and upstream models

The selected release license for the **MSK-LLaVA fine-tuned weights** is
[Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/).

Upstream components retain their respective licenses and attribution notices:

| Component | Role | Upstream license |
| --- | --- | --- |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE) | Language-model initialization | Apache 2.0 |
| [OpenCLIP ConvNeXt-Large](https://huggingface.co/laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft) | Visual-backbone initialization | MIT |
| [RadBERT](https://huggingface.co/StanfordAIMI/RadBERT) | Text encoder during MSK-SigLIP training; not used at report inference | MIT |

The weight release must preserve applicable upstream license texts and notices.
The noncommercial license for this fine-tuned release does not replace the
licenses on the original upstream models.

## Repository structure

```text
msk-llava/
├── msk_llava.py       # Model loading, preprocessing, and report generation
├── example.py         # Foot, knee, and shoulder examples
├── requirements.txt
├── README.md
├── assets/readme/     # Model overview and training figures
├── docs/              # Supplemental methods
├── prompts/           # Report standardization and refinement templates
├── images/
│   ├── example1/      # Foot
│   ├── example2/      # Knee
│   └── example3/      # Shoulder
└── weight/           # Local checkpoint; excluded from Git
```

## Citation

If you use MSK-LLaVA in your research, please cite our
[paper](https://arxiv.org/abs/2611.39669):

```bibtex
@misc{lee2026mskllava,
  title = {{MSK-LLaVA}: A Multi-Image Vision-Language Model for Fracture Detection and Report Generation in Musculoskeletal Radiography},
  author = {Lee, Seowoo and Kim, Jihun and Chai, Jee Won and Kim, Hyo Jin and Seo, Jiwoon and Choi, Yoon-Hee and Song, Hyun Beom and Hong, Sung Hwan and Kim, Young-Gon and Kim, Dong Hyun},
  year = {2026},
  eprint = {2611.39669},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.39669}
}
```

The study was supported by the NAVER Digital Bio Innovation Research Fund,
funded by NAVER Corporation (Grant No. 3720230240).

<p align="center"><a href="#msk-llava">Back to top ↑</a></p>
