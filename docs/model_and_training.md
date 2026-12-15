# Model architecture and training

MSK-LLaVA generates one report per examination. Each radiograph has its own
protocol label, which specifies the body part, projection, and laterality
where applicable. The [inference code](../msk_llava.py) accepts one to eight
radiographs and pairs each image with the label at the same position in the
protocol list.

## Architecture

| Component | Configuration | Parameters |
| --- | --- | ---: |
| Image encoder | MSK-SigLIP with a ConvNeXt-Large backbone | 200 M |
| Projector | Linear (1536 → 2048), GELU, linear (2048 → 2048), with bias in both layers | 7.34 M |
| Language model | Qwen3-1.7B | 1.72 B |
| **Total** | | **≈1.93 B** |

The four ConvNeXt stages have depths `[3, 3, 27, 3]` and channel widths
`[192, 384, 768, 1536]`. For each radiograph, `encode_images()` places the
pooled feature before the flattened spatial features. The projector maps
each 1536-dimensional vector to the 2048-dimensional language embedding
space. At inference, `generate_report()` inserts each image's projected
features immediately after its protocol label.

## Initialization

We initialized the visual backbone from OpenCLIP `convnext_large_d_320` with
the pretrained weights `laion2b_s29b_b131k_ft`
(`laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft`).

For image–text training, we paired the backbone with `StanfordAIMI/RadBERT`,
a 12-layer text encoder with hidden size 768. RadBERT was initialized from
BioBERT and pretrained on radiology reports. A text projection layer mapped
its output to the shared embedding space. RadBERT was used only for
image–text alignment. Qwen3-1.7B generated the reports.

## Training schedule

All five stages used bfloat16 (BF16) precision and
[1024 × 1024 radiographs](data_and_preprocessing.md#model-input).

| Stage | Objective | Optimizer | Learning rate | Epochs | Batch size |
| --- | --- | --- | --- | ---: | --- |
| 1 | Fracture classification | SGD | `1e-3` | 55 | 16 |
| 2 | Image–text alignment | SGD | `1e-2` | 34 | 512 global |
| 3A | Projector alignment | AdamW | `1e-3` | 1 | 256 global |
| 3B | Report generation | AdamW | `2e-6` encoder, `1e-5` otherwise | 2 | 1 per device, 128 accumulation steps |
| 3C | Expert-annotated reports | AdamW | `2e-6` encoder, `1e-5` otherwise | 1 | 1 per device, 128 accumulation steps |

### Fracture classification

In stage 1 we trained the visual backbone on fracture presence or absence
across the full training set using `torch.nn.CrossEntropyLoss`. This classifier
provided the initial weights for stage 2 and the [fracture heatmaps](labeler_and_reader_study.md#grad-cam)
used in the reader study.

### Image-text alignment

In stage 2 we paired each augmented radiograph with text combining its
acquisition protocol and the [refined report for that view](prompts.md).
The loss treated this image and text as a positive pair.
We limited the text to 256 tokens. Both encoders remained trainable under
the pairwise sigmoid loss (`SigLipLoss`).

Over the first 800 steps, `LinearLR` increased the learning rate from
`1e-6` times the base rate to the full base rate of `1e-2`.
`CosineAnnealingLR` then reduced it to zero. We selected the MSK-SigLIP
checkpoint with the highest top-3 image-to-text retrieval performance on the
expert-annotated validation set.

### Report generation

- **Stage 3A.** We trained only the projector, keeping MSK-SigLIP and
  Qwen3-1.7B frozen. A per-device batch of four and 64 gradient accumulation
  steps gave an effective global batch of 256. The warm-up ratio was 0.03,
  and gradient checkpointing was disabled.
- **Stage 3B.** We jointly fine-tuned the image encoder, projector, and
  language model on single-image and multi-image examinations.
- **Stage 3C.** Starting from the stage 3B checkpoint, we fine-tuned all
  components for one further epoch on 3,000 expert-annotated examinations,
  again using both single-image and multi-image inputs.

## Hardware and training time

| Stage | GPU hardware | Elapsed time |
| --- | --- | ---: |
| 1 | 4 × NVIDIA H100 | 96 h 39 min |
| 2 | 4 × NVIDIA H100 | ≈299 h |
| 3A | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | ≈23 h |
| 3B | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | ≈115 h |
| 3C | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | ≈17 h |

---

[All supplemental methods](../README.md#supplemental-methods)
