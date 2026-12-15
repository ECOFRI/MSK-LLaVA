# Image encoder evaluation

We kept the image encoders frozen throughout evaluation. We fitted linear
probes for all eight encoders and also evaluated the four encoders with
paired text models in the zero-shot setting. We converted image features to
`float32` and L2-normalized them before scoring or fitting a probe.

## Checkpoints and features

| Encoder | Checkpoint | Input (pixels) | Dimensions | Feature |
| --- | --- | ---: | ---: | --- |
| MSK-SigLIP | [Stage 2 checkpoint](model_and_training.md#image-text-alignment) | 1024 × 1024 | 768 | `encode_image` |
| MedSigLIP | `google/medsiglip-448` | 448 × 448 | 1152 | `get_image_features` |
| OpenAI CLIP | `openai/clip-vit-large-patch14-336` | 336 × 336 | 768 | Projected image embedding |
| SigLIP2 | `google/siglip2-so400m-patch16-512` | 512 × 512 | 1152 | `get_image_features` |
| RadioDINO | `Snarcy/RadioDino-b16` | 224 × 224 | 768 | Forward output from `timm` |
| SKELEX | `skhoha/SKELEX` | 224 × 224 | 1024 | Final CLS token from `model.vit` |
| DINOv3 | `facebook/dinov3-vit7b16-pretrain-lvd1689m` | 224 × 224 | 4096 | `pooler_output` |
| DINOv3-CNN | `facebook/dinov3-convnext-large-pretrain-lvd1689m` | 224 × 224 | 1536 | `pooler_output` |

The first four rows list the encoders used for zero-shot classification.
The 768-dimensional MSK-SigLIP embedding was used for encoder evaluation.
[MSK-LLaVA](model_and_training.md#architecture) uses 1536-dimensional
backbone features for report generation.

## Image preparation

We loaded images with MONAI's `PILReader` and used black padding and area
interpolation to obtain 1024 × 1024 inputs. Intensity handling was set to
16-bit for the internal dataset, MURA, and GRAZPEDWRI-DX, and to 8-bit for
LERA, FracAtlas, and BTXRD. We used no random augmentation.

For MSK-SigLIP, we applied the [training normalization](data_and_preprocessing.md#model-input)
and repeated the grayscale channel three times. For the other encoders,
we clipped pixel values to the configured range, rescaled to unsigned 8-bit
intensities, and replicated the channel three times.

- MedSigLIP, OpenAI CLIP, SigLIP2, and the DINOv3 models used the processors
  distributed with their checkpoints. We used the DINOv3 pooled output
  without concatenating patch or register tokens.
- RadioDINO and SKELEX used 224 × 224 inputs and ImageNet normalization
  (means `[0.485, 0.456, 0.406]`, standard deviations `[0.229, 0.224, 0.225]`).
  We excluded the SKELEX classification head.

## Datasets and scoring units

| Dataset | Binary tasks | Scoring unit | Protocol or body-part prefix |
| --- | --- | --- | --- |
| Internal | Fracture, arthritis, joint dislocation, osteopenia, prosthetic hardware, soft-tissue swelling | Radiograph | Yes |
| MURA | Abnormality | Examination | Yes |
| LERA | Abnormality | Examination | Yes |
| FracAtlas | Fracture | Radiograph | No |
| GRAZPEDWRI-DX | Fracture, osteopenia, cast, metallic hardware | Radiograph | No |
| BTXRD | Bone tumor present or absent | Radiograph | Yes |
| BTXRD, tumor-positive subset | Malignant or benign | Radiograph | Yes |

We excluded records without a valid binary label separately for each task.
For MURA and LERA, all radiographs within an examination had to share the
same reference label. We averaged their scores **before** selecting the
regularization parameter, calibrating the threshold, or calculating test
metrics.

### Development and test sets

We used the internal validation set for development and the expert-audited
internal test subset for testing. For MURA, the supplied training and
validation sets served as the development and test sets, respectively.

For the remaining external datasets, zero-shot evaluation used the full
available set. Linear probing required a held-out test set. We split patients
approximately 90%/10% between development and testing with seed 42, keeping
all records from each patient together.

For stratification, a patient was positive for a task if any record was
positive. We used single-label or multilabel stratification as appropriate.
We split without stratification if no label varied or if a class in a
single-label split had fewer than two patients.

## Zero-shot prompts

Where the dataset table specifies a prefix, we prepended the exact protocol
or body-part string and a newline to **each** prompt. Internal tasks,
GRAZPEDWRI-DX tasks, and BTXRD tumor detection used three prompts per class.

| Negative | Positive |
| --- | --- |
| `No [x] is present.` | `[Y] is present.` |
| `No [x] is identified.` | `[Y] is identified.` |
| `There is no [x].` | `There is [y].` |

The table gives the literal substitutions. `[Y]` capitalizes the first
letter of `[y]`.

| Dataset | `[x]` | `[y]` |
| --- | --- | --- |
| Internal, GRAZPEDWRI-DX | `fracture` | `a fracture` |
| Internal | `soft tissue swelling` | `soft tissue swelling` |
| Internal | `arthritis` | `arthritis` |
| Internal | `joint dislocation` | `a joint dislocation` |
| Internal, GRAZPEDWRI-DX | `osteopenia` | `osteopenia` |
| Internal | `orthopedic hardware or prosthesis` | `orthopedic hardware or prosthesis` |
| GRAZPEDWRI-DX | `cast` | `a cast` |
| GRAZPEDWRI-DX | `metallic hardware` | `metallic hardware` |
| BTXRD | `bone tumor` | `a bone tumor` |

FracAtlas, MURA, and LERA used one prompt per class. For the BTXRD
malignancy task, we used three prompts per class within the tumor-positive
subset.

| Task | Negative | Positive |
| --- | --- | --- |
| FracAtlas | `No fracture` | `Fracture` |
| MURA and LERA | `no abnormal finding` | `abnormal finding (fracture, soft tissue swelling, prosthetic hardware, Osteopenia, joint dislocation)` |
| BTXRD malignancy | `The bone tumor is benign.` | `The bone tumor is malignant.` |
| BTXRD malignancy | `A benign bone tumor is present.` | `A malignant bone tumor is present.` |
| BTXRD malignancy | `This is a benign bone tumor.` | `This is a malignant bone tumor.` |

### Scoring

We L2-normalized each prompt embedding, averaged the embeddings within
each class, and L2-normalized the mean. We computed the positive-class score
from the cosine similarities of the image embedding to the positive
(`s_pos`) and negative (`s_neg`) class prototypes.

```text
score = exp(s_pos) / (exp(s_neg) + exp(s_pos))
```

We applied no learned logit scale or bias. We classified scores of 0.5 or
higher as positive. The scores were uncalibrated.

## Linear probing

For each task, we fitted scikit-learn `LogisticRegression` with an L2
penalty, `solver="lbfgs"`, `class_weight=None`, `max_iter=2000`,
`tol=1e-12`, and `random_state=42`. We applied no further feature
standardization or dimensionality reduction.

1. **Create folds.** We used stratified grouped cross-validation on the
   development set (`shuffle=True`, `random_state=42`), grouping by patient
   when possible. We started with five folds. If any training or validation
   fold lacked a class, we tried four, then three, then two folds. We excluded
   tasks with fewer than two valid folds.
2. **Select the penalty.** We evaluated 45 logarithmically spaced values of
   inverse regularization strength `C` from `1e-6` to `1e5`. We chose the
   value with the highest pooled out-of-fold area under the ROC curve (AUC),
   after examination-level averaging where applicable. Ties favored smaller `C`.
3. **Fix the threshold.** For the selected `C`, we chose the threshold that
   maximized F1 on the same out-of-fold scores. Ties went to the first
   threshold returned by the precision–recall routine.
4. **Refit and test.** We refitted the classifier on all eligible development
   records and applied the fixed threshold to the held-out test set. We
   reported development and test estimates separately.

## Metrics and confidence intervals

We calculated AUC from continuous scores. For F1, sensitivity, specificity,
predictive values, accuracy, and balanced accuracy, we used the threshold
for the corresponding method.

Percentile 95% confidence intervals used 2,000 bootstrap resamples per task.
We resampled examinations for MURA and LERA and individual radiographs for
all other datasets, stratifying by class when both classes were present.
We did not cluster resampling by patient. Classifiers and thresholds stayed
fixed. We initialized NumPy's `default_rng` with `42 + task_index`, counting
tasks from zero. We excluded nonfinite estimates separately for each metric.
AUC was undefined for single-class samples.

---

[All supplemental methods](../README.md#supplemental-methods)
