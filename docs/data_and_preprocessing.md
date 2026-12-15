# Radiograph acquisition and preprocessing

The internal cohort comprised 1,404,105 radiographs from 928,839 examinations
performed at one institution from 2010 through 2023. We used 1,221,436
radiographs from 808,262 examinations for training. The [cohort tables](#cohort-and-exclusions)
give the distributions for the full dataset and the excluded protocols.

## DICOM conversion

We read stored pixel values from `Dataset.pixel_array` in pydicom. For images
with multiple window settings, we used the first value of `WindowCenter` and
the first value of `WindowWidth`. If either attribute was absent, the conversion
returned no image.

We applied the window directly to the stored values, without applying
`RescaleSlope`, `RescaleIntercept`, or a modality lookup table. For window
center `c` and width `w`, we mapped stored pixel values to [0, 1].

```text
lower = c - w / 2
upper = c + w / 2
intensity = clip((pixel - lower) / (upper - lower), 0, 1)
```

For `MONOCHROME1` images, we then replaced each intensity with
`1 - intensity`. We left `MONOCHROME2` intensities unchanged.

We centered the image in a black square with side length equal to the longer
image dimension. After zero padding, we resized the square to 1024 × 1024
pixels with bilinear interpolation (OpenCV `INTER_LINEAR`), scaled and clipped
the intensities to [0, 65535], and stored the result as unsigned 16-bit
grayscale.

## Model input

MONAI's `PILReader` loaded each image as a channel-first floating-point array.
The resize transform targeted 1024 × 1024 pixels. We estimated the pixel mean
and standard deviation from 10,000 training radiographs and used
`NormalizeIntensityd` with `channel_wise=False`.

| Input | Normalized pixel value |
| --- | --- |
| 16-bit | `(x - 16250.71) / 17877.68` |
| 8-bit | `(x - 16250.71 / 256) / (17877.68 / 256)` |

We replicated the normalized grayscale channel three times.

The [inference loader](../msk_llava.py) starts with a prepared PNG or JPEG.
It transposes the spatial axes to match the training reader and uses area
interpolation for the final resize. Apply DICOM windowing, polarity correction,
and square padding before using the loader with images derived from DICOM.

## Training augmentation

We applied the following MONAI transforms in order, before normalization and
channel replication.

| Transform | Settings | Probability |
| --- | --- | ---: |
| Zoom | Factor of 0.8–1.1 with constant padding | 1.0 |
| In-plane rotation | Up to 60° in either direction, preserving image dimensions | 0.5 |
| Flip | Independent draw for each spatial axis | 0.5 per axis |
| Gaussian noise | `RandGaussianNoised` with `std=0.01` | 0.5 |

We used no random augmentation for validation or testing. We decoded the
external images from the distributed JPEG or PNG files and applied resizing,
padding, and normalization for each [image encoder](encoder_evaluation.md#image-preparation).

The study preprocessing environment used pydicom 2.4.4, NumPy 1.26.3,
opencv-python 4.9.0.80, Pillow 10.3.0, and MONAI 1.3.2.

## Cohort and exclusions

We identified the equipment manufacturer from the DICOM header. Percentages use all
1,404,105 eligible radiographs as the denominator. We show three decimal
places for FUJIFILM because it accounted for less than 0.01%.

| Manufacturer | Radiographs | % |
| --- | ---: | ---: |
| Philips | 1,360,980 | 96.93 |
| AGFA | 23,796 | 1.69 |
| Canon | 9,879 | 0.70 |
| DRTECH | 4,035 | 0.29 |
| DK Medical Systems | 3,113 | 0.22 |
| Samsung Electronics | 466 | 0.03 |
| Carestream | 267 | 0.02 |
| FUJIFILM | 78 | 0.006 |
| Other, unidentified, or missing | 1,491 | 0.11 |
| Total | 1,404,105 | 100.00 |

<details>
<summary>Radiographs per examination, body part, and laterality (Supplemental Table 1)</summary>

The first distribution counts examinations (n = 928,839). The other two
count individual radiographs (n = 1,404,105).

| Radiographs per examination | Examinations | % |
| --- | ---: | ---: |
| 1 | 554,058 | 59.65 |
| 2 | 327,862 | 35.30 |
| 3 | 6,070 | 0.65 |
| 4 | 29,750 | 3.20 |
| 5 | 10,687 | 1.15 |
| ≥6 | 412 | 0.04 |

| Body part | Radiographs | % |
| --- | ---: | ---: |
| Knee | 303,718 | 21.63 |
| Hip | 157,705 | 11.23 |
| Hand | 153,516 | 10.93 |
| Wrist | 145,296 | 10.35 |
| Ankle | 136,773 | 9.74 |
| Shoulder | 126,880 | 9.04 |
| Foot | 119,639 | 8.52 |
| Elbow | 97,036 | 6.91 |
| Lower leg | 39,337 | 2.80 |
| Pelvis | 37,889 | 2.70 |
| Femur | 30,299 | 2.16 |
| Forearm | 21,725 | 1.55 |
| Upper arm | 18,569 | 1.32 |
| Clavicle | 9,909 | 0.71 |
| Scapula | 5,814 | 0.41 |

| Laterality | Radiographs | % |
| --- | ---: | ---: |
| Right | 613,041 | 43.66 |
| Left | 591,171 | 42.10 |
| Not assigned | 199,893 | 14.24 |

</details>

<details>
<summary>Excluded radiographs by region and protocol (Supplemental Table 2)</summary>

Each percentage uses all 2,057,799 excluded radiographs as the denominator.
The region subtotals include the protocol categories listed beneath them.

| Region | Protocol category | Excluded radiographs | % |
| --- | --- | ---: | ---: |
| **Spine** | Subtotal | **984,016** | **47.8** |
|  | Lumbosacral spine | 378,345 | 18.4 |
|  | Cervical spine | 291,537 | 14.2 |
|  | Lumbar spine | 157,314 | 7.6 |
|  | Whole spine | 63,835 | 3.1 |
|  | Thoracic spine | 39,608 | 1.9 |
|  | Dorsolumbar spine | 28,275 | 1.4 |
|  | Thoracolumbar spine | 25,102 | 1.2 |
| **Lower extremity** | Subtotal | **759,156** | **36.9** |
|  | Knee | 528,182 | 25.7 |
|  | Hip | 74,314 | 3.6 |
|  | Foot | 59,360 | 2.9 |
|  | Lower leg | 56,758 | 2.8 |
|  | Ankle | 36,876 | 1.8 |
|  | Femur | 3,666 | 0.2 |
| **Upper extremity** | Subtotal | **228,948** | **11.1** |
|  | Shoulder | 163,318 | 7.9 |
|  | Scapula | 39,716 | 1.9 |
|  | Wrist | 15,554 | 0.8 |
|  | Hand | 4,425 | 0.2 |
|  | Clavicle | 4,328 | 0.2 |
|  | Elbow | 1,258 | 0.1 |
|  | Upper arm (humerus) | 205 | <0.1 |
|  | Forearm | 144 | <0.1 |
| **Chest wall** | Subtotal | **38,795** | **1.9** |
|  | Rib | 35,769 | 1.7 |
|  | Sternum | 3,026 | 0.1 |
| **Pelvis and sacroiliac joint** | Subtotal | **12,792** | **0.6** |
|  | Pelvis | 10,914 | 0.5 |
|  | Sacroiliac joint | 1,878 | 0.1 |
| **Other** | Subtotal | **34,092** | **1.7** |
|  | Teleradiography | 30,670 | 1.5 |
|  | Miscellaneous | 3,421 | 0.2 |
|  | External image input (CR), body part unavailable | 1 | <0.1 |
| **Total** |  | **2,057,799** | **100.0** |

</details>

---

[All supplemental methods](../README.md#supplemental-methods)
