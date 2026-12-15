# Report labeling and reader study

## Label extraction

We used GPT-4o mini (`gpt-4o-mini-2024-07-18`, `temperature=0`, `top_p=1.0`)
to extract six findings from each [model-generated report](comparator_evaluation.md).
The labeler received only the generated text. It had no access to radiographs
or reference reports.

The prompt requested a JSON label for fracture, soft-tissue swelling,
arthritis, prosthetic hardware, osteopenia, and joint dislocation. For
fractures, it also requested the bone, side, and anatomic location.

| Label | Report wording | Binary value |
| --- | --- | ---: |
| `positive` | Explicitly present | 1 |
| `uncertain` | Possible or suspected | 1 |
| `negative` | Explicitly absent | 0 |
| `missing` | Unmentioned | 0 |

The prompt treated “no significant bony abnormality” and equivalent statements
as negative for all six findings.

### Human validation

Two musculoskeletal radiologists independently reviewed 100 internal
MSK-LLaVA reports alongside the extracted labels. They resolved disagreements
by consensus. We compared the automated and consensus labels after binary
conversion, giving six comparisons per report.

The labels agreed in 598 of 600 comparisons (99.7%). Both discrepancies arose
when the labeler classified a foreign body as prosthetic hardware. Agreement
was 98/100 for prosthetic hardware and 100/100 for each other finding. We
retained the original automated labels in the performance analyses.

This validation measured how faithfully the labeler extracted findings from
internal MSK-LLaVA reports. It did not assess the clinical accuracy of those
reports or cover reports from the other models.

## Grad-CAM

### Overlays shown to readers

The [stage 1 fracture classifier](model_and_training.md#fracture-classification)
processed each 1024 × 1024 radiograph independently. We computed Grad-CAM
at its final encoder block using the fracture-positive class score. We
resized the heatmap and overlaid it on the radiograph using the JET colormap.
The predicted fracture probability determined opacity. Below 0.50, opacity
was zero.

During assisted readings, the web interface displayed the generated report
and the radiographs. Readers could toggle the overlays and adjust zoom and
window settings.

### Maps used in the figures

For the figures, we supplied all views of an examination jointly to the final
MSK-LLaVA model. We computed Grad-CAM at the last stage of its image encoder.
The score for a selected report phrase was the mean log probability of its
tokens, conditional on the preceding report text.

| Finding | Grad-CAM target |
| --- | --- |
| Fracture | Selected phrase score minus the score for “no fracture” |
| Osteoarthritis | Selected phrase score minus the score for “no arthritis” |
| Calcific tendinitis | Selected phrase score alone |

We rectified the maps and normalized them on a common scale across views
before overlaying them on the radiographs. Readers never saw these maps.

## Reader study design

Three nonradiologist physicians each interpreted 116 external examinations
(47 fracture-positive and 69 fracture-negative) twice, with a three-week
interval between sessions. All readers followed the same case-level
allocation. We randomized examinations to two sequences without
stratification (seed 42) and independently randomized the case order within
each session.

| Examinations | First session | Second session |
| ---: | --- | --- |
| 58 | Unassisted | Assisted |
| 58 | Assisted | Unassisted |

Readers could see age and sex. Previous responses and reference reports were
unavailable. We retained all 348 reader–case pairs (696 interpretations) for
the finding and timing analyses. We performed no a priori power calculation.

The primary endpoint was the difference in fracture detection accuracy
(assisted minus unassisted), expressed in percentage points. Supporting
endpoints were sensitivity, specificity, and interpretation time. We summarized
the other five findings with counts, proportions, and absolute differences.
Because few cases were positive, we did not calculate inferential intervals
or P values for those findings.

## Paired comparisons

We first averaged the three readers' binary correctness scores for each
examination under each condition. We then subtracted the unassisted mean
from the assisted mean for that examination. The mean of these paired
differences estimated the effect of assistance. Its standard error was the
sample standard deviation of the differences divided by the square root of
the number of examinations.

| Endpoint | Examinations included | Degrees of freedom for the paired t test |
| --- | ---: | ---: |
| Accuracy | All 116 | 115 |
| Sensitivity | 47 fracture-positive | 46 |
| Specificity | 69 fracture-negative | 68 |

We used two-sided t tests and 95% t intervals. For descriptive confidence
intervals around pooled proportions, we drew 20,000 bootstrap samples of
examinations with replacement and used the percentile method. Each draw
retained all three readers and both conditions. We reset the seed to
`20260411` for each endpoint and also computed bootstrap intervals for
the paired differences as a sensitivity analysis.

We did not resample readers. Inference was conditional on these three readers
and assumed independent examinations.

## Adjusted analyses

**Fracture detection.** We fitted separate logistic generalized estimating
equations for accuracy, sensitivity, and specificity. Each model included
assistance, period (numeric), sequence, and reader (categorical). We assumed
working independence and used an empirical sandwich covariance clustered
by examination. We checked rank and convergence. Exponentiating the assistance
coefficient and its normal-based Wald limits gave the odds ratio and 95%
confidence interval. We included neither a carryover term nor an
assistance-by-period interaction.

**Interpretation time.** We used one time per reader, examination, and
condition. A pair was eligible if both times were finite and positive. We
summarized times by the median and interquartile range. We fitted ordinary
least squares to the natural logarithm of time without truncation, using the
same covariates and a CR1 covariance estimator clustered by examination.
Exponentiating the assistance coefficient and its normal-based Wald limits
gave the assisted-to-unassisted geometric mean time ratio and its 95%
confidence interval.

The primary accuracy test used a two-sided significance level of 0.05.
Supporting P values were nominal and exploratory. We applied no Holm
adjustment because the nonfracture analyses were descriptive.

We implemented the logistic score equations and cluster covariance estimates
directly and checked them numerically. The analysis used Python 3.12.14,
NumPy 2.3.5, pandas 2.2.3, and SciPy 1.17.0.

---

[All supplemental methods](../README.md#supplemental-methods)
