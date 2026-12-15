# Report generation with comparator models

We evaluated MSK-LLaVA and seven open-weight vision–language models on the
same radiographs from 100 internal and 116 external examinations. We ran
one examination at a time in a fixed order. Each comparator used its own
image preprocessing and chat template, with equivalent instructions for
report generation. We did not fine-tune the comparators.

## Checkpoints and decoding

All eight models ran in bfloat16 (BF16). The [example script](../example.py)
uses float32, so its outputs can differ from those in the study.

| Model | Inference backend | Checkpoint or identifier |
| --- | --- | --- |
| MSK-LLaVA | Local | [Final checkpoint](model_and_training.md#report-generation) |
| Gemma 4 31B IT | Ollama | `gemma4:31b-it-bf16` |
| MedGemma 27B IT | Ollama | `medgemma:27b-it-bf16` |
| MedGemma 1.5 4B IT | Ollama | `medgemma1.5:4b-it-bf16` |
| Qwen3.8 27B | Ollama | `qwen3.8:27b-bf16` |
| Lingshu-32B | Hugging Face | `lingshu-medical-mllm/Lingshu-32B` |
| Fleming-VL-38B | Hugging Face | `IQuestLab/Fleming-VL-38B` |
| MedDr-40B | Hugging Face | `Sunanhe/MedDr_0401` |

MSK-LLaVA received the collated image tensors directly. We used greedy
decoding (`do_sample=False`) for MSK-LLaVA and the three Hugging Face
comparators. The MSK-LLaVA settings `top_p=0.9` and `top_k=0` had no effect
with sampling disabled. For the four Ollama models, the wrapper requested
`temperature=0.0` and `top_p=0.9`.

## Image inputs and reasoning settings

| Model | Input size (pixels) | Reasoning mode | Repetition penalty |
| --- | --- | --- | ---: |
| MSK-LLaVA | 1024 × 1024 | Off | 1.0 |
| Gemma 4 31B IT | 1024 × 1024 | On | 1.0 |
| MedGemma 27B IT | 896 × 896 | No separate mode | 1.0 |
| MedGemma 1.5 4B IT | 896 × 896 | No separate mode | 1.05 |
| Qwen3.8 27B | 1024 × 1024 | On | 1.0 |
| Lingshu-32B | 1036 × 1036, resized from 1024 × 1024 | No separate mode | 1.05 |
| Fleming-VL-38B | 448 × 448 per tile, nine tiles and one thumbnail per radiograph | Native template, no additional chain-of-thought prompt | 1.0 |
| MedDr-40B | 448 × 448 | No separate mode | 1.05 |

The Gemma 3 architecture supports multiple images. At the time of the study,
the MedGemma 27B model card stated that multi-image comprehension had yet to
be evaluated.

We used the same [report labeler](labeler_and_reader_study.md#label-extraction)
to extract findings from each model's output for comparison with the expert
reference standard.

---

[All supplemental methods](../README.md#supplemental-methods)
