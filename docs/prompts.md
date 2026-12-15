# Report refinement and prompts

A single report in the institutional picture archiving and communication
system (PACS) could describe several projections, both sides, or more than one
body part. Pairing that report with every radiograph would sometimes assign a
finding to the wrong image. We first standardized the report for the target
body part, then selected findings for each view. These image-level reports
supplied the text for [MSK-SigLIP training](model_and_training.md#image-text-alignment).

Both steps used text alone. Llama 3.3 70B Instruct ran through Ollama on two
NVIDIA H100 GPUs with the `lmstudio-community` Q8_0 GGUF weights. For the
examination step, we set `temperature=0.7`, `top_p=0.9`, and
`repeat_penalty=1.0`.

## Examination-level standardization

The first prompt asked the model to expand abbreviations, retain findings for
the target body part, and exclude findings that could not be assessed on plain
radiographs. Its two examples concern the hip and the ankle.

| Placeholder | Input |
| --- | --- |
| `[study_protocol]` | Acquisition protocols for the examination |
| `[target_body_part]` | Body part of interest |
| `[abbreviated_report]` | Original radiograph report from PACS |
| `[ctmr_report_str]` | Eligible CT or MRI examination name followed by its report, or an empty string |

### Auxiliary CT and MRI reports

We included a CT or MRI report only if the examination took place on the same
calendar date and had the same body-part category as the radiographic
examination. We used 15 categories (ankle, clavicle, elbow, femur, foot,
forearm, hand, hip, upper arm, knee, lower leg, pelvis, scapula, shoulder,
and wrist).

This applied to 21,806 of 1,404,105 radiograph–report pairs (1.55%). The
prompt instructed the model to exclude findings visible only on CT or MRI.
We did not quantify how often such findings remained in the refined text.

## Radiograph-level refinement

The second prompt paired the standardized report with a single acquisition
protocol. In the worked example, the report describes a right ankle fracture
and bilateral osteoarthritis and osteopenia. For the left AP view, the example
retains the bilateral findings and omits the right ankle fracture.

| Placeholder | Input |
| --- | --- |
| `[clinical_information]` | `clinical information` from the standardized report |
| `[protocol]` | `plain_radiography_technique` from the standardized report |
| `[finding]`, `[conclusion]`, `[recommendation]` | Corresponding report fields |
| `[target_protocol]` | Body part, laterality, and projection, e.g., `Ankle Lt. AP` |
| `[target_visible_structures]` | Protocol-specific lists of clearly visible and partially visible or overlapping structures |

The lists described the expected field of view. The model had no access to
image pixels at either step, so the procedure could not verify that a finding
was visible on a particular radiograph.

## Requested JSON fields

Both prompts requested the same 18 keys. The eight finding fields take one of
four values. `positive` indicates presence, `negative` indicates explicit
absence, `uncertain` indicates doubt, and `not mentioned` indicates that the
report is silent.

| Key | Type | Content |
| --- | --- | --- |
| `clinical information` | String | Clinical context |
| `plain_radiography_technique` | String | Radiographic technique |
| `finding` | String | Findings for the target anatomy |
| `conclusion` | String | Impression |
| `recommendation` | String | Recommendations |
| `further_study_needed` | Boolean | `true` or `false` |
| `is_fracture_exist` | Boolean | `true` or `false` |
| `abnormal` | Boolean | `true` or `false` |
| `keyword` | Array | Key terms |
| `fracture` | String | Finding label |
| `soft_tissue_swelling` | String | Finding label |
| `joint_effusion` | String | Finding label |
| `arthritis` | String | Finding label |
| `osteopenia` | String | Finding label |
| `foreign_body` | String | Finding label |
| `prosthetic_hardware` | String | Finding label |
| `joint_dislocation` | String | Finding label |
| `interval_change` | String | `improved`, `worsened`, `no change`, `uncertain`, or `not mentioned` |

We discarded outputs that failed JSON parsing. When the examination-level
parser returned several objects, we kept the first. Parsing alone did not
verify that all keys and values matched the schema. For example, all three
worked examples contain the Boolean `is_fracture_exist` but omit the separate
`fracture` label.

The [six-finding labeler](labeler_and_reader_study.md#label-extraction) used
for evaluation operated separately on generated reports.

## Prompt templates

The plain-text files include the worked examples and the start of the
assistant response. Square brackets in the final input block mark values
filled at runtime.

[Examination template (.txt)](../prompts/examination_standardization.txt)

<details>
<summary>Examination standardization with hip and ankle examples</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a skillful radiologist tasked with generating structured radiologic reports.
Write a standardized radiologic report for a plain radiograph based on the provided abbreviated X-ray report and CT/MRI report.
The output must be a valid JSON-formatted string with the following keys:
- "clinical information"
- "plain_radiography_technique"
- "finding"
- "conclusion"
- "recommendation"
- "further_study_needed" (boolean)
- "is_fracture_exist" (boolean)
- "abnormal" (boolean)
- "keyword" (list of key terms)
- "fracture"
- "soft_tissue_swelling"
- "joint_effusion"
- "arthritis"
- "osteopenia"
- "foreign_body"
- "prosthetic_hardware"
- "joint_dislocation"
- "interval_change" ("improved", "worsened", "no change", "uncertain", or "not mentioned")

For the following fields:
`fracture`, `soft_tissue_swelling`, `joint_effusion`, `arthritis`, `osteopenia`, `foreign_body`, `prosthetic_hardware`, `joint_dislocation`,
the value must be one of the following: `"positive"`, `"negative"`, `"not mentioned"`, or `"uncertain"`.

Instructions:
- Include only findings that are related to the target body part on plain radiograph.
- Do not include any findings not visible on plain radiograph (e.g., bone marrow edema).
- Ignore findings from other body parts.
- Assume that any relevant finding not mentioned is `"not mentioned"`.
- Include all critical information present in the input report.
- Detect whether the report mentions any interval change (e.g., improvement, worsening, or stability over time), and assign an appropriate value to `"interval_change"`.
- Avoid using medical abbreviations. All medical terms must be written in full.

Example Inputs and Outputs:
INPUT
    Study protocol : Hip AP, Hip Lat
    Target body part : hip
    X-ray report : "Rt. proximal femur intertrochanteric fracture with displacement. There is joint effusion in right elbow. Equivocal Osteopenia."
    Hip 3D CT report : "Rt. intertrochanteric fracture.
    - Evans-Jensen classification type V, involving greater and lesser trochanter.
    - externally rotated distal segment.

    Clinical history: trauma
    Comparison: no prior comparison available."

OUTPUT
    ```json
    {
        "clinical information" : "trauma",
        "plain_radiography_technique" : "Anteroposterior and lateral plain radiographs of the hip were taken.",
        "finding" : "Right proximal femur shows an intertrochanteric fracture with displacement. The fracture involves the greater and lesser trochanter. The distal segment of the femur is externally rotated. ",
        "conclusion" : "The radiographic findings are consistent with a displaced right intertrochanteric fracture of the femur, involving both trochanters and associated with external rotation of the distal femoral segment. ",
        "recommendation" : "Orthopedic consultation for management of the right hip fracture. Follow-up imaging may be beneficial for monitoring fracture healing.",
        "further_study_needed" : true,
        "is_fracture_exist" : true,
        "abnormal" : true,
        "keyword" : ["fracture", "intertrochanteric fracture"],
        "soft_tissue_swelling" : "not mentioned",
        "joint_effusion" : "not mentioned",
        "arthritis" : "not mentioned",
        "osteopenia": "uncertain",
        "foreign_body": "not mentioned",
        "prosthetic_hardware": "not mentioned",
        "joint_dislocation": "not mentioned",
        "interval_change": "not mentioned"
    }

INPUT
    Study protocol : Ankle Rt. AP, Ankle Rt. Lat.
    Target body part : ankle
    X-ray report : "Right ankle shows a bimalleolar fracture with displacement. Lumbar spine shows spondylosis and old compression fracture of T12 vertebral body. Degenerative spondylolisthesis is noted at L4/5. Multilevel disc space narrowing is seen in the lumbar spine. Cortical irregularity is noted at the ulnar styloid process, but fracture cannot be ruled out. Chondrocalcinosis is seen in the right wrist. An accessory ossicle is noted distal to the ulnar styloid."

    Clinical history: trauma
    Comparison: no prior comparison available."

OUTPUT
    ```json
    {
        "clinical information" : "trauma",
        "plain_radiography_technique" : "Anteroposterior and lateral plain radiographs of the right ankle were obtained.",
        "finding": "There is a displaced bimalleolar fracture in the right ankle.",
        "conclusion": "The radiographic findings are consistent with a displaced bimalleolar fracture of the right ankle.",
        "recommendation": "Orthopedic consultation for management of the right bimalleolar fracture. Follow-up imaging may be beneficial for monitoring fracture healing.",
        "further_study_needed" : true,
        "is_fracture_exist" : true,
        "abnormal" : true,
        "keyword" : ["fracture", "bimalleolar fracture"],
        "soft_tissue_swelling" : "not mentioned",
        "joint_effusion" : "not mentioned",
        "arthritis" : "not mentioned",
        "osteopenia": "not mentioned",
        "foreign_body": "not mentioned",
        "prosthetic_hardware": "not mentioned",
        "joint_dislocation": "not mentioned",
        "interval_change": "not mentioned"
     }

INPUT
    Study protocols : "[study_protocol]"
    Target body part : "[target_body_part]"
    X-ray report : "[abbreviated_report]"
    [ctmr_report_str]

    <|eot_id|><|start_header_id|>assistant<|end_header_id|>OUTPUT
    ```json
````

</details>

[Radiograph template (.txt)](../prompts/radiograph_refinement.txt)

<details>
<summary>Radiograph refinement with a left ankle AP example</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>Be a helpful assistant.
You are a skillful radiologist tasked with generating structured radiologic reports.
You have a original radiologic report that covers multiple musculoskeletal X-rays.
Your task is to write a radiologic report for a single target X-ray based on the information provided in the original report
You must follow these principles:

Describe only the findings visible in the target X-ray.
If the original report describes a finding (e.g., fracture or swelling) in the right ankle, it implies that the finding is visible on the right ankle X-ray. If your target X-ray is for the left ankle, you should assume that the same finding is not visible, unless explicitly described for the left side.

Infer findings only if they are expected to be visible in the given X-ray view.
- For instance, a finding like "dorsal angulation" is not reliably seen in an anteroposterior (AP) view, so you must not describe it when interpreting an AP view.
Similarly:
- Joint space narrowing or osteophytes may be seen on weight-bearing or AP views, but not reliably on lateral views.
- Posterior malleolar fractures are more readily seen on lateral views than AP views.
- Alignment issues in the sagittal plane (e.g., dorsal or volar angulation) cannot be assessed from an AP view. Be mindful of the visibility of each finding in the actual projection view.

Make sure to describe any relevant findings for anatomical structures explicitly listed in the target protocol description.
- These are expected to be visible in the given projection.
- For example, if the protocol description states that the talus or ankle joint space is visible in the view, then those structures should be evaluated and included in the report.

Do not include findings outside of the target body part.
- For example, exclude tibial shaft abnormalities when reading an ankle-only view.

Do not describe findings that are not visible on plain radiographs.
- Findings such as bone marrow edema or cartilage defects should be excluded.

Assume any relevant but unmentioned findings as "not mentioned" in the structured output.
Check for and reflect any interval change (e.g., improvement, worsening, or no change) only if it is described in the report. Use "not mentioned" if no interval change is addressed.

The output must be a valid JSON-formatted string with the following keys:
- "clinical information"
- "plain_radiography_technique"
- "finding"
- "conclusion"
- "recommendation"
- "further_study_needed" (boolean)
- "is_fracture_exist" (boolean)
- "abnormal" (boolean)
- "keyword" (list of key terms)
- "fracture"
- "soft_tissue_swelling"
- "joint_effusion"
- "arthritis"
- "osteopenia"
- "foreign_body"
- "prosthetic_hardware"
- "joint_dislocation"
- "interval_change" ("improved", "worsened", "no change", "uncertain", or "not mentioned")

For the following fields:
`fracture`, `soft_tissue_swelling`, `joint_effusion`, `arthritis`, `osteopenia`, `foreign_body`, `prosthetic_hardware`, `joint_dislocation`,
the value must be one of the following: `"positive"`, `"negative"`, `"not mentioned"`, or `"uncertain"`.

Instructions:
- Include only findings that are related to the target body part on plain radiograph.
- Do not include any findings not visible on plain radiograph (e.g., bone marrow edema).
- Ignore findings from other body parts.
- Assume that any relevant finding not mentioned is `"not mentioned"`.
- Include all critical information present in the input report.
- Detect whether the report mentions any interval change (e.g., improvement, worsening, or stability over time), and assign an appropriate value to `"interval_change"`.
- Avoid using medical abbreviations. All medical terms must be written in full.

INPUT
Original X-ray clinical information : "trauma"
Original X-ray protocol : "Anteroposterior plain radiographs of the both ankles were taken."
Original X-ray report finding : "There is a displaced bimalleolar fracture in the right ankle. Osteopenia is noted on both ankles. Underlying severe osteoarthritis at both ankles."
Original X-ray report conclusion : "The radiographic findings are consistent with a displaced bimalleolar fracture of the right ankle."
Original X-ray report recommendation": "Orthopedic consultation for management of the right bimalleolar fracture. Follow-up imaging may be beneficial for monitoring fracture healing.",
Target X-ray protocol : "Ankle Lt. AP"
Target Protocol View Visible Structures :
{
    "Clearly visible structures": [
        "Distal tibial epiphysis",
        "Tibial plafond",
        "Medial malleolus",
        "Distal fibula",
        "Lateral malleolus",
        "Talus",
        "Talar dome",
        "Navicular bone",
        "Cuneiform bones (1st, 2nd, 3rd)",
        "Base of the 1st metatarsal",
        "Base of the 2nd metatarsal",
        "Base of the 3rd metatarsal",
        "Talocrural joint"
    ],
    "Partially visible or overlapping structures": [
        "Distal tibial diaphysis",
        "Distal fibular diaphysis",
        "Distal tibiofibular syndesmosis",
        "Calcaneus (superior aspect)",
        "Cuboid",
        "Base of the 4th metatarsal",
        "Base of the 5th metatarsal",
        "Posterior malleolus"
    ]
}

OUTPUT
```json
{
    "clinical information" : "trauma",
    "plain_radiography_technique" : "Anteroposterior plain radiograph of the left ankle was taken.",
    "finding" : "No acute fracture in the left ankle. Severe osteoarthritis at left ankle. Osteopenia is noted. ",
    "conclusion" : "Severe osteoarthritis at left ankle.",
    "recommendation" : "No further study is recommended.",
    "further_study_needed" : false,
    "is_fracture_exist" : false,
    "abnormal" : true,
    "keyword" : ["osteoarthritis", "osteopenia"],
    "soft_tissue_swelling" : "not mentioned",
    "joint_effusion" : "not mentioned",
    "arthritis" : "positive",
    "osteopenia": "positive",
    "foreign_body": "not mentioned",
    "prosthetic_hardware": "not mentioned",
    "joint_dislocation": "not mentioned",
    "interval_change": "not mentioned"
}
INPUT
Original X-ray clinical information : "[clinical_information]"
Original X-ray protocol : "[protocol]"
Original X-ray report finding : "[finding]"
Original X-ray report conclusion : "[conclusion]"
Original X-ray report recommendation": "[recommendation]",
Target X-ray protocol : "[target_protocol]"
Target Protocol View Visible Structures :
"[target_visible_structures]"

<|eot_id|><|start_header_id|>assistant<|end_header_id|>OUTPUT
```json
````

</details>

---

[All supplemental methods](../README.md#supplemental-methods)
