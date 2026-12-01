from pathlib import Path

from msk_llava import generate_report, load_model, normalize_protocols

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "weight"  # Or "ECOFRI/MSK-LLaVA" to download from Hugging Face.

# Each folder contains 1.png, 2.png, ... in the same order as its protocols.
# Full-word protocol names are shown below; their supported abbreviations also work.
EXAMPLES = [
    ("Foot", "example1", [
        "Foot Right Oblique",
        "Foot Left Lateral",
        "Foot Right AP",
        "Foot Left AP",
        "Foot Left Oblique",
        "Foot Right Lateral",
    ]),
    ("Knee", "example2", [
        "Knee Right AP",
        "Knee Right Lateral",
        "Knee Left Lateral",
        "Knee Left AP",
    ]),
    ("Shoulder", "example3", [
        "Shoulder Right Axial",
        "Shoulder Left Axial",
        "Shoulder Right Lateral",
        "Shoulder Right AP",
        "Shoulder Left Lateral",
        "Shoulder Left AP",
    ]),
]

if __name__ == "__main__":
    # Fail on unsupported names before loading the model checkpoint.
    for _, _, protocols in EXAMPLES:
        normalize_protocols(protocols)
    model, tokenizer = load_model(MODEL_PATH)
    for name, folder, protocols in EXAMPLES:
        images = [ROOT / "images" / folder / f"{i}.png" for i in range(1, len(protocols) + 1)]
        print(f"\n[{name}]", flush=True)
        print(generate_report(model, tokenizer, images, protocols), flush=True)
