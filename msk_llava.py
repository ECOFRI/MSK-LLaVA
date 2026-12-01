"""MSK-LLaVA inference: ConvNeXt image encoder + Qwen3 language model."""

import json
import re
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from timm.models.convnext import ConvNeXt
from transformers import AutoTokenizer, GenerationConfig, Qwen3Config, Qwen3ForCausalLM

# Owner-supplied names; normalize_protocols also accepts their full-word aliases.
# Other case, punctuation and whitespace remain significant.
ALLOWED_PROTOCOLS = (
    'Ankle Rt. Lat.', 'Ankle Lt. Lat.', 'Ankle Both AP', 'Ankle Rt. AP',
    'Ankle Lt. AP', 'Ankle Both Mortise.', 'Ankle Rt. Mortise.', 'Ankle Lt. Mortise.',
    'Clavicle Both AP', 'Clavicle Both Axial',
    'Elbow Rt. AP', 'Elbow Lt. AP', 'Elbow Rt. Lat.', 'Elbow Lt. Lat.',
    'Elbow Rt. Obl.', 'Elbow Lt. Obl.',
    'Femur Rt. AP', 'Femur Lt. AP', 'Femur Rt. Lat.', 'Femur Lt. Lat.',
    'Femur Rt. Obl.', 'Femur Lt. Obl.',
    'Foot Rt. Obl.', 'Foot Lt. Obl.', 'Foot Both AP', 'Foot Rt. AP', 'Foot Lt. AP',
    'Foot Rt. Lat.', 'Foot Lt. Lat.', 'Foot Rt. Calcaneus', 'Foot Lt. Calcaneus',
    'Forearm Rt. AP', 'Forearm Lt. AP', 'Forearm Rt. Lat.', 'Forearm Lt. Lat.',
    'Forearm Rt. Obl.', 'Forearm Lt. Obl.',
    'Hand Both AP', 'Hand Rt. AP', 'Hand Lt. AP', 'Hand Both Lat.',
    'Hand Rt. Lat.', 'Hand Lt. Lat.', 'Hand Both Obl.', 'Hand Rt. Obl.', 'Hand Lt. Obl.',
    'Hand Finger Rt. AP', 'Hand Finger Lt. AP', 'Hand Finger Rt. Lat.',
    'Hand Finger Lt. Lat.', 'Hand Finger Rt. Obl.', 'Hand Finger Lt. Obl.',
    'Hip Both AP', "Hip Both AP Internal Rotation 15'", 'Hip Rt. Lat.', 'Hip Lt. Lat.',
    'Hip Rt. Translateral', 'Hip Lt. Translateral',
    'Humerus Rt. AP', 'Humerus Lt. AP', 'Humerus Rt. Lat.', 'Humerus Lt. Lat.',
    'Humerus Rt. Obl.', 'Humerus Lt. Obl.',
    'Knee Both AP', 'Knee Rt. AP', 'Knee Lt. AP', 'Knee Rt. Lat.', 'Knee Lt. Lat.',
    'Knee Both Obl.', 'Knee Rt. Obl.', 'Knee Lt. Obl.', 'Knee Both Tunnel.', 'Knee Both Skyline.',
    'Lower Leg Rt. Lat.', 'Lower Leg Lt. Lat.', 'Lower Leg Rt. Obl.',
    'Lower Leg Lt. Obl.', 'Lower Leg Rt. AP', 'Lower Leg Lt. AP',
    'Pelvis AP', 'Pelvis AP Inlet.', 'Pelvis AP Outlet', 'Pelvis Lat.',
    'Pelvis Lat. Coccyx', 'Pelvis Obl.', 'Pelvis Obl. Iliac Wing', 'Pelvis Obturator Foramen',
    'Scapula Rt. AP', 'Scapula Lt. AP', 'Scapula Rt. Lat.', 'Scapula Lt. Lat.',
    'Scapula Rt. Y-view', 'Scapula Lt. Y-view',
    'Shoulder Rt. AP', 'Shoulder Lt. AP', 'Shoulder Rt. Axial', 'Shoulder Lt. Axial',
    'Shoulder Rt. Lat.', 'Shoulder Lt. Lat.',
    'Wrist Both AP', 'Wrist Rt. AP', 'Wrist Lt. AP', 'Wrist Both Lat.',
    'Wrist Rt. Lat.', 'Wrist Lt. Lat.', 'Wrist Both Obl.', 'Wrist Rt. Obl.', 'Wrist Lt. Obl.',
    'Wrist Rt. Obl. (pisiform)', 'Wrist Lt. Obl. (pisiform)',
    'Wrist Rt. Obl. (scaphoid)', 'Wrist Lt. Obl. (scaphoid)',
)


def normalize_protocols(protocols):
    """Accept supported abbreviated/full-word names and return model-prompt labels."""
    if isinstance(protocols, (str, bytes)) or not isinstance(protocols, Sequence):
        raise ValueError("protocols must be a sequence of names from ALLOWED_PROTOCOLS.")
    abbreviations = {"Rt.": "Right", "Lt.": "Left", "Lat.": "Lateral", "Obl.": "Oblique"}

    def expand(name):
        # Split on literal spaces to preserve whitespace and replace whole terms only.
        return " ".join(abbreviations.get(term, term) for term in name.split(" "))

    allowed_labels = {expand(name) for name in ALLOWED_PROTOCOLS}
    labels = [expand(protocol) if isinstance(protocol, str) else None for protocol in protocols]
    invalid = [
        f"protocols[{i}]={protocol!r}"
        for i, (protocol, label) in enumerate(zip(protocols, labels))
        if label not in allowed_labels
    ]
    if invalid:
        raise ValueError(
            "Unsupported protocol(s): " + "; ".join(invalid) + ". "
            "Use names from ALLOWED_PROTOCOLS or their Right/Left/Lateral/Oblique "
            "equivalents, e.g. 'Knee Right AP'. "
            "Other case, punctuation and whitespace must match."
        )
    return labels


class MSKLLaVA(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.vision_encoder = ConvNeXt(
            in_chans=3, num_classes=0, global_pool="avg",
            depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536], patch_size=4,
            kernel_sizes=7, conv_mlp=False, ls_init_value=1e-6,
            norm_eps=1e-6, head_norm_first=False, drop_path_rate=0.1,
        )
        self.multi_modal_projector = torch.nn.Sequential(
            torch.nn.Linear(1536, config.hidden_size),
            torch.nn.GELU(),
            torch.nn.Linear(config.hidden_size, config.hidden_size),
        )

    def encode_images(self, pixels):
        features, _ = self.vision_encoder.forward_intermediates(pixels, indices=[-1])
        pooled = self.vision_encoder.forward_head(features).unsqueeze(1)
        patches = features.flatten(2).transpose(1, 2)
        return self.multi_modal_projector(torch.cat([pooled, patches], dim=1))


def load_model(model_path, device=None):
    """Load the supplied merged checkpoint from a local folder or Hugging Face ID."""
    directory = Path(model_path)
    if not directory.is_dir():
        if directory.is_absolute() or str(model_path).startswith("."):
            raise FileNotFoundError(f"Model directory not found: {model_path}")
        directory = Path(snapshot_download(
            str(model_path),
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
            ignore_patterns=["trainer_state.json"],
        ))
    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    fields = Qwen3Config().to_dict().keys() - {"model_type", "architectures"}
    config = Qwen3Config(**{k: v for k, v in raw.items() if k in fields})
    config._attn_implementation = "sdpa"
    model = MSKLLaVA(config)

    index = directory / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    state = {}
    for shard in shards:
        if "/" in shard or "\\" in shard or ":" in shard:
            raise ValueError("Expected checkpoint shards in the model directory.")
        for name, tensor in load_file(str(directory / shard)).items():
            if name.startswith("model.vision_tower0.head."):
                continue
            name = name.replace("model.vision_tower0.trunk.", "vision_encoder.")
            name = name.replace("model.mm_projector0.", "multi_modal_projector.")
            state[name] = tensor
    if config.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(directory)
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(
        directory, trust_remote_code=False,
        fix_mistral_regex=False,  # Keep this checkpoint's Qwen tokenizer unchanged.
    )
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return model.to(device=device, dtype=torch.float32).eval(), tokenizer


def preprocess_image(path):
    """Preserve the training pipeline's 16-bit values, axis transpose and normalization."""
    with Image.open(path) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Use PNG or JPEG images.")
        bits = 8
        if image.format == "PNG":
            with open(path, "rb") as stream:
                bits = stream.read(26)[24]
        if bits == 16:
            if image.mode not in ("I", "I;16", "I;16L", "I;16B"):
                raise ValueError("16-bit PNG input must be grayscale.")
            pixels = torch.from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0)
        else:
            pixels = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
            pixels = pixels.permute(2, 0, 1)
    pixels = pixels.transpose(-2, -1).contiguous()
    pixels = F.interpolate(pixels.unsqueeze(0), size=(1024, 1024), mode="area")[0]
    scale = 256.0 if bits == 8 else 1.0
    pixels = (pixels - 16250.71 / scale) / (17877.68 / scale)
    if pixels.shape[0] == 1:
        pixels = pixels.repeat(3, 1, 1)
    return pixels.contiguous()


@torch.inference_mode()
def generate_report(model, tokenizer, images, protocols, max_new_tokens=256):
    """Generate a report from 1-8 images and supported acquisition protocol names."""
    labels = normalize_protocols(protocols)
    if not 1 <= len(images) <= 8 or len(images) != len(labels):
        raise ValueError("Provide 1-8 images with one protocol per image.")
    image_text = "\n".join(f"{label}<image>" for label in labels)
    prompt = (
        "<|im_start|>system\n"
        "You are an expert radiologist specializing in musculoskeletal X-rays. "
        "Provide accurate and concise analyses based on the input data.<|im_end|>\n"
        "<|im_start|>user\n"
        "Illustrate the plain radiograph through a descriptive explanation.\n"
        f"{image_text}<|im_end|>\n<|im_start|>assistant\n"
    )
    pixels = torch.stack([preprocess_image(path) for path in images]).to(model.device)
    visual = model.encode_images(pixels)
    embedding = model.get_input_embeddings()
    pieces = []
    for i, chunk in enumerate(prompt.split("<image>")):
        ids = torch.tensor(tokenizer.encode(chunk, add_special_tokens=False), device=model.device)
        pieces.append(embedding(ids))
        if i < len(images):
            pieces.append(visual[i])
    inputs = torch.cat(pieces).unsqueeze(0)
    if inputs.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Images and generation length exceed the model context.")
    generated = model.generate(
        inputs_embeds=inputs,
        attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long, device=model.device),
        max_new_tokens=max_new_tokens, do_sample=False,
    )
    report = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
    return re.sub(r"^<think>\s*</think>\s*", "", report)
