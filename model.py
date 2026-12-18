"""Shared Transformer model registry and loading helpers.

Training starts from multilingual OPUS-MT encoder-decoder Transformer weights,
then updates them on Levantine dialect pairs. It never trains on test data.
"""
from pathlib import Path
import torch
from transformers import MarianTokenizer, MarianMTModel

MODEL_SPECS = {
    "ar_to_en": {"checkpoint": "Helsinki-NLP/opus-mt-ar-en", "output": "dialect_to_english"},
    "en_to_ar": {"checkpoint": "Helsinki-NLP/opus-mt-en-ar", "output": "english_to_dialect"},
}


def load_transformer(checkpoint_or_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Marian checkpoints need MarianTokenizer; AutoTokenizer fails to map the
    # installed MarianConfig in some recent Transformers builds.
    tokenizer = MarianTokenizer.from_pretrained(str(checkpoint_or_path))
    # Official Helsinki-NLP OPUS-MT releases may store trusted weights in the
    # legacy PyTorch pickle format. PyTorch 2.6 defaults to weights_only=True,
    # which rejects that serialization before Transformers can load it.
    model = MarianMTModel.from_pretrained(
        str(checkpoint_or_path), weights_only=False
    ).to(device).eval()
    return tokenizer, model


def tuned_path(project_root, direction):
    return Path(project_root) / "models" / MODEL_SPECS[direction]["output"]
