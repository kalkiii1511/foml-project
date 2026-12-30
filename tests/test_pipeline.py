import json

import torch

from src.data import _get_pair, load_synthetic
from src.model import ScratchTransformer


def test_get_pair_accepts_iitb_translation_record():
    assert _get_pair({"translation": {"en": "Hello", "hi": "नमस्ते"}}) == ("Hello", "नमस्ते")


def test_get_pair_rejects_empty_and_multiline():
    assert _get_pair({"translation": {"en": "", "hi": "नमस्ते"}}) is None
    assert _get_pair({"translation": {"en": "Hello\nthere", "hi": "नमस्ते"}}) is None


def test_load_synthetic_keeps_valid_pairs(tmp_path):
    file = tmp_path / "synthetic.jsonl"
    file.write_text(json.dumps({"en": "A sentence", "hi": "एक वाक्य"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_synthetic(file) == [{"en": "A sentence", "hi": "एक वाक्य"}]


def test_scratch_transformer_output_shape():
    model = ScratchTransformer(vocab_size=32, pad_id=0, d_model=16, heads=4, layers=1, ff=32)
    src = torch.tensor([[4, 5, 3], [7, 3, 0]])
    tgt = torch.tensor([[2, 8], [2, 9]])
    assert model(src, tgt).shape == (2, 2, 32)
