from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import sentencepiece as spm

from .model import ScratchTransformer


def load_model(model_dir: str, kind: str, model_name: str | None = None):
    path = Path(model_dir); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if kind == "pretrained":
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
    else:
        sp = spm.SentencePieceProcessor(model_file=str(path / "tokenizer.model"))
        class Tok:
            pad_id, bos_id, eos_id = 0, 2, 3
            def encode(self, s): return sp.encode(s, out_type=int)
            def decode(self, ids): return sp.decode([int(v) for v in ids if int(v) not in (0, 2, 3)])
        tok = Tok()
        run_config = {}
        if (path / "run.json").exists():
            import json
            run_config = json.loads((path / "run.json").read_text(encoding="utf-8"))
        model = ScratchTransformer(sp.get_piece_size(), tok.pad_id,
            d_model=run_config.get("d_model", 256), heads=run_config.get("heads", 4),
            layers=run_config.get("layers", 4)).to(device)
        model.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True)); model.eval()
    return model, tok, device


@torch.no_grad()
def translate(texts, model, tok, device, kind, max_length=128, direction="en-hi"):
    outputs = []
    for start in range(0, len(texts), 16):
        chunk = texts[start:start + 16]
        if kind == "pretrained":
            batch = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
            kwargs = {}
            if "hin_Deva" in tok.get_vocab():
                kwargs["forced_bos_token_id"] = tok.convert_tokens_to_ids("hin_Deva")
            ids = model.generate(**batch, max_new_tokens=max_length, num_beams=1, **kwargs)
            outputs.extend(tok.batch_decode(ids, skip_special_tokens=True))
        else:
            seqs = [tok.encode(x)[:max_length - 1] + [tok.eos_id] for x in chunk]
            src = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seqs], batch_first=True, padding_value=tok.pad_id).to(device)
            ys = torch.full((len(chunk), 1), tok.bos_id, dtype=torch.long, device=device)
            for _ in range(max_length - 1):
                next_id = model(src, ys)[:, -1].argmax(-1, keepdim=True)
                ys = torch.cat([ys, next_id], dim=1)
                if next_id.eq(tok.eos_id).all(): break
            outputs.extend(tok.decode(row.tolist()) for row in ys[:, 1:])
    return outputs
