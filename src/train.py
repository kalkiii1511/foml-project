from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .data import load_parallel, load_synthetic
from .model import ScratchTransformer

DEFAULT_EN_HI = "Helsinki-NLP/opus-mt-en-hi"
DEFAULT_HI_EN = "Helsinki-NLP/opus-mt-hi-en"


class PairDataset(Dataset):
    def __init__(self, pairs, tokenizer, model_kind, max_len, direction):
        self.pairs, self.tok, self.kind, self.max_len, self.direction = pairs, tokenizer, model_kind, max_len, direction

    def __len__(self): return len(self.pairs)

    def __getitem__(self, i):
        en, hi = self.pairs[i]["en"], self.pairs[i]["hi"]
        source, target = (en, hi) if self.direction == "en-hi" else (hi, en)
        if self.kind == "scratch":
            a = self.tok.encode(source)[:self.max_len - 1]
            b = self.tok.encode(target)[:self.max_len - 2]
            return torch.tensor(a + [self.tok.eos_id]), torch.tensor([self.tok.bos_id] + b + [self.tok.eos_id])
        x = self.tok(source, truncation=True, max_length=self.max_len, return_tensors="pt").input_ids[0]
        y = self.tok(text_target=target, truncation=True, max_length=self.max_len, return_tensors="pt").input_ids[0]
        return x, y


def pad_batch(batch, pad):
    xs, ys = zip(*batch)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=pad)
    y = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=pad)
    return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["scratch", "pretrained"], required=True)
    p.add_argument("--model-name")
    p.add_argument("--direction", choices=["en-hi", "hi-en"], default="en-hi")
    p.add_argument("--output", required=True)
    p.add_argument("--synthetic")
    p.add_argument("--train-file", help="Optional local JSONL parallel data with en/hi fields")
    p.add_argument("--init-checkpoint", help="Optional scratch model.pt used to continue training")
    p.add_argument("--tokenizer-from", help="Optional SentencePiece model to reuse")
    p.add_argument("--max-train", type=int)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if args.model_name is None and args.model == "pretrained":
        args.model_name = DEFAULT_EN_HI if args.direction == "en-hi" else DEFAULT_HI_EN
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    if args.train_file:
        train_pairs = load_synthetic(args.train_file)
        if args.max_train and len(train_pairs) > args.max_train:
            rng = random.Random(args.seed); rng.shuffle(train_pairs); train_pairs = train_pairs[:args.max_train]
    else:
        train_pairs = load_parallel("train", args.max_train, seed=args.seed)
    if args.synthetic:
        train_pairs += load_synthetic(args.synthetic)

    if args.model == "scratch":
        import sentencepiece as spm
        tok_path = out / "tokenizer.model"
        if not tok_path.exists() and args.tokenizer_from:
            shutil.copyfile(args.tokenizer_from, tok_path)
        if not tok_path.exists():
            corpus = out / "tokenizer-corpus.txt"
            corpus.write_text("\n".join(s for r in train_pairs for s in (r["en"], r["hi"])), encoding="utf-8")
            spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(out / "tokenizer"),
                vocab_size=args.vocab_size, model_type="bpe", hard_vocab_limit=False,
                pad_id=0, unk_id=1, bos_id=2, eos_id=3)
            corpus.unlink(missing_ok=True)
        sp = spm.SentencePieceProcessor(model_file=str(tok_path))
        class Tok:
            pad_id, bos_id, eos_id = 0, 2, 3
            def encode(self, s): return sp.encode(s, out_type=int)
            def decode(self, ids): return sp.decode([int(v) for v in ids if int(v) not in (0, 2, 3)])
        tok = Tok(); model = ScratchTransformer(sp.get_piece_size(), tok.pad_id,
            d_model=args.d_model, heads=args.heads, layers=args.layers).to(device)
        if args.init_checkpoint:
            model.load_state_dict(torch.load(args.init_checkpoint, map_location=device, weights_only=True))
    else:
        tok = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name).to(device)
        if "hin_Deva" in tok.get_vocab():
            model.config.forced_bos_token_id = tok.convert_tokens_to_ids("hin_Deva")

    loader = DataLoader(PairDataset(train_pairs, tok, args.model, args.max_length, args.direction),
        batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: pad_batch(b, tok.pad_token_id if args.model == "pretrained" else tok.pad_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train(); total = 0.0
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device); opt.zero_grad()
            if args.model == "scratch":
                logits = model(src, tgt[:, :-1])
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=tok.pad_id)
            else:
                labels = tgt.masked_fill(tgt.eq(tok.pad_token_id), -100)
                loss = model(input_ids=src, attention_mask=src.ne(tok.pad_token_id), labels=labels).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / max(1, len(loader)):.4f}")
    if args.model == "scratch":
        torch.save(model.cpu().state_dict(), out / "model.pt")
    else:
        model.save_pretrained(out); tok.save_pretrained(out)
    (out / "run.json").write_text(json.dumps({**vars(args), "train_pairs": len(train_pairs)}, indent=2))


if __name__ == "__main__": main()
