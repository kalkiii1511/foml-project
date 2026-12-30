from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import sentencepiece as spm
import sacrebleu
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from .data import DATASET, load_parallel, load_synthetic
from .inference import translate
from .model import ScratchTransformer


class ParallelRows(Dataset):
    def __init__(self, hf_rows, tokenizer, max_length, synthetic_rows=None, start=0, end=None):
        self.rows, self.tok, self.max_length = hf_rows, tokenizer, max_length
        self.synthetic_rows = synthetic_rows or []
        self.start, self.end = start, end if end is not None else len(hf_rows) + len(self.synthetic_rows)

    def __len__(self): return self.end - self.start

    def __getitem__(self, i):
        index = self.start + i
        if index < len(self.rows):
            pair = self.rows[index]["translation"]
        else:
            pair = self.synthetic_rows[index - len(self.rows)]
        en, hi = pair["en"].strip(), pair["hi"].strip()
        src = self.tok.encode(en)[:self.max_length - 1] + [self.tok.eos_id]
        tgt = [self.tok.bos_id] + self.tok.encode(hi)[:self.max_length - 2] + [self.tok.eos_id]
        return torch.tensor(src), torch.tensor(tgt)


def pad_batch(batch, pad_id):
    src, tgt = zip(*batch)
    return (torch.nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=pad_id),
            torch.nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=pad_id))


def make_tokenizer(rows, out: Path, vocab_size: int, tokenizer_from: str | None = None):
    model_path = out / "tokenizer.model"
    if model_path.exists(): return
    if tokenizer_from:
        shutil.copyfile(tokenizer_from, model_path)
        return
    corpus = out / "tokenizer-training-corpus.txt"
    with corpus.open("w", encoding="utf-8") as f:
        for row in rows:
            pair = row["translation"]
            f.write(pair["en"].replace("\n", " ") + "\n")
            f.write(pair["hi"].replace("\n", " ") + "\n")
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(out / "tokenizer"),
        vocab_size=vocab_size, model_type="bpe", hard_vocab_limit=False,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3)
    corpus.unlink(missing_ok=True)


def validate(model, tok, device, out: Path, stage: int, max_length: int):
    rows = load_parallel("validation")
    preds = translate([x["en"] for x in rows], model, tok, device, "scratch", max_length)
    refs = [x["hi"] for x in rows]
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    return {"seen_pairs": stage, "validation_examples": len(rows), "bleu": bleu, "chrf": chrf}


def main():
    p = argparse.ArgumentParser(description="Train one scratch Transformer on all IITB training pairs and evaluate data milestones.")
    p.add_argument("--output", default="runs/scratch_full")
    p.add_argument("--milestones", default="5000,20000,50000,100000,250000,500000,1000000,1659082")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--resume-from", help="Checkpoint directory from an earlier run; optimizer state is restored when available")
    p.add_argument("--synthetic", help="JSONL synthetic English/Hindi pairs to append after parallel training pairs")
    p.add_argument("--tokenizer-from", help="Reuse an existing SentencePiece model for a matched baseline/augmented comparison")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(DATASET, split="train")
    ds = ds.filter(lambda r: bool(r["translation"]["en"].strip()) and bool(r["translation"]["hi"].strip()))
    ds = ds.shuffle(seed=args.seed)
    synthetic_rows = load_synthetic(args.synthetic) if args.synthetic else []
    count = len(ds) + len(synthetic_rows)
    milestones = sorted(set(min(int(x), count) for x in args.milestones.split(",") if x.strip()))
    milestones = sorted(set(milestones + [count]))
    milestones = [m for m in milestones if m > 0]
    print(f"Training pairs available: {count}; device: {device}; milestones: {milestones}", flush=True)

    make_tokenizer(ds, out, args.vocab_size, args.tokenizer_from)
    sp = spm.SentencePieceProcessor(model_file=str(out / "tokenizer.model"))
    class Tok:
        pad_id, bos_id, eos_id = 0, 2, 3
        def encode(self, s): return sp.encode(s, out_type=int)
        def decode(self, ids): return sp.decode([int(v) for v in ids if int(v) not in (0, 2, 3)])
    tok = Tok()
    model = ScratchTransformer(sp.get_piece_size(), tok.pad_id, d_model=args.d_model,
        heads=args.heads, layers=args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    results = []
    previous = 0
    if args.resume_from:
        checkpoint = Path(args.resume_from)
        model.load_state_dict(torch.load(checkpoint / "model.pt", map_location=device, weights_only=True))
        run_path = checkpoint / "run.json"
        if run_path.exists(): previous = int(json.loads(run_path.read_text(encoding="utf-8"))["train_pairs_seen"])
        if (checkpoint / "optimizer.pt").exists():
            optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location=device, weights_only=True))
        curve_path = out / "learning_curve.json"
        if curve_path.exists(): results = json.loads(curve_path.read_text(encoding="utf-8"))
        milestones = [m for m in milestones if m > previous]
        print(f"Resuming after {previous} pairs", flush=True)

    for milestone in milestones:
        stage_rows = ParallelRows(ds, tok, args.max_length, synthetic_rows, previous, milestone)
        loader = DataLoader(stage_rows, batch_size=args.batch_size,
            shuffle=False, collate_fn=lambda b: pad_batch(b, tok.pad_id))
        for epoch in range(args.epochs):
            model.train(); loss_sum = 0.0
            for src, tgt in loader:
                src, tgt = src.to(device), tgt.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(src, tgt[:, :-1])
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                loss_sum += loss.item()
            print(f"through {milestone} examples, epoch {epoch + 1}/{args.epochs}, stage loss={loss_sum / max(1,len(loader)):.4f}", flush=True)
        checkpoint = out / f"checkpoint_{milestone:07d}"; checkpoint.mkdir(parents=True, exist_ok=True)
        torch.save(model.cpu().state_dict(), checkpoint / "model.pt"); model.to(device)
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        (checkpoint / "tokenizer.model").write_bytes((out / "tokenizer.model").read_bytes())
        (checkpoint / "run.json").write_text(json.dumps({**vars(args), "train_pairs_seen": milestone,
            "parallel_pairs": len(ds), "synthetic_pairs": len(synthetic_rows),
            "tokenizer_vocab_size": sp.get_piece_size(), "seed": args.seed}, indent=2), encoding="utf-8")
        model.eval()
        row = validate(model, tok, device, out, milestone, args.max_length)
        row["checkpoint"] = str(checkpoint)
        results.append(row)
        (out / "learning_curve.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"VALIDATION {json.dumps(row)}", flush=True)
        previous = milestone

    csv_path = out / "learning_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
    print(f"Saved learning curve to {csv_path}", flush=True)


if __name__ == "__main__": main()
