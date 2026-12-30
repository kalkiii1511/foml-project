from __future__ import annotations

import argparse
import json
from pathlib import Path

import sacrebleu

from .data import load_parallel, load_synthetic
from .inference import load_model, translate


def main():
    p = argparse.ArgumentParser(); p.add_argument("--model-dir", required=True)
    p.add_argument("--model", choices=["scratch", "pretrained"], required=True); p.add_argument("--model-name")
    p.add_argument("--max-test", type=int); p.add_argument("--max-length", type=int, default=128); p.add_argument("--direction", choices=["en-hi", "hi-en"], default="en-hi")
    p.add_argument("--output"); p.add_argument("--test-file", help="Optional local JSONL parallel data with en/hi fields"); args = p.parse_args()
    rows = load_synthetic(args.test_file) if args.test_file else load_parallel("test", args.max_test)
    if args.test_file and args.max_test: rows = rows[:args.max_test]
    model, tok, device = load_model(args.model_dir, args.model, args.model_name)
    source_key, target_key = ("en", "hi") if args.direction == "en-hi" else ("hi", "en")
    preds = translate([r[source_key] for r in rows], model, tok, device, args.model, args.max_length, direction=args.direction)
    refs = [r[target_key] for r in rows]
    bleu_metric = sacrebleu.metrics.BLEU()
    bleu = bleu_metric.corpus_score(preds, [refs]); chrf = sacrebleu.corpus_chrf(preds, [refs])
    print(f"examples={len(rows)} BLEU={bleu.score:.2f} chrF={chrf.score:.2f}")
    print("SacreBLEU signature:", bleu_metric.get_signature())
    if args.output:
        run_path = Path(args.model_dir) / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
        result = {"model": args.model, "model_dir": args.model_dir, "run_config": run,
                  "train_pairs": run.get("train_pairs"), "examples": len(rows),
                  "bleu": bleu.score, "chrf": chrf.score, "sacrebleu_signature": str(bleu_metric.get_signature()),
                  "direction": args.direction, "predictions": [{"source": r[source_key], "reference": r[target_key], "prediction": pred}
                                  for r, pred in zip(rows, preds)]}
        dest = Path(args.output); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Saved", dest)


if __name__ == "__main__": main()
