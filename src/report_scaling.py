from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(); p.add_argument("--curve", default="runs/scratch_full/learning_curve.json")
    p.add_argument("--output", default="results/scratch_scaling.md"); args = p.parse_args()
    rows = json.loads(Path(args.curve).read_text(encoding="utf-8"))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Scratch Transformer data-scaling results", "",
        "A single scratch Transformer was trained progressively through a fixed-seed shuffle of the IITB training split. At each milestone, it had consumed the preceding cumulative number of unique, non-empty parallel pairs. The tokenizer (8,000-token target vocabulary), architecture (2 layers, hidden size 128, 4 heads), optimizer, and training settings were held fixed. One pass was made over each pair; 520 validation examples were scored at each checkpoint.", "",
        "| Training pairs seen | Validation examples | BLEU | chrF |", "|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['seen_pairs']:,} | {r['validation_examples']:,} | {r['bleu']:.3f} | {r['chrf']:.2f} |")
    if len(rows) >= 2:
        first, last = rows[0], rows[-1]
        lines += ["", "## Reading the curve", "",
            f"From {first['seen_pairs']:,} to {last['seen_pairs']:,} training pairs, validation BLEU changed from {first['bleu']:.3f} to {last['bleu']:.3f}, and chrF changed from {first['chrf']:.2f} to {last['chrf']:.2f}.",
            "The validation scores show whether more examples helped this particular training run. They are not a test-set result and should not be compared directly with the earlier 5,000-pair experiment, which used a different tokenizer and training setup.", ""]
    test_path = Path("results/scratch_full_test.json")
    if test_path.exists():
        test = json.loads(test_path.read_text(encoding="utf-8"))
        train_count = test.get("train_pairs") or 1652981
        lines += ["## Full-data test result", "",
            f"The final checkpoint, trained on {train_count:,} usable pairs, scored BLEU {test['bleu']:.3f} and chrF {test['chrf']:.2f} on all {test['examples']:,} official test examples. This is the one-epoch full-data run, not a fully tuned model.", ""]
        if test.get("predictions"):
            lines += ["## Example outputs", "", "| English | Reference Hindi | Model Hindi |", "|---|---|---|"]
            for pred in test["predictions"][:3]:
                cells = [pred["en"], pred["reference_hi"], pred["predicted_hi"]]
                lines.append("| " + " | ".join(s.replace("|", "\\|").replace("\n", " ") for s in cells) + " |")
            lines.append("")
    lines += ["## Scope", "",
        "The checkpoint progression uses one epoch-equivalent pass over the full stream in total: examples seen at each later checkpoint are new shuffled pairs, while the same model and optimizer continue from the previous checkpoint. This measures learning as additional unique data arrives, rather than retraining independent models at each size.",
        "The 8,000-token tokenizer was trained on the full parallel training split before model training. Checkpoints are saved under `runs/scratch_full/`.", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__": main()
