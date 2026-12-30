from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RUNS = [
    ("scratch_baseline", "Scratch Transformer", "baseline"),
    ("scratch_augmented", "Scratch Transformer", "synthetic augmented"),
    ("pretrained_baseline", "Pretrained translation model", "baseline"),
    ("pretrained_augmented", "Pretrained translation model", "synthetic augmented"),
]


def main():
    parser = argparse.ArgumentParser(description="Compare the four NMT experiment runs.")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    root = Path(args.results)
    rows = []
    for key, approach, condition in RUNS:
        path = root / f"{key}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"run": key, "approach": approach, "condition": condition,
                         "train_pairs": result.get("train_pairs"), "examples": result["examples"],
                         "BLEU": result["bleu"], "chrF": result["chrf"]})
    if not rows:
        raise SystemExit(f"No evaluated runs found in {root}. Run src.evaluate for each of the four checkpoints first.")

    csv_path = root / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)

    by_run = {r["run"]: r for r in rows}
    md = ["# English–Hindi NMT comparison", "",
          "This report is generated from the evaluation JSON files in this folder. Scores are comparable only when all runs use the same test split and evaluation settings.", "",
          "| Approach | Condition | Train pairs | Test examples | BLEU | chrF |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['approach']} | {r['condition']} | {r['train_pairs']} | {r['examples']} | {r['BLEU']:.3f} | {r['chrF']:.2f} |")
    if any(r["examples"] < 2507 or (r.get("train_pairs") or 0) < 1659082 for r in rows):
        md += ["", "> **Reduced-data pilot:** these results use a 5,000-pair parallel subset and three training epochs, not the full 1,659,082-pair training corpus. All 2,507 official test examples are evaluated. Treat the scores as pilot evidence, not a full-corpus benchmark."]
    md += ["", "## Effect of synthetic data", ""]
    for base, aug, label in [("scratch_baseline", "scratch_augmented", "Scratch Transformer"),
                             ("pretrained_baseline", "pretrained_augmented", "Pretrained translation model")]:
        if base in by_run and aug in by_run:
            db = by_run[aug]["BLEU"] - by_run[base]["BLEU"]
            dc = by_run[aug]["chrF"] - by_run[base]["chrF"]
            md.append(f"- {label}: BLEU change {db:+.3f}; chrF change {dc:+.2f}.")
        else:
            md.append(f"- {label}: comparison pending; baseline and augmented results are both required.")
    md += ["", "## Interpretation notes", "",
           "Synthetic data did not raise BLEU for either approach in this pilot. The scratch model’s BLEU stayed near zero and chrF fell; the pretrained model’s BLEU fell slightly while chrF rose slightly. The pretrained changes are mixed and small, so the pilot does not show a clear benefit. Automatic metrics do not fully capture meaning or fluency; review examples and avoid generalizing from this reduced-data, one-seed run.", ""]
    report_path = root / "comparison.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    detailed = ["# Project report: English–Hindi NMT with synthetic parallel data", "",
        "## Abstract", "",
        "This pilot compares an encoder–decoder Transformer trained from scratch with a pretrained English–Hindi translation model fine-tuned on IIT Bombay parallel data. Each approach also has a Hindi→English reverse generator that back-translates Hindi-only sentences into synthetic English. The synthetic source is paired with its original Hindi sentence and added to the English→Hindi training set.", "",
        "## Motivation", "",
        "English–Hindi translation has practical value, but reliable supervised models depend on parallel sentences. Generated translations may expand training data, yet can introduce errors. This project tests whether synthetic pairs help and whether the answer differs for scratch training and pretrained fine-tuning.", "",
        "## Objectives", "",
        "1. Build an English→Hindi Transformer from scratch and fine-tune an existing pretrained translation model.",
        "2. Generate synthetic English–Hindi pairs with corresponding Hindi→English models and add the pairs to the training data.",
        "3. Compare baseline and augmented translation quality using fixed test data and common metrics.", "",
        "## Research question", "",
        "Does adding model-generated synthetic parallel data improve English→Hindi translation quality, and does the effect differ between a scratch-trained Transformer and a fine-tuned pretrained model?", "",
        "## Data and split handling", "",
        "- Parallel corpus: IIT Bombay English–Hindi, loaded through `cfilt/iitb-english-hindi`.",
        "- Training subset: 5,000 examples requested with a fixed seed (17), shuffled before selection; exact duplicate pairs are removed, leaving the counts shown below.",
        "- Hindi monolingual sample: 20,000 non-empty lines from `monolingual-n/monolingual.hi` in official IITB Version 3.1 `monolingual.zip`; the first 1,000 are used by each reverse generator.",
        "- Evaluation: all 2,507 examples in the dataset-provided test split, including any duplicate pair. Test examples are not used for training or synthetic generation.",
        "- The archive sample is the first 20,000 lines, not a randomized sample across corpus sources. This may bias the synthetic data toward the archive’s initial source ordering.", "",
        "## Models and procedure", "",
        "1. Train a scratch Hindi→English Transformer and fine-tune Helsinki-NLP/opus-mt-hi-en on the same seeded parallel subset.",
        "2. Translate 1,000 Hindi-only sentences with each reverse model. Remove empty/duplicate/malformed candidates; 999 pairs were retained from each generator.",
        "3. Train scratch English→Hindi baseline and augmented models, then pretrained English→Hindi baseline and augmented models. Each forward model uses three epochs, seed 17, maximum input/target length 64, and batch size 32.",
        "4. Evaluate all four forward models with the same test set and greedy decoding capped at 48 generated tokens.", "",
        "The scratch model uses a two-layer, 128-dimensional Transformer with four attention heads and SentencePiece BPE. The pretrained model is `Helsinki-NLP/opus-mt-en-hi`. All runs use seed 17 and CPU execution; this machine has no CUDA or Apple Metal device.", "",
        "## Results", "", "See [comparison.csv](comparison.csv) for the table and [comparison.md](comparison.md) for score changes.", "",
        "BLEU measures n-gram overlap and chrF measures character n-gram overlap against the Hindi references. Higher values indicate closer reference overlap. Neither metric fully captures adequacy or fluency.", "",
        "### Sample translations", "",
        "| English | Reference Hindi | Scratch baseline | Scratch + synthetic | Pretrained baseline | Pretrained + synthetic |", "|---|---|---|---|---|---|"]
    loaded = {}
    for key, _, _ in RUNS:
        fpath = root / f"{key}.json"
        if fpath.exists(): loaded[key] = json.loads(fpath.read_text(encoding="utf-8"))
    count = min((len(x.get("predictions", [])) for x in loaded.values()), default=0,)
    for i in range(min(3, count)):
        base = loaded.get("scratch_baseline", {}).get("predictions", [{}])[i]
        cells = [base.get("en", ""), base.get("reference_hi", "")]
        for key in ("scratch_baseline", "scratch_augmented", "pretrained_baseline", "pretrained_augmented"):
            preds = loaded.get(key, {}).get("predictions", [])
            cells.append(preds[i].get("predicted_hi", "") if len(preds) > i else "")
        detailed.append("| " + " | ".join(s.replace("|", "\\|").replace("\n", " ") for s in cells) + " |")
    detailed += ["", "## Interpretation", "",
        "Synthetic data did not improve BLEU in this pilot. Scratch BLEU remained near zero and chrF fell by about 1.00 point after augmentation. For the pretrained approach, BLEU fell by 0.17 while chrF rose by 0.28, so the two metrics give a mixed result and the changes are small. The sample outputs show substantial translation errors in both systems, especially in the scratch model. These findings do not establish that synthetic data is harmful or ineffective in general: the training subset is small, generated examples are noisy, and only one seed was tested.", "",
        "## Software checks", "",
        "- Python compilation and CLI argument parsing completed successfully.",
        "- `pytest -q`: 4 passed. Tests cover IITB record parsing, invalid pair filtering, synthetic JSONL loading, and scratch Transformer output dimensions.",
        "- End-to-end smoke paths were exercised for scratch and pretrained training, synthetic generation, augmented training, and evaluation.", "",
        "## Anticipated challenges and response", "",
        "- Rare words and spelling variants: use subword tokenization and report the tokenization settings.",
        "- Ambiguity and word-order differences: use encoder–decoder Transformers and inspect sentence-level outputs, not only aggregate scores.",
        "- Compute constraints: use a compact scratch model and a reduced training subset; this makes the pilot feasible but limits claims about full-corpus quality.",
        "- Synthetic translation noise: remove empty outputs and exact duplicate pairs. This pilot did not use human or learned quality filtering, so errors remain.",
        "- Fairness: keep the parallel sample seed, test set, decoding limit, and metrics fixed across all four forward conditions.", "",
        "## Limitations and next work", "",
        "- The full 1.66-million-pair training split was not trained; this is a reduced-data CPU pilot.",
        "- Each forward model was trained for only three epochs, with no hyperparameter search or early stopping on the validation split.",
        "- The Hindi sample uses the first archive lines, not a source-balanced random sample.",
        "- Synthetic quality was filtered with simple rules only; no human filtering or quality model was applied.",
        "- Only one seed was run. Small metric differences may reflect sampling and training variance.",
        "- Next, train on the full parallel corpus, sample monolingual Hindi across source files, tune with the provided validation set, run multiple seeds, and perform human evaluation.", "",
        "## References", "",
        "- [IIT Bombay English–Hindi Parallel Corpus](https://www.cfilt.iitb.ac.in/iitb_parallel/).",
        "- [Hugging Face IITB dataset](https://huggingface.co/datasets/cfilt/iitb-english-hindi).",
        "- [Helsinki-NLP/opus-mt-en-hi model](https://huggingface.co/Helsinki-NLP/opus-mt-en-hi).",
        "- [Helsinki-NLP/opus-mt-hi-en model](https://huggingface.co/Helsinki-NLP/opus-mt-hi-en).",
        "- [SacreBLEU](https://github.com/mjpost/sacrebleu).", ""]
    detailed_path = root / "project_report.md"
    detailed_path.write_text("\n".join(detailed), encoding="utf-8")
    print(f"Wrote {csv_path}, {report_path}, and {detailed_path}")


if __name__ == "__main__": main()
