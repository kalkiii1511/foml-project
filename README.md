# Synthetic Data Augmentation for English–Hindi NMT

## Completed experiment

The IITB scratch Transformer scored BLEU 2.258 and chrF 20.45 on 2,507 official test examples. After one epoch of fine-tuning on 1,000,000 NNEngine synthetic pairs, it scored BLEU 0.073 and chrF 13.91. The synthetic corpus contains repeated templates and numeric markers. The result is a before/after comparison with one seed and no additional-epoch IITB-only control.

Read the [final report](results/final_project_report.md), [metric summaries](results/metrics/summary.json), and [dataset files and sources](datasets/README.md). The pretrained comparison is a small pilot. The Hinglish baseline is also reported as a supplemental experiment.

## Reproducing the fine-tuning run

Prepare the IITB checkpoint using the scratch scaling instructions below. Extract the bundled NNEngine subset using the dataset README, or obtain it with the preparation script, then run

```bash
python -m src.prepare_nnengine --output data/nnengine_synthetic_train_1m.jsonl --count 1000000
python -m src.train --model scratch --direction en-hi \
  --train-file data/nnengine_synthetic_train_1m.jsonl \
  --init-checkpoint runs/scratch_full/checkpoint_1652981/model.pt \
  --tokenizer-from runs/scratch_full/checkpoint_1652981/tokenizer.model \
  --output runs/scratch_full_nnengine_finetuned --epochs 1 --batch-size 32 \
  --max-length 64 --vocab-size 8000 --d-model 128 --layers 2 --heads 4 --seed 17
python -m src.evaluate --model-dir runs/scratch_full_nnengine_finetuned --model scratch \
  --direction en-hi --output results/scratch_full_nnengine_finetuned_test.json
```

Datasets and model weights are stored locally under `data/` and `runs/` and are excluded from Git. Check the source licenses before downloading or redistributing data. IITB declares CC BY-NC 4.0 with component-source terms. NNEngine declares MIT. The first million NNEngine training rows were used, and its test split was excluded.

# English–Hindi NMT with Synthetic Data

An experiment scaffold for comparing (1) a small encoder–decoder Transformer trained from scratch and (2) a pretrained English–Hindi translation model fine-tuned on the IIT Bombay English–Hindi corpus. Hindi→English models generate synthetic English source sentences from Hindi text; each generated sentence is paired with its Hindi input and added to English→Hindi training.

## Repository contents

- `src/data.py`: load and normalize the Hugging Face IITB corpus.
- `src/model.py`: compact Transformer trained from scratch.
- `src/train.py`: train either `scratch` or `pretrained`.
- `src/generate_synthetic.py`: back-translate Hindi text with a Hindi→English model and filter generated pairs.
- `src/evaluate.py`: evaluate checkpoints with SacreBLEU and chrF and save machine-readable results.
- `src/compare.py`: build the baseline-versus-augmented comparison table and report.

## Setup

Python 3.10+ is recommended. Install a PyTorch build suitable for your machine, then:

```bash
pip install -r requirements.txt
```

The Hugging Face dataset is public and is loaded by `datasets`. Check the dataset card and its terms before redistribution.

## Run a small experiment

```bash
# Scratch baseline (start small to confirm the pipeline works)
python -m src.train --model scratch --output runs/scratch --max-train 20000 --epochs 1

# Pretrained English→Hindi baseline
python -m src.train --model pretrained --output runs/pretrained --max-train 20000 --epochs 1

# Train the reverse-direction generator on the parallel training split
python -m src.train --model pretrained --direction hi-en --output runs/pretrained_hi_en \
  --max-train 20000 --epochs 1

# Extract Hindi sentences from the official monolingual archive (after downloading it)
python -m src.extract_monolingual --archive data/monolingual.zip \
  --output data/iitb_hindi_monolingual.txt --max-lines 20000

# Back-translate the monolingual Hindi into synthetic English/Hindi pairs
python -m src.generate_synthetic --model-dir runs/pretrained_hi_en --model pretrained \
  --hindi-file data/iitb_hindi_monolingual.txt --output data/synthetic_pretrained.jsonl --max-examples 20000

# Train augmented run (synthetic file gets appended to original training pairs)
python -m src.train --model pretrained --output runs/pretrained_aug \
  --synthetic data/synthetic_pretrained.jsonl --max-train 20000 --epochs 1

# Evaluate against the held-out test split
python -m src.evaluate --model-dir runs/pretrained_aug --model pretrained

# Build the four-run comparison report after evaluating all checkpoints
python -m src.compare --results results
```

Run the same reverse-generator steps with `--model scratch --direction hi-en --model-dir runs/scratch_hi_en` to create `data/synthetic_scratch.jsonl`. Then train forward augmented models using each corresponding synthetic file. Remove `--max-train` for the full dataset. Full training is compute-intensive; use a GPU where possible. This computer has no CUDA or Apple Metal training device available, so full-corpus training may take a long time.

## Experimental design

Keep the official validation/test split fixed. Train each baseline on the same training examples, generate synthetic English sources from Hindi-only sentences, then compare baseline and augmented checkpoints on the unchanged test set. Save each run's arguments and report model size, seed, data counts, filtering rules, BLEU and chrF. Synthetic generation can reinforce model errors; report a human-reviewed sample and a size-matched ablation where feasible.

The Hugging Face dataset loader exposes the parallel split, not the official monolingual corpus. The official IITB download page requires a separate information form for its monolingual ZIP. Supply a Hindi text file, one sentence per line, to the generator after obtaining that corpus. The generator requires Hindi→English checkpoints, trained with `--direction hi-en`; it writes each model-generated English sentence paired with the original Hindi sentence. These pairs are appended to English→Hindi training, matching the form's augmentation design. If you use Hindi sentences extracted from the parallel training split instead, disclose that as a proxy and do not describe it as the official monolingual corpus.

## Current project report

The project report is in [`results/project_report.md`](results/project_report.md), with the four-condition pilot table in [`results/comparison.csv`](results/comparison.csv). A separate scratch-model full-data scaling run used 1,652,981 non-empty parallel pairs in one pass; its learning curve and final test score are in [`results/scratch_scaling.md`](results/scratch_scaling.md). That scratch follow-up used the corrected 8,000-token tokenizer, so it supersedes the earlier scratch pilot scores in the four-condition table. The pretrained baseline-versus-augmentation comparison remains a reduced-data pilot.

The official IITB corpus page describes the dataset license as CC BY-NC 4.0 and notes that source corpora may have their own terms. Check those terms before sharing model outputs or data.

## Scratch-model scaling run

Run the scratch model continuously through the full dataset and evaluate at milestones:

```bash
python -u -m src.train_scratch_full --output runs/scratch_full \
  --milestones 5000,20000,50000,100000,250000,500000,1000000,1659082 \
  --epochs 1 --batch-size 32 --max-length 64 --vocab-size 8000 \
  --d-model 128 --layers 2 --heads 4 --seed 17
python -m src.report_scaling
```

This keeps one tokenizer, model, optimizer, and seed across checkpoints. The full run saves validation BLEU/chrF in `runs/scratch_full/learning_curve.csv` and checkpoint folders. The tokenizer vocabulary is trained on the full parallel training split before model training begins.

Final comparison commands should evaluate all four runs with the same complete test split and write JSON files into `results/`:

```bash
python -m src.evaluate --model-dir runs/scratch --model scratch --output results/scratch_baseline.json
python -m src.evaluate --model-dir runs/scratch_aug --model scratch --output results/scratch_augmented.json
python -m src.evaluate --model-dir runs/pretrained --model pretrained --output results/pretrained_baseline.json
python -m src.evaluate --model-dir runs/pretrained_aug --model pretrained --output results/pretrained_augmented.json
python -m src.compare --results results
```

This implementation is an independent, compact pipeline based on standard NMT methods. It does not copy code from the referenced repositories. Cite the IITB corpus, the selected pretrained model, and any prior repositories used for ideas in the project report.
