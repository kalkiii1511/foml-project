# Test report

**Date:** 2026-12-26  
**Environment:** project `.venv`, Python 3.12, PyTorch 2.7.1, Transformers 4.57.6, datasets 3.6.0

## Automated tests

Command: `.venv/bin/python -m pytest -q`

Result: **4 passed**.

| Test | Result | Coverage |
|---|---|---|
| IITB translation record parsing | Passed | Reads aligned `en`/`hi` fields |
| Empty and multiline pair rejection | Passed | Drops invalid records |
| Synthetic JSONL loading | Passed | Reads valid generated pair records |
| Scratch Transformer output shape | Passed | Checks batch, sequence, and vocabulary dimensions |

## Pipeline checks

| Check | Result |
|---|---|
| Python compilation | Passed |
| CLI help parsing | Passed for training, synthetic generation, and comparison commands |
| Scratch baseline training | Passed |
| Scratch augmented training | Passed |
| Pretrained baseline fine-tuning | Passed |
| Pretrained augmented fine-tuning | Passed |
| Hindi→English synthetic generation | Passed for both model approaches |
| Full held-out test evaluation | Passed for all four English→Hindi checkpoints; all 2,507 official test pairs |
| Full-corpus scratch pass | Passed; 1,652,981 non-empty pairs, with validation evaluated at 8 increasing milestones |
| Full-data scratch test evaluation | Passed; BLEU 2.258 and chrF 20.45 over 2,507 official test pairs |

These checks establish that the pipeline executes. They do not establish statistical significance or full-corpus model quality.
