# English–Hindi NMT comparison

This report is generated from the evaluation JSON files in this folder. Scores are comparable only when all runs use the same test split and evaluation settings.

| Approach | Condition | Train pairs | Test examples | BLEU | chrF |
|---|---|---:|---:|---:|---:|
| Scratch Transformer | baseline | 4968 | 2507 | 0.011 | 6.92 |
| Scratch Transformer | synthetic augmented | 5967 | 2507 | 0.007 | 5.92 |
| Pretrained translation model | baseline | 4968 | 2507 | 5.770 | 25.89 |
| Pretrained translation model | synthetic augmented | 5967 | 2507 | 5.599 | 26.17 |

> **Reduced-data pilot:** these results use a 5,000-pair parallel subset and three training epochs, not the full 1,659,082-pair training corpus. All 2,507 official test examples are evaluated. Treat the scores as pilot evidence, not a full-corpus benchmark.

## Effect of synthetic data

- Scratch Transformer: BLEU change -0.004; chrF change -1.00.
- Pretrained translation model: BLEU change -0.171; chrF change +0.28.

## Interpretation notes

Synthetic data did not raise BLEU for either approach in this pilot. The scratch model’s BLEU stayed near zero and chrF fell; the pretrained model’s BLEU fell slightly while chrF rose slightly. The pretrained changes are mixed and small, so the pilot does not show a clear benefit. Automatic metrics do not fully capture meaning or fluency; review examples and avoid generalizing from this reduced-data, one-seed run.

**Scratch-score correction:** the scratch tokenizer in these 5,000-pair baseline/augmented runs was accidentally capped at about 247 tokens. Those scratch scores are superseded by the corrected full-data run in [scratch_scaling.md](scratch_scaling.md). The pretrained rows are unaffected by this tokenizer issue.
