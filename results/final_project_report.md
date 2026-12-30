# Synthetic Data Augmentation for Hindi–English and Hinglish–English Neural Machine Translation

## Final project report

### Abstract
This project investigates whether synthetic parallel data improves neural machine translation for Hindi→English and Hinglish→English. The plan is to train scratch Transformer baselines, augment training data with generated pairs, and compare systems on fixed held-out test sets using SacreBLEU and chrF. Approximately one million retained synthetic training pairs and a separate 1,000-pair test set are targets. The main English→Hindi synthetic-data experiment is complete. A corrected scratch Transformer trained on the IITB corpus was fine-tuned for one epoch on one million synthetic pairs from NNEngine, then both checkpoints were evaluated on the same 2,507-example IITB test split. Fine-tuning on this templated synthetic data reduced BLEU from 2.258 to 0.073 and chrF from 20.45 to 13.91. This indicates that this synthetic source harmed performance in this setup. A smaller Hindi→English pilot and a Hinglish→English baseline are also reported; the latter has no augmentation condition yet.

### Motivation and research question
Neural translation systems need aligned examples, but suitable parallel data can be limited, especially for code-mixed Hinglish. Synthetic examples may increase training coverage, yet translation errors, repetitive outputs, and domain mismatch can add noise. This study asks whether increasing the amount of synthetic data improves scratch-model translation quality for (1) Hindi→English and (2) Hinglish→English, and whether any improvement holds on independent reference-backed test data.

### Objectives
1. Build scratch Transformer baselines for Hindi→English and Hinglish→English using documented, permitted parallel data.
2. Create and quality-filter synthetic parallel training pairs, targeting up to one million retained pairs per defined experiment, without using held-out examples.
3. Compare baseline and augmented models at several synthetic-data sizes using validation-guided model selection, fixed test sets, automatic metrics, and reviewed examples.

### Datasets and permission
**IIT Bombay English–Hindi Parallel Corpus.** The official corpus page lists 1,659,082 training segments, 520 development examples, and 2,507 test examples, and states CC BY-NC 4.0 while noting that component corpora may have their own terms. It is an appropriate source for Hindi→English training/evaluation, subject to component-license checks and attribution. The Hindi monolingual portion may support back-translation only after its applicable terms and provenance are checked.

**PHINC.** The Hugging Face dataset card describes 13,738 Hinglish-English sentence pairs with human English translations and declares CC BY 4.0. It is the closest identified online source for Hinglish→English, but is far smaller than one million pairs. It must not be expanded to the target size by duplicating or lightly mutating examples.

**HinGE.** The dataset card lists 1,976 rows under CC BY 4.0. It contains English/Hindi source pairs and human-generated and rule-generated Hinglish variants, with ratings. It may help inspect code-mixing or design quality checks; it is not a million-pair source by itself.

The dataset cards are discovery evidence, not a substitute for auditing the actual files and source permissions. Cite the source datasets and papers and do not redistribute data unless the applicable terms allow it.

### Proposed data construction
For Hindi→English, use Hindi-only source sentences that are permitted for this purpose and translate them with a documented Hindi→English generator. Pair each original Hindi source with its generated English translation. For Hinglish→English, use PHINC as the real parallel seed/baseline. To scale synthetic training, first identify a permitted source of Hinglish sentences at scale or define and validate a reproducible code-mixing procedure over permitted aligned English/Hindi data. A Hindi→English translator alone cannot create valid Hinglish source text. Record generation model/version, prompt or decoding settings, source provenance, script conventions, filtering, and retained counts.

Reserve a separate validation set for checkpoint selection and a separate 1,000-pair test set with independent reference translations. Do not train on, generate from, deduplicate against as a tuning signal, or use test references to choose filters or checkpoints. Keep the tasks’ test sets and metrics separate. Preserve the official IITB test set as a separately reported evaluation where practical.

### Experimental design
For each direction, train a real-data baseline and augmented scratch models using the same architecture, tokenizer policy, random seed, and comparable training budgets. Evaluate synthetic-data sizes at 0, 100,000, 250,000, 500,000, and up to 1,000,000 retained pairs if data quality, permission, and compute allow. Report both equal-epoch and equal-update/compute comparisons when feasible, because augmented runs contain more examples. Monitor training loss and validation SacreBLEU/chrF; select checkpoints on validation only. Evaluate on the frozen test set after selection. Include more than one seed where feasible and report spread; otherwise label results single-seed. Manually review a representative sample of source, reference, and model output, including errors.

### New Hindi→English scratch pilot
The existing 5,000-pair scratch Hindi→English baseline checkpoint was evaluated on the first 1,000 records of the official IITB test split. A matched scratch model was also trained for three epochs on the same seeded 5,000-pair training subset plus 999 pairs generated by the scratch Hindi→English pilot generator; another matched augmented model used 999 pairs produced by the pretrained generator. All three used seed 17, batch size 32, maximum length 64, a 4,000-token SentencePiece vocabulary, two Transformer layers, hidden size 128, and four heads. Test results were:

| Hindi→English scratch condition | Training pairs | BLEU | chrF |
|---|---:|---:|---:|
| Parallel baseline | 4,968 | 0.01 | 10.03 |
| + 999 scratch-generated pairs | 5,967 | 0.00 | 3.72 |
| + 999 pretrained-generated pairs | 5,967 | 0.11 | 10.87 |

These are one-seed pilot results on a fixed 1,000-example subset, not the full 2,507-example official test set. The pretrained-generated augmentation has a small BLEU/chrF increase over a very weak baseline; the scratch-generated augmentation reduces chrF. The result is mixed and too small to establish a reliable improvement. The comparison is stored in the JSON result files in the project `results/` folder.

### Hinglish→English baseline
PHINC was downloaded from its Zenodo record under CC BY 4.0. The CSV contains 13,738 input rows. After removing 715 empty/malformed rows and one exact duplicate pair, 13,022 pairs remain. A seed-17 split reserves 1,000 examples for validation and 1,000 for test, leaving 11,022 training examples. A scratch Transformer (4,000-token SentencePiece, two layers, hidden size 128, four heads, seed 17, batch 32, maximum length 64) was trained for three epochs on the training split. On the reserved 1,000-example test split it scored BLEU 3.804 and chrF 13.352. This is a one-seed baseline; an augmentation comparison remains pending.

### NNEngine synthetic corpus and full-data fine-tuning result
The NNEngine dataset card describes an English→Hindi synthetic corpus generated with templates and declares MIT. Its training file contains eight million rows and its separate test file two million; the NNEngine test split was not used. A one-million-row sample from the training split was streamed into the project as `data/nnengine_synthetic_train_1m.jsonl` (about 516 MB). Every sampled row contains numbered placeholder tokens such as `optimized_4` and `condition_75`, and the sentences use repeated template structures.

The already-trained full-data IITB scratch checkpoint was fine-tuned for one epoch on the one million NNEngine synthetic pairs, reusing the original checkpoint and tokenizer. Training loss at the end of the fine-tuning epoch was 0.0064. Both the original IITB checkpoint and the fine-tuned checkpoint were evaluated on all 2,507 official IITB test examples using the same SacreBLEU settings.

| Model checkpoint | Training history | Test examples | BLEU | chrF |
|---|---|---:|---:|---:|
| IITB scratch baseline | 1,652,981 usable IITB pairs, one pass | 2,507 | 2.258 | 20.45 |
| Same checkpoint + NNEngine fine-tuning | One additional epoch on 1,000,000 synthetic pairs | 2,507 | 0.073 | 13.91 |
| Change |  |  | −2.185 | −6.54 |

The fine-tuned BLEU fell by about 96.8% relative to the baseline score, and chrF fell by 6.54 points (about 32.0%). The first test output after fine-tuning reproduced NNEngine-style template material (for example, role/domain phrases, numbered placeholders, and “scale” wording) instead of translating the source. The low training loss therefore reflects fitting the synthetic patterns, not better real-world translation. For this corpus and setup, the evidence shows substantial degradation after synthetic fine-tuning. Because there was no matched extra-epoch IITB-only control, this before/after result does not isolate synthetic data from the effect of additional training, but the synthetic-pattern contamination in outputs is directly visible.

### Hinglish→English baseline
PHINC was downloaded from its Zenodo record under CC BY 4.0. Its CSV contains 13,738 input rows. After removing 715 empty/malformed rows and one exact duplicate pair, 13,022 pairs remain. A seed-17 split reserves 1,000 examples for validation and 1,000 for test, leaving 11,022 training examples. A scratch Transformer (4,000-token SentencePiece, two layers, hidden size 128, four heads, seed 17, batch 32, maximum length 64) was trained for three epochs on the training split. It scored BLEU 3.804 and chrF 13.352 on the reserved 1,000-example test split. An augmentation comparison for Hinglish→English remains unrun, so this is a baseline only.

### Hindi→English scratch pilot
The existing 5,000-pair scratch Hindi→English baseline checkpoint was evaluated on the first 1,000 records of the official IITB test split. A matched scratch model was also trained for three epochs on the same seeded 5,000-pair training subset plus 999 pairs generated by the scratch Hindi→English pilot generator; another matched augmented model used 999 pairs produced by the pretrained generator. All three used seed 17, batch size 32, maximum length 64, a 4,000-token SentencePiece vocabulary, two Transformer layers, hidden size 128, and four heads.

| Hindi→English scratch condition | Training pairs | BLEU | chrF |
|---|---:|---:|---:|
| Parallel baseline | 4,968 | 0.015 | 10.03 |
| + 999 scratch-generated pairs | 5,967 | 0.003 | 3.72 |
| + 999 pretrained-generated pairs | 5,967 | 0.112 | 10.87 |

These one-seed results are mixed and very low; the pretrained-generated augmentation produced a small increase, while scratch-generated data lowered chrF. They are preliminary and do not establish a reliable benefit.
### Current evidence from the earlier project version
The existing artifacts are from English→Hindi and do not answer the revised Hindi→English or Hinglish→English question:

- A corrected scratch English→Hindi Transformer processed 1,652,981 usable training pairs in one pass (8,000-token SentencePiece vocabulary, 2 layers, hidden size 128, 4 heads, seed 17). It scored test BLEU 2.258 and chrF 20.45; the run was untuned and outputs were weak.
- Validation reached BLEU 1.450 and chrF 21.34 at the full-data checkpoint.
- A pretrained English→Hindi 5,000-pair pilot compared 4,968 parallel pairs against 4,968 plus 999 synthetic pairs. Baseline BLEU/chrF: 5.770/25.89; augmented: 5.599/26.17. This is mixed one-seed pilot evidence and does not establish a general benefit.
- Earlier scratch pilot metrics are superseded because its tokenizer was incorrectly capped at about 247 tokens.

These results are retained as project history only. They must not be described as results for Hindi→English or Hinglish→English.

### Current status and limitations
The main English→Hindi scratch fine-tuning experiment is complete: one million synthetic training pairs were used and the result was evaluated on the official IITB test split. The broader comparative study is only partly complete: the pretrained comparison remains a 5,000-pair pilot, and the Hinglish→English track has a baseline but no augmentation condition. The NNEngine data is templated and every sampled example contains numbered markers, so the measured degradation should be interpreted as evidence about this particular data source.

The one-million training pairs are synthetic examples from NNEngine, not one million independently human-translated sentences. All sampled examples contain template markers. The run therefore tests this corpus specifically and should not be generalized to clean back-translation or all synthetic data. The original Google Form proposed English→Hindi and a scratch/pretrained comparison. The main large-scale English→Hindi result addresses the synthetic-data question for the scratch model; the pretrained comparison at this scale remains future work. The Hindi→English and Hinglish→English pilots are supplemental scope beyond the original form.

### Conclusion
The principal completed experiment found that fine-tuning the corrected scratch English→Hindi model on one million NNEngine synthetic pairs substantially reduced test performance: BLEU fell from 2.258 to 0.073 and chrF from 20.45 to 13.91. The first post-fine-tuning test output echoed the synthetic corpus’s template phrases and markers. For this dataset and setup, synthetic augmentation did not improve quality; it harmed it. The result is limited to one seed, one synthetic source, and no additional-epoch IITB-only control. The pretrained English→Hindi pilot showed mixed, small changes. Hindi→English augmentation results were mixed, and Hinglish→English currently has a baseline only. The evidence supports a careful conclusion that synthetic data quality and domain match matter, and that adding a large volume of templated synthetic data can hurt translation performance.

### References
- IIT Bombay English–Hindi Parallel Corpus: https://www.cfilt.iitb.ac.in/~parallelcorp/iitb_en_hi_parallel/
- PHINC dataset card: https://huggingface.co/datasets/veezbo/phinc
- PHINC paper: https://arxiv.org/abs/2004.09447
- NNEngine English–Hindi synthetic dataset: https://huggingface.co/datasets/NNEngine/English-Hindi_Translation . The sampled training rows are templated and contain numeric placeholder tokens.
- HinGE dataset card: https://huggingface.co/datasets/LingoIITGN/HinGE
- HinGE paper: https://aclanthology.org/2021.eval4nlp-1.20/
- SacreBLEU: https://github.com/mjpost/sacrebleu
