# Current project results

## Full-data scratch-model scaling

The scratch Transformer was retrained with a corrected 8,000-token SentencePiece vocabulary and continued through the full IITB training split. Empty records were removed, leaving **1,652,981 usable pairs**. One pass was made over the data in a fixed-seed shuffled order. The same model, tokenizer, and optimizer were kept across checkpoints.

| Training pairs seen | Validation BLEU | Validation chrF |
|---:|---:|---:|
| 5,000 | 0.006 | 2.80 |
| 20,000 | 0.039 | 5.58 |
| 50,000 | 0.097 | 10.17 |
| 100,000 | 0.184 | 12.31 |
| 250,000 | 0.234 | 14.83 |
| 500,000 | 0.637 | 16.61 |
| 1,000,000 | 0.821 | 18.93 |
| 1,652,981 | 1.450 | 21.34 |

On the final checkpoint, full-test scores were **BLEU 2.258** and **chrF 20.45** over all 2,507 IITB test examples. Validation scores rose at every recorded milestone, so more data helped this run. Test quality is still low after one pass, so more epochs and validation-guided tuning are likely needed too.

## Earlier four-condition pilot

The earlier scratch comparison used a tokenizer bug that limited its vocabulary to about 247 tokens. Treat those scratch baseline and augmented scores as superseded. The pretrained baseline-versus-augmentation figures remain a 5,000-pair, three-epoch pilot.

| Model | Training condition | BLEU | chrF |
|---|---|---:|---:|
| Scratch Transformer, old tokenizer | Parallel baseline | 0.011 | 6.92 |
| Scratch Transformer, old tokenizer | Parallel + synthetic | 0.007 | 5.92 |
| Pretrained model | Parallel baseline | 5.770 | 25.89 |
| Pretrained model | Parallel + synthetic | 5.599 | 26.17 |

The pretrained model’s chrF increased slightly after augmentation, while its BLEU decreased slightly. That mixed result does not establish whether synthetic data helps in general. The generated examples also contain visible translation errors.

## Would more training data help?

For this scratch run, yes: validation BLEU increased from 0.006 after 5,000 examples to 1.450 after 1,652,981, and chrF increased from 2.80 to 21.34. The full-test score is still modest, so data volume is only part of the issue. The model has had one pass over the data and has not been tuned with the validation split; additional epochs, checkpoint selection, and a larger model may help.

More synthetic data is not automatically beneficial. The earlier pretrained pilot used 999 generated pairs and showed slightly lower BLEU, so generated-pair quality needs filtering and review.

## Limits and next steps

- The scratch scaling run uses the full corpus for one pass and one seed; it is not a tuned benchmark.
- The 2-layer, 128-dimensional scratch model is compact and its final test quality remains low.
- The Hindi-only synthetic sample came from the first 20,000 non-empty lines in the IITB monolingual archive, not a source-balanced sample.
- The pretrained augmentation comparison is still based on a 5,000-pair pilot.
- Next, train additional full-data epochs, use validation to select checkpoints and tune settings, review synthetic translations, and run more than one seed.

See [the scratch scaling report](scratch_scaling.md), [the full project report](project_report.md), and [the test report](test_report.md) for details.
