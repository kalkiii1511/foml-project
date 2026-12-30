# Project report: English–Hindi NMT with synthetic parallel data

## Abstract

This pilot compares an encoder–decoder Transformer trained from scratch with a pretrained English–Hindi translation model fine-tuned on IIT Bombay parallel data. Each approach also has a Hindi→English reverse generator that back-translates Hindi-only sentences into synthetic English. The synthetic source is paired with its original Hindi sentence and added to the English→Hindi training set.

## Motivation

English–Hindi translation has practical value, but reliable supervised models depend on parallel sentences. Generated translations may expand training data, yet can introduce errors. This project tests whether synthetic pairs help and whether the answer differs for scratch training and pretrained fine-tuning.

## Objectives

1. Build an English→Hindi Transformer from scratch and fine-tune an existing pretrained translation model.
2. Generate synthetic English–Hindi pairs with corresponding Hindi→English models and add the pairs to the training data.
3. Compare baseline and augmented translation quality using fixed test data and common metrics.

## Research question

Does adding model-generated synthetic parallel data improve English→Hindi translation quality, and does the effect differ between a scratch-trained Transformer and a fine-tuned pretrained model?

## Data and split handling

- Parallel corpus: IIT Bombay English–Hindi, loaded through `cfilt/iitb-english-hindi`.
- Training subset: 5,000 examples requested with a fixed seed (17), shuffled before selection; exact duplicate pairs are removed, leaving the counts shown below.
- Hindi monolingual sample: 20,000 non-empty lines from `monolingual-n/monolingual.hi` in official IITB Version 3.1 `monolingual.zip`; the first 1,000 are used by each reverse generator.
- Evaluation: all 2,507 examples in the dataset-provided test split, including any duplicate pair. Test examples are not used for training or synthetic generation.
- The archive sample is the first 20,000 lines, not a randomized sample across corpus sources. This may bias the synthetic data toward the archive’s initial source ordering.

## Models and procedure

1. Train a scratch Hindi→English Transformer and fine-tune Helsinki-NLP/opus-mt-hi-en on the same seeded parallel subset.
2. Translate 1,000 Hindi-only sentences with each reverse model. Remove empty/duplicate/malformed candidates; 999 pairs were retained from each generator.
3. Train scratch English→Hindi baseline and augmented models, then pretrained English→Hindi baseline and augmented models. Each forward model uses three epochs, seed 17, maximum input/target length 64, and batch size 32.
4. Evaluate all four forward models with the same test set and greedy decoding capped at 48 generated tokens.

The scratch model uses a two-layer, 128-dimensional Transformer with four attention heads and SentencePiece BPE. The pretrained model is `Helsinki-NLP/opus-mt-en-hi`. All runs use seed 17 and CPU execution; this machine has no CUDA or Apple Metal device.

## Results

See [comparison.csv](comparison.csv) for the table and [comparison.md](comparison.md) for score changes.

BLEU measures n-gram overlap and chrF measures character n-gram overlap against the Hindi references. Higher values indicate closer reference overlap. Neither metric fully captures adequacy or fluency.

### Full-data scratch follow-up

After the four-condition pilot, the scratch model was retrained with the corrected 8,000-token tokenizer and one pass over all 1,652,981 usable training pairs. Validation BLEU/chrF increased from 0.006/2.80 at 5,000 pairs to 1.450/21.34 at the full-data checkpoint. That checkpoint scored BLEU 2.258 and chrF 20.45 on all 2,507 test examples. See [scratch_scaling.md](scratch_scaling.md) for all milestones.

The earlier scratch baseline and augmented scores in the four-condition table used a tokenizer that was capped at about 247 tokens, so those scratch scores are superseded by the corrected full-data result. The pretrained baseline-versus-augmentation comparison remains the 5,000-pair pilot shown in that table.

### Sample translations

| English | Reference Hindi | Scratch baseline | Scratch + synthetic | Pretrained baseline | Pretrained + synthetic |
|---|---|---|---|---|---|
| A black box in your car? | आपकी कार में ब्लैक बॉक्स? | इस गराला गर गर ग्राला ग्रालाक्तिएकर गाक गा गया। | यह ग्रोगा (_ (_ (_ (_ (_ (_ (_ (_ (_ (_ (_ (_ ( | आपकी कार में एक काला डिब्बे? | अपनी कार में एक काले डिब्बे? |
| As America's road planners struggle to find the cash to mend a crumbling highway system, many are beginning to see a solution in a little black box that fits neatly by the dashboard of your car. | जबकि अमेरिका के सड़क योजनाकार, ध्वस्त होते हुए हाईवे सिस्टम को सुधारने के लिए धन की कमी से जूझ रहे हैं, वहीं बहुत-से लोग इसका समाधान छोटे से ब्लैक बॉक्स में देख रहे हैं, जो आपकी कार के डैशबोर्ड पर सफ़ाई से फिट हो जाता है। | यह इस्तितियहा एक भा भा गर भा गतिएक्तितितितिएक  | यह भींतित्रालियों के लिएक्तितितितिएक भींग्राला भी भी | अमेरिका के सड़क योजनार के अनुसार, किंतुतु अनेक लोग एक छोटे से काले बॉक्स में होने वाले एक समाधान देखने के लिए लग गए हैं। | अमेरिका की सड़क योजना में एक रिक्त सड़क सिस्टम को सुधारने के लिए संघर्ष करने वाले कई लोग अपनी गाड़ी के ड्राइवर द्वारा एक ऐसे छोटे-छोटे नोट में एक हल देखने में पहल करते हैं जो अपनी कार से बहुत कम है। |
| The devices, which track every mile a motorist drives and transmit that information to bureaucrats, are at the center of a controversial attempt in Washington and state planning offices to overhaul the outdated system for funding America's major roads. | यह डिवाइस, जो मोटर-चालक द्वारा वाहन चलाए गए प्रत्येक मील को ट्रैक करती है तथा उस सूचना को अधिकारियों को संचारित करती है, आजकल अमेरिका की प्रमुख सड़कों का वित्त-पोषण करने के लिए पुराने हो चुके सिस्टम का जीर्णोद्धार करने के लिए वाशिंगटन और राज्य नियोजन कार्यालय के लिए एक विवादास्पद प्रयास का मुद्दा बन चुका है। | इसके एक्तियही एक इस्तिएक्तियों के लिएक्तिएक एक्तिए | यह भींतितितितियों के लियों को भी भी भींगया है।हीं।के है। | ऐसी उपकरण जो प्रत्येक मोटर ड्राइव को चलाती और उन दवाओं को प्राप्त करने वाला व्यक्ति को यह सूचना देकर उस जानकारी को जारी करता है, जिसका उद्घाटन करने वाले प्रयास के दौरान वॉशिंगटन एवं स्टेट योजना कार्यालयों के केंद्र में आश | जिन उपकरणों पर मोटर ड्राइव और किसी कार ड्राइव को सूचना दी जाती है, वे इंटरनेट पर एक जारी यू ट्यूब में एक जारी यू ट्यूब के लिए एक जारी अत्यंतवादी प्रयास के केंद्र पर हैं। |

## Interpretation

Synthetic data did not improve BLEU in this pilot. Scratch BLEU remained near zero and chrF fell by about 1.00 point after augmentation. For the pretrained approach, BLEU fell by 0.17 while chrF rose by 0.28, so the two metrics give a mixed result and the changes are small. The sample outputs show substantial translation errors in both systems, especially in the scratch model. These findings do not establish that synthetic data is harmful or ineffective in general: the training subset is small, generated examples are noisy, and only one seed was tested.

## Software checks

- Python compilation and CLI argument parsing completed successfully.
- `pytest -q`: 4 passed. Tests cover IITB record parsing, invalid pair filtering, synthetic JSONL loading, and scratch Transformer output dimensions.
- End-to-end smoke paths were exercised for scratch and pretrained training, synthetic generation, augmented training, and evaluation.

## Anticipated challenges and response

- Rare words and spelling variants: use subword tokenization and report the tokenization settings.
- Ambiguity and word-order differences: use encoder–decoder Transformers and inspect sentence-level outputs, not only aggregate scores.
- Compute constraints: use a compact scratch model and a reduced training subset; this makes the pilot feasible but limits claims about full-corpus quality.
- Synthetic translation noise: remove empty outputs and exact duplicate pairs. This pilot did not use human or learned quality filtering, so errors remain.
- Fairness: keep the parallel sample seed, test set, decoding limit, and metrics fixed across all four forward conditions.

## Limitations and next work

- The four-condition baseline-versus-augmentation comparison remains a reduced-data CPU pilot; the separate scratch scaling follow-up used one pass over all usable training pairs.
- Each forward model was trained for only three epochs, with no hyperparameter search or early stopping on the validation split.
- The Hindi sample uses the first archive lines, not a source-balanced random sample.
- Synthetic quality was filtered with simple rules only; no human filtering or quality model was applied.
- Only one seed was run. Small metric differences may reflect sampling and training variance.
- Next, train on the full parallel corpus, sample monolingual Hindi across source files, tune with the provided validation set, run multiple seeds, and perform human evaluation.

## References

- [IIT Bombay English–Hindi Parallel Corpus](https://www.cfilt.iitb.ac.in/iitb_parallel/).
- [Hugging Face IITB dataset](https://huggingface.co/datasets/cfilt/iitb-english-hindi).
- [Helsinki-NLP/opus-mt-en-hi model](https://huggingface.co/Helsinki-NLP/opus-mt-en-hi).
- [Helsinki-NLP/opus-mt-hi-en model](https://huggingface.co/Helsinki-NLP/opus-mt-hi-en).
- [SacreBLEU](https://github.com/mjpost/sacrebleu).
