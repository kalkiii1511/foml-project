# Datasets

## NNEngine synthetic English–Hindi pairs

`nnengine_synthetic_train_1m.jsonl.gz` contains the first 1,000,000 unique nonempty pairs retained from the NNEngine training split. The source uses repeated templates and numbered placeholders. Its dataset card declares MIT. The source test split is excluded.

Source: https://huggingface.co/datasets/NNEngine/English-Hindi_Translation

Extract for the training commands in the root README

```bash
mkdir -p data
 gzip -dc datasets/nnengine_synthetic_train_1m.jsonl.gz > data/nnengine_synthetic_train_1m.jsonl
```

SHA-256 of the uncompressed JSONL is `745e58ecd08f2a17567542a3806ccfb5f22d46e83453633e3922dd141ee8cb90`.

## PHINC Hinglish–English pairs

`phinc.csv` is the original corpus from Vivek Srivastava and Mayank Singh, released under CC BY 4.0. Please cite their PHINC paper. Source: https://zenodo.org/records/3605597 and https://arxiv.org/abs/2004.09447.

The three JSONL splits remove empty or multiline pairs and exact case-insensitive duplicate pairs, then use a seed of 17 to reserve 1,000 validation and 1,000 test examples. The remaining 11,022 pairs form the training set. The derived JSONL files use `hi` for the Hinglish source and `en` for its English translation. Counts and settings appear in `phinc_split_manifest.json`.

## IIT Bombay English–Hindi corpus

The IITB parallel corpus is loaded through `cfilt/iitb-english-hindi` by the project code. Its full source files are not bundled here. The corpus page states CC BY-NC 4.0 and notes that component sources have their own terms. Check those terms before redistribution. Cite Kunchukuttan, Mehta and Bhattacharyya, *The IIT Bombay English-Hindi Parallel Corpus*, LREC 2018.

Source: https://www.cfilt.iitb.ac.in/~parallelcorp/iitb_en_hi_parallel/ and https://huggingface.co/datasets/cfilt/iitb-english-hindi.

The pilot synthetic files derived from IITB monolingual material and the OPUS-100 archive are also excluded from this bundle. OPUS-100 is an additional parallel corpus with varying source terms and did not enter the main NNEngine experiment.
