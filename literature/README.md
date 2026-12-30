# Literature and source guide

This folder records the sources behind the project and gives links for reading and citation. Publicly accessible paper PDFs are in [papers/](papers/), with source and relevance notes. Datasets are documented separately in [datasets/](../datasets/).

## Data and models used

| Source | Role | Link |
|---|---|---|
| IIT Bombay English–Hindi Parallel Corpus | Human-aligned training and held-out evaluation data for the main experiment | [Corpus](https://www.cfilt.iitb.ac.in/iitb_parallel/) · [Paper](https://arxiv.org/abs/1710.02855) · [Dataset card](https://huggingface.co/datasets/cfilt/iitb-english-hindi) |
| NNEngine English-Hindi_Translation | Template-generated synthetic pairs used for the million-pair fine-tuning run | [Dataset card](https://huggingface.co/datasets/NNEngine/English-Hindi_Translation) · [Revision cited in project discussion](https://huggingface.co/datasets/NNEngine/English-Hindi_Translation/tree/52b04539a62d660445b228326828640e75f3edc5) |
| PHINC | Human-translated Hinglish–English data for the supplemental baseline | [Paper](https://arxiv.org/abs/2004.09447) · [Zenodo record](https://zenodo.org/records/3605597) |
| Helsinki-NLP OPUS-MT | Pretrained models used in smaller translation and generation pilots | [English→Hindi](https://huggingface.co/Helsinki-NLP/opus-mt-en-hi) · [Hindi→English](https://huggingface.co/Helsinki-NLP/opus-mt-hi-en) |

## Methods and evaluation reading

- [Vaswani et al. (2017), Attention Is All You Need](https://arxiv.org/abs/1706.03762) describes the Transformer architecture underlying the scratch model.
- [Kudo and Richardson (2018), SentencePiece](https://aclanthology.org/D18-2012/) describes the subword tokenizer used in the scratch pipeline.
- [Sennrich, Haddow and Birch (2016), Improving Neural Machine Translation Models with Monolingual Data](https://aclanthology.org/P16-1009/) explains back-translation and mixing synthetic and human-translated data. The NNEngine run used template-generated pairs and fine-tuned on synthetic data alone.
- [Tiedemann and Thottingal (2020), OPUS-MT](https://aclanthology.org/2020.eamt-1.61/) describes the pretrained translation project.
- [Papineni et al. (2002), BLEU](https://aclanthology.org/P02-1040/), [Popović (2015), chrF](https://aclanthology.org/W15-3049/) and [Post (2018), A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/) describe the evaluation metrics and reporting conventions.
- [SacreBLEU](https://github.com/mjpost/sacrebleu) is the evaluation implementation used in the project.

## Related reading

[Srivastava and Singh (2021), HinGE](https://aclanthology.org/2021.eval4nlp-1.20/) discusses generation and evaluation of code-mixed Hinglish. It is background reading and was not used in the main training run. [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) was considered as an additional parallel corpus and was not used in the main NNEngine comparison.

## Data permissions and limitations

The IITB corpus page states CC BY-NC 4.0 and notes component-source terms. PHINC is distributed under CC BY 4.0. NNEngine declares MIT on its dataset card. Consult the original source terms before reuse or redistribution. Dataset licensing claims do not independently establish rights to every underlying item.

The million NNEngine pairs contained repeated templates and numbered markers. The main result applies to this source and training setup. A carefully filtered mixture with human data is a proposed follow-up, and its benefit has not been established by this experiment.

See [references.bib](references.bib) for reusable citations and [the submission](../submission/) for the report and slides.
