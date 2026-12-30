# Scratch Transformer data-scaling results

A single scratch Transformer was trained progressively through a fixed-seed shuffle of the IITB training split. At each milestone, it had consumed the preceding cumulative number of unique, non-empty parallel pairs. The tokenizer (8,000-token target vocabulary), architecture (2 layers, hidden size 128, 4 heads), optimizer, and training settings were held fixed. One pass was made over each pair; 520 validation examples were scored at each checkpoint.

| Training pairs seen | Validation examples | BLEU | chrF |
|---:|---:|---:|---:|
| 5,000 | 520 | 0.006 | 2.80 |
| 20,000 | 520 | 0.039 | 5.58 |
| 50,000 | 520 | 0.097 | 10.17 |
| 100,000 | 520 | 0.184 | 12.31 |
| 250,000 | 520 | 0.234 | 14.83 |
| 500,000 | 520 | 0.637 | 16.61 |
| 1,000,000 | 520 | 0.821 | 18.93 |
| 1,652,981 | 520 | 1.450 | 21.34 |

## Reading the curve

From 5,000 to 1,652,981 training pairs, validation BLEU changed from 0.006 to 1.450, and chrF changed from 2.80 to 21.34.
The validation scores show whether more examples helped this particular training run. They are not a test-set result and should not be compared directly with the earlier 5,000-pair experiment, which used a different tokenizer and training setup.

## Full-data test result

The final checkpoint, trained on 1,652,981 usable pairs, scored BLEU 2.258 and chrF 20.45 on all 2,507 official test examples. This is the one-epoch full-data run, not a fully tuned model.

## Example outputs

| English | Reference Hindi | Model Hindi |
|---|---|---|
| A black box in your car? | आपकी कार में ब्लैक बॉक्स? | आपके पास एक घड़ी में एक घड़ी है?,,,,,,,, के रूप में एक घंटे में एक घड़ी है |
| As America's road planners struggle to find the cash to mend a crumbling highway system, many are beginning to see a solution in a little black box that fits neatly by the dashboard of your car. | जबकि अमेरिका के सड़क योजनाकार, ध्वस्त होते हुए हाईवे सिस्टम को सुधारने के लिए धन की कमी से जूझ रहे हैं, वहीं बहुत-से लोग इसका समाधान छोटे से ब्लैक बॉक्स में देख रहे हैं, जो आपकी कार के डैशबोर्ड पर सफ़ाई से फिट हो जाता है। | अमेरिका के रूप में, इस बात के रूप में, बहुत से एक छोटे-से-सामग्री के लिए एक छोटे-सागर है, जो एक छोटा साक्ष्य के साथ एक छोटा-सागर में एक छोटा सा |
| The devices, which track every mile a motorist drives and transmit that information to bureaucrats, are at the center of a controversial attempt in Washington and state planning offices to overhaul the outdated system for funding America's major roads. | यह डिवाइस, जो मोटर-चालक द्वारा वाहन चलाए गए प्रत्येक मील को ट्रैक करती है तथा उस सूचना को अधिकारियों को संचारित करती है, आजकल अमेरिका की प्रमुख सड़कों का वित्त-पोषण करने के लिए पुराने हो चुके सिस्टम का जीर्णोद्धार करने के लिए वाशिंगटन और राज्य नियोजन कार्यालय के लिए एक विवादास्पद प्रयास का मुद्दा बन चुका है। | यह नयी, जो प्रत्येक मोटेल ड्राइव, जो एक स्वर, जो कि सूचना के क्षेत्र में सूचना और संचार के क्षेत्र में सूचना के लिए उपलब्ध हैं और उन्हें एक स्टेटिंग और स्टार्ट और स्ट |

## Scope

The checkpoint progression uses one epoch-equivalent pass over the full stream in total: examples seen at each later checkpoint are new shuffled pairs, while the same model and optimizer continue from the previous checkpoint. This measures learning as additional unique data arrives, rather than retraining independent models at each size.
The 8,000-token tokenizer was trained on the full parallel training split before model training. Checkpoints are saved under `runs/scratch_full/`.
