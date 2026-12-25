# Our CTI Pipeline, Explained Simply

**AID 413 – Data Security, E-JUST**
Notebook: `cti_kg_pipeline/notebooks/main.ipynb`  
Slides: `CTI_Project_Presentation_v2.pptx`  
Submitted to: Dr. Ahmed Hamdy Ahmed Arafa

**Team:** Mo'men Mohamed, Feras Saad, Eslam Mahmoud, Yakoub Benyamin, Mosab Ahmed, Youssef Ahmed

## 1. The idea in one minute

Security companies publish long reports about cyber attacks. Our project reads them automatically and turns them into a **map of facts**.

From this sentence:

> "BlackBerry has reported observing Jupyter also targeting crypto-wallets, such as Ethereum Wallet..."

we want these facts:

```
BlackBerry  --REPORTS-->  Jupyter
Jupyter     --TARGETS-->  Ethereum Wallet
```

Many facts together make a **knowledge graph**: dots (entities) joined by arrows (relations). Every arrow remembers its sentence, so a person can check it.

**Our main question:** does SecureBERT, which learned from cybersecurity text, extract these facts better than normal BERT-base?

## 2. The answers in short

| Question | Answer |
|---|---|
| Is SecureBERT better than BERT-base? | It was selected, but its lead on the test is tiny (triple F1 0.113 against 0.110). This is **not** strong evidence that it is better |
| Can the GCN find hidden links? | **Not shown.** It beats the simple baseline, but an untrained network does even better |
| Can a person check every fact in the graph? | **Yes.** All 1,119 edges keep their report, sentence, position and confidence |

## 3. The steps

```
DATA        Reports → Check → Find names → Freeze split → Tokenise
                                                             |
EXTRACTION  BERT-base  + 2 heads ─┐                          |
            SecureBERT + 2 heads ─┴→ Pick on validation → Test once
                                             |
GRAPH                       Merge names → Check facts → Knowledge graph → Study errors

LINKS       Annotated graph → Hide 30% of links → GCN against common neighbours
            (a separate experiment, so extraction mistakes do not affect it)
```

| Step | What happens | Why |
|---|---|---|
| 1. Pilot | Check 149 real reports (CTINexus), find each name in the text, freeze the labels | Know the data before training |
| 2. Prepare | Turn names into token labels and pairs of names into relation examples | Both models need the same exercises |
| 3. Compare | Train both models with the same rules | A fair competition |
| 4. Graph | Merge names, reject broken facts, store the evidence | A clean graph that can be checked |
| 5. Links | Hide some links and try to find them again | Tests whether the graph is useful for learning |
| 6. Evaluate | Measure quality and study mistakes | Know what we can and cannot claim |

## 4. The data

| Item | Number |
|---|---|
| Reports in the release | 149 (148 used, because one text appears twice) |
| Annotated entities | 2,014 |
| Entities found in the text | 1,872 (93%) |
| Annotated triples | 1,812 |
| Triples we can use | 1,407 (78%) |
| Entity types / relation types | 13 / 15 |

| | Training | Validation | Test |
|---|---|---|---|
| Reports | 106 | 21 | 21 |
| Usable triples | 1,014 | 193 | 200 |

**Why not all triples?** The 405 others are logged with a reason:

| Reason | Triples |
|---|---|
| A name cannot be found in the text | 205 |
| The relation is outside our 15 groups | 139 |
| The entity type is too rare or unusable | 44 |
| It repeats another triple after grouping | 11 |
| Both names are the same entity | 6 |

**A leak we found and fixed.** Two parts of the same Flax Typhoon article were in training and test. That is like seeing an exam question early. We moved three reports so that text from one source always stays in one split. The split is therefore 72/14/14, not exactly 70/15/15.

## 5. The two language models

| | BERT-base | SecureBERT |
|---|---|---|
| Learned from | General English | Cybersecurity text |
| Role | Baseline | Specialist |
| Checkpoint | `google-bert/bert-base-cased` | `ehsanaghaei/SecureBERT` |
| Built on | BERT | RoBERTa |
| Tokenizer | WordPiece, 28,996 pieces | Byte-level BPE, 50,265 pieces |
| Layers / heads / width | 12 / 12 / 768 | 12 / 12 / 768 |
| Encoder weights | 107.7 million | 124.1 million |

**Why these two?** BERT-base is the standard baseline. SecureBERT has the same depth and width, but it continued learning on cybersecurity text. The training text, the tokenizer and the number of weights all differ, so we compare two setups, not one single cause.

### Architecture of the language models

Both encoders have the same design:

```
Text → tokens → embeddings (768 numbers per token)
     → 12 × [ self-attention (12 heads) → add & norm → feed-forward 768→3,072→768 → add & norm ]
     → one vector of 768 numbers per token
```

- **Embeddings:** BERT adds token, segment and position embeddings. SecureBERT uses token and position.
- **Self-attention:** every token looks at all other tokens. `Attention(Q, K, V) = softmax(Q Kᵀ / √64) V`
- **Add & norm:** the input is added back (a residual connection), then normalised. This keeps training stable.

The tokenizers cut the same phrase differently:

| | "Jupyter targets Ethereum Wallet" |
|---|---|
| BERT-base | `Ju` `##py` `##ter` `targets` `E` `##ther` `##eum` `Wall` `##et` |
| SecureBERT | `J` `upyter` `targets` `Ethereum` `Wallet` |

### Architecture of our two heads

Each model has two output parts ("heads"):

1. **Entity head:** finds names and their types.
2. **Relation head:** decides how two names are connected, or says "no relation".

The relation head is tested on the names the model **found itself**, not on the correct answers. This is harder, but honest.

```
Entity head    768 → Linear → 27 labels (Begin / Inside for 13 types, plus Outside)

Relation head  subject (768) + object (768) + text between (768)
               + two types (2 × 32) + distance (1) + order (1)  = 2,370 numbers
               → Linear 256 → GELU → dropout 0.1 → Linear 16 → softmax
               → one of 15 relations, or "no relation", with a confidence
```

The two heads have 632,267 weights together, the same for both models. They are trained together with the language model.

### Training settings (the same for both models)

| Setting | Value |
|---|---|
| Epochs | At most 20; stop after 5 without improvement |
| Batch size | 4 reports |
| Learning rate | 0.00002 and 0.00005 tried for each model; 0.001 for the heads |
| Optimizer | AdamW, weight decay 0.01, dropout 0.1 |
| Text | The whole report; all fit within 512 tokens |
| "No relation" examples | 5 for each real relation, in training only |
| Warm-up | The first 10% of the training steps |
| Confidence threshold | 0.3 to 0.9 tried on validation for each model |
| Random seed | 42 |
| Hardware | Google Colab, Tesla T4 GPU |

### How the best model is chosen

1. Highest **validation triple F1**.
2. If tied, highest validation entity F1.

Only after this choice was the test set opened.

## 6. Results: BERT-base against SecureBERT

| | BERT-base | SecureBERT |
|---|---|---|
| Best learning rate | 0.00005 | 0.00002 |
| Confidence threshold, chosen on validation | 0.9 | 0.7 |
| Validation entity F1 | 0.384 | 0.429 |
| **Validation triple F1** (decides) | 0.137 | **0.152** |
| Test entity F1 | 0.378 | 0.396 |
| **Test triple F1** | 0.110 | 0.113 |
| Test triple precision | 0.174 | 0.131 |
| Test triple recall | 0.080 | 0.100 |
| Correct triples, out of 200 | 16 | 20 |
| Wrong triples | 76 | 133 |

**What we can say:** SecureBERT was selected by our rule. On the test it found 4 more correct triples, but made 57 more mistakes. With 21 test reports and one training seed, a gap this small could be luck.

**What we cannot say:** that cybersecurity pretraining caused the difference.

### Why are the scores low?

What happened to the 344 names in the test reports:

| | BERT-base | SecureBERT |
|---|---|---|
| Correct | 174 | 171 |
| Wrong boundary (for example, half of the name) | 105 | 109 |
| Wrong type | 9 | 16 |
| Missed | 56 | 48 |

- **Names cause most errors.** For SecureBERT, 122 of 200 annotated triples were lost because at least one name was missed or not exact.
- **Relations come next.** In 57 more triples both names were found, but no relation was predicted.
- **There is little training data:** only 106 reports.
- **Scoring is strict:** both names, both types, the relation and the direction must all be correct.

## 7. The knowledge graph

Built only from SecureBERT's triples.

| Measure | Value |
|---|---|
| Entities | 1,093 |
| Edges | 1,119 |
| Triples claimed by the model | 1,884 |
| Duplicate rate | 33.1% |
| Rejection rate | 7.5% |
| Edges with a valid source | 100% |
| Edges flagged for human review | 65.1% |

- **Merging names:** "Fargo" and "FARGO ransomware" become one dot. Names are never merged across types. General names such as "attackers" are never merged across reports.
- **Checked against CTINexus** (validation and test reports): all 5 of our merges were right, but CTINexus has 23. Simple rules cannot see that "G Suite" and "Google Workspace" are the same.
- **Rejected facts:** 135 had a broken name, such as "vanti" from "Ivanti". 7 linked an entity to itself.
- **Human review:** an edge is flagged when its confidence is below 0.9, or when its combination of types and relation never appears in the training annotations. Flagged edges stay in the graph and go to `outputs/graph/review_list.csv`.

### Is an edge a true fact?

**Not necessarily.** An edge is a claim with evidence. On the test reports, 87% of SecureBERT's triples do not match an annotation. Some of those are still supported by the text, because annotators do not mark everything. For example, "Cloaked Ursa uses phishing" is supported by its sentence but was not annotated.

Also, 865 of the 1,119 edges come only from training reports. The model had already seen those, so they look better than they should.

## 8. Predicting hidden links

- **Common neighbours:** "If two people share friends, they probably know each other." Simple counting.
- **GCN (Graph Convolutional Network):** a small two-layer network. Each dot learns from the dots around it.

### Architecture of the GCN

```
Entity: type (13) + words of the name (64) = 77 numbers
   → GCN layer 1: 77 → 64, ReLU, dropout 0.5     (learns from direct neighbours)
   → GCN layer 2: 64 → 32                        (learns from two steps away)
Two entities → dot product → sigmoid → link score from 0 to 1
```

| Setting | Value |
|---|---|
| Weights | 7,072 |
| Graph | 1,470 entities, 1,383 links |
| Links for training / validation / test | 70% / 15% / 15% |
| Training | Adam, learning rate 0.01, at most 300 epochs, stop after 50 without improvement |
| Seeds | 10, each with its own split and random pairs |

**Why a GCN?** It is a standard, compact graph network, which suits a small graph. Hidden links are removed from everything it reads, in both directions.

### Results of the link test

This test uses the **annotated** graph, so extraction mistakes do not affect it. Results over 10 seeds (mean ± standard deviation):

| | ROC-AUC | Average precision |
|---|---|---|
| GCN | 0.677 ± 0.049 | 0.701 ± 0.039 |
| Common neighbours | 0.508 ± 0.004 | 0.508 ± 0.004 |

### Why we do not celebrate this

| Check | ROC-AUC |
|---|---|
| Trained GCN | 0.677 |
| The same GCN with random weights, **never trained** | **0.734** |
| Only counting isolated dots, no neural network | 0.684 |

If an untrained network does better, training did not help.

**The likely reason:** 67% of entities have only one link. When we hide that link, the dot is left alone, and being alone hints that something was hidden. This happens to 76% of hidden links but only 39% of random pairs.

**Our conclusion:** the graph is too sparse for a meaningful test. We did not change the rules to get a nicer number.

New links suggested by the GCN are only **unverified guesses**. They are saved in a separate file, drawn in red dashes, and never added to the graph.

## 9. How we measure success

| Word | Simple meaning |
|---|---|
| Precision | Of what the model found, how much was right? |
| Recall | Of what it should have found, how much did it find? |
| F1 | One score that balances both |
| Triple | A complete fact: subject, relation, object |
| ROC-AUC | How well real links rank above fake ones (0.5 = guessing, 1.0 = perfect) |
| Average precision | How clean the top of the ranking is |

## 10. Where is the "Data Security" part?

- **Integrity:** every raw file has a SHA-256 fingerprint, so changes can be detected.
- **Provenance:** every edge links to its report, sentence and exact position.
- **Untrusted input:** report text is only read. Links and commands inside it are never opened or run.
- **No cheating (data leakage):** tests check that no report or hidden link leaks into training.
- **Human review:** uncertain facts go to a review list.

## 11. Honest limits

- The dataset is small, and we trained each setup with one seed only.
- Rare labels are unreliable. `LOCATED_IN` has only 15 usable training examples.
- CTINexus writes relations as free text in hundreds of ways. We grouped them into 15 classes with **our own** rules. These are not official labels.
- We saw the most common relation phrases of the whole dataset before the split existed. The final rules were refined on training reports only.
- CTINexus gives no text positions. We rebuilt them by matching, and marked a name everywhere it appears in its report.
- "Non-links" in the link test are assumed. Some could be real links that nobody annotated.

## 12. What we promised and what we did

We followed the milestones in our proposal. Two things are different:

| Proposal | What we did | Why |
|---|---|---|
| 150 reports in CTINexus | The version we downloaded has 149, and we used 148 | We counted the real files. One text appears twice |
| The GCN uses the selected model's graph | The GCN uses the **annotated** graph | The proposal also asks for annotation-backed test links. Most model triples do not match an annotation, so the test would mix extraction mistakes with link prediction |

| Milestone | Result |
|---|---|
| 1. Dataset pilot | Done: files checked, names located, labels and split frozen |
| 2. Preprocessing | Done: the same reports and labels for both models |
| 3. Model comparison | Done: SecureBERT selected on validation, then tested once |
| 4. Graph construction | Done: every edge has its source |
| 5. Graph learning | Done: GCN against common neighbours. No evidence that the GCN learned |
| 6. Final evaluation | Done: graph quality, error analysis, graph picture and notebook |

## 13. How to run it

**See everything on a laptop (no GPU needed)**

```
cd cti_kg_pipeline
pip install -r requirements.txt
python main.py
python -m pytest
```

This uses the finished training results. You can also open `notebooks/main.ipynb` and run all cells.

**Test the whole pipeline on a tiny sample:** `python main.py --smoke-test`. Its scores mean nothing.

**Train again:** this needs a GPU. The steps for Google Colab are in `cti_kg_pipeline/README.md`.

## 14. Where to find things

Everything is inside `cti_kg_pipeline/`.

| What | Where |
|---|---|
| Split and label rules (frozen) | `configs/frozen/` |
| Scores and predictions | `outputs/extraction/` |
| Graph (JSON, GraphML for Gephi, CSV) | `outputs/graph/` |
| Rejected facts and review list | `outputs/graph/` |
| Link prediction and GCN guesses | `outputs/links/` |
| Graph picture and sampled edges | `outputs/report/` |
| All settings | `configs/config.yaml` |

**The code, file by file** (in `src/`)

| File | What it does |
|---|---|
| `data.py`, `align.py`, `labels.py`, `pilot.py` | Load and check reports, find names, group labels, split |
| `preprocess.py` | Token labels and name pairs |
| `model.py`, `train.py`, `metrics.py` | The model with two heads, training, scoring |
| `normalise.py`, `graph.py` | Merge names and build the graph |
| `links.py` | GCN, common neighbours and the extra checks |
| `report.py` | Graph quality, error analysis and the graph picture |

**The 86 automatic tests** are in `tests/`. They check name positions, scoring, data leakage, that the test set stays locked until selection, resuming after an interruption, the graph and the link test.

The trained model weights are large, so they are not in this folder. They are in Google Drive, in `cti_kg_pipeline/finished_runs`.

## 15. Likely questions from the doctor

**Which model is best?** SecureBERT was selected on validation. On the test the two are almost equal, so we do not claim a clear winner.

**Why SecureBERT and not only BERT?** It has the same depth and width, but it learned from cybersecurity text. This makes it a natural specialist to test against the baseline.

**What did you build yourselves?** The two heads, the rules for labels and names, the evidence graph, the link test and its checks. The two language models were pretrained by others, and we fine-tuned them.

**Why are the scores so low?** We have only 106 training reports and use strict end-to-end scoring. One wrong word in a name makes the whole triple wrong.

**Why not choose using the test set?** That would be like seeing the exam before studying. The test score would no longer be honest.

**Why did you not improve the scores after the test?** Changing things after seeing the test would make it part of training.

**Your GCN beats the baseline. Why call it a failure?** An untrained GCN does even better. The score comes mostly from how the test is built, not from learning.

**Are the facts in the graph true?** Not guaranteed. They are model claims with evidence, for a person to check.

**What would you do next?** Annotate more reports, train with several seeds, and test links on a denser graph.

**Why is the GCN not trained on your own extracted graph?** Its links are model claims, and many are wrong. Testing on annotated links tells us about the GCN itself.

## 16. References

1. Y. Cheng, O. Bajaber, S. A. Tsegai, D. Song, P. Gao. *CTINexus: Automatic Cyber Threat Intelligence Knowledge Graph Construction Using Large Language Models.* IEEE European Symposium on Security and Privacy, 2025.
2. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL-HLT, 2019.
3. E. Aghaei, X. Niu, W. Shadid, E. Al-Shaer. *SecureBERT: A Domain-Specific Language Model for Cybersecurity.* SecureComm 2022 Proceedings, 2023.
4. T. N. Kipf, M. Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR, 2017.
5. T. N. Kipf, M. Welling. *Variational Graph Auto-Encoders.* Bayesian Deep Learning Workshop, NIPS, 2016.
