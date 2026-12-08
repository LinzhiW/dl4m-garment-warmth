# Can image models see how warm a garment is?

Deep Learning for Media, Final Project 2 · Group 7 · Linzhi Wang

## 1. Idea and goals

This project comes from **Fitcast**, a wardrobe screen and web app that picks today's outfit from clothes you already own. To match the weather, Fitcast needs to know how warm each garment is, and the only input it gets is a photo of the garment.

Warmth of a garment = **type × thickness**, looked up in a clo table (ASHRAE 55). Type is easy for image models; the question is thickness.

**Goal:** from one photo, predict the garment type and its thickness level (thin / regular / thick / padded), so the warmth can be looked up. We compare four frozen pretrained image models with a small trained head on top, and pick one for Fitcast.

Four questions:
1. Does a model read thickness from the photo, or only guess it from the garment type?
2. Which pretrained model works best?
3. How close is the predicted warmth (clo) to the true one?
4. Does it still work when photos look different from the training photos (shop to shop)?

Beyond the assignment: can this small local model replace the large vision model (Gemini) that Fitcast uses today?

## 2. Data

| Source | What | Used |
|---|---|---|
| **POG (Taobao / Alibaba iFashion)**, Chen et al. 2019 | Product photos with Chinese titles | 13 garment types × 3,000, 39,000 photos |
| **H&M Personalized Fashion Recommendations** (Kaggle) | Studio product photos with English descriptions | adult garments |

- Photos resized to 384 px. Train / validation / test split is fixed (test: 13,390 photos).
- **Labels come from the text, not from people.** `tools/labels_rules.py` reads each title / description for material words (per garment family: knit, sweatshirt, outerwear, bottoms, tops) and sets thickness: e.g. down filling → padded, fleece-lined → thick, chiffon → thin. Season words are not used, because a user's photo has no season.
- **300 photos labelled by hand** (`label/hand_shop_v2.csv`), before training, with the labelling tool in `label/index.html`. They were used to find and fix problems in the labelling standard (the fixed standard is `label/standard_draft.md`; version 3 changed 13.3% of labels). They are not used to score the models.
- The photos themselves are **not** in this repository (copyright of the shops, and ~20 GB). `notebooks/00_get_data.ipynb` downloads them again; it needs a Kaggle API token in Colab Secrets.

## 3. Structure of the code

All heavy work runs in **Google Colab** with Google Drive mounted at `/content/drive/MyDrive/DL4M/`. Run the notebooks in order:

| Notebook | What it does |
|---|---|
| `00_get_data` | Download H&M (Kaggle) and POG, keep adult garments, resize to 384 px, zip to Drive |
| `00b_check_pog_mismatch` | CLIP checks whether each Taobao photo matches its title (about 3% do not) |
| `00c_rebuild_zips` | Rebuild the image zips from the saved lists (same ids) after they were lost on Drive |
| `01_data_exploration` | Counts, examples, title words per type |
| `02_labels` | Text rules → type and thickness labels; fixed split |
| `02b_hand_labels` | Draw the 300 photos for hand labelling (stratified) |
| `02c_label_pack`, `02d_llm_extra_pack` | Pack photos for the labelling tool and for the large-model test |
| `03_embeddings` | Frozen ResNet-50, CLIP ViT-B/32, DINOv2 ViT-B/14, DINOv3 ViT-B/16 → one vector per photo |
| `04_train_heads` | Small head (512 → 256, two outputs: type and thickness) on each model's vectors, 3 seeds; main test, per-level results, clo error, shop-to-shop test |

The notebooks are generated from the scripts in `tools/` (`make_nb00.py` … `make_nb04.py`), so the code is reviewable as plain Python. The versions in `notebooks/` are the ones that were run, with their outputs.

Other tools:
- `tools/labels_rules.py` — the thickness word lists per garment family.
- `tools/make_label_html.py`, `tools/make_recheck_html.py` — the hand-labelling pages in `label/`.
- `tools/make_llm_test.py`, `tools/llm_test_README.md` — the photo-only test given to the large models (600 photos under neutral names; prompt in the README).
- `tools/score_llm.py` — scores the large models and our models on exactly the same photos.

`label/` holds the hand labels, the large models' answers, the answer key, and the test predictions of seed 0 (`test_predictions_seed0.csv`).

## 4. Results and key findings

Main test, 13,390 test photos, thickness macro F1 (average of 3 seeds):

| Model | Thickness F1 | Type accuracy |
|---|---|---|
| Guess from type only | 0.30 | – |
| ResNet-50 | 0.63 | 0.77 |
| CLIP ViT-B/32 | 0.65 | 0.80 |
| DINOv3 ViT-B/16 | 0.69 | 0.83 |
| **DINOv2 ViT-B/14** | **0.70** | **0.83** |

- **The models read thickness from the photo.** All four beat the guess from type. On garments whose thickness is unusual for their type (fleece-lined jeans, a chiffon shirt), where the guess scores 0, they get 0.52–0.63 right.
- **DINOv2 is the best** and is the one we pick for Fitcast.
- **Mistakes are small.** DINOv2 is exactly right or one level off 98.5% of the time. In warmth: 69% exact clo, 89% within 0.1 clo, mean error 0.03 clo (a T-shirt is about 0.08 clo).
- **New photo style costs about 0.1 F1.** Each model was also trained on one shop only and tested on the other: DINOv2 0.70 → 0.61, still far above the guess (0.30). Fitcast redraws every upload as a shop-style photo, so this shop-to-shop test stands in for a raw phone-photo test.
- **Beyond the assignment:** on 550 test photos graded by our standard, DINOv2 scores 0.75 thickness F1 against Gemini 0.67 and Codex 0.65 (paired bootstrap: +0.08 [0.03, 0.13] over Gemini). Garment type is about the same for all (0.77–0.80). So a small local model can replace Gemini for this step and follows our standard more closely. On my own hand labels (271 photos) the gap is smaller and not certain.

Limitations: the labels come from text rules, so they carry the rules' mistakes; the hand labels are one person's; the large models only read our standard in the prompt, while our model learned it from ~88,000 labelled photos.

## 5. Who did what

This is a one-person group: **Linzhi Wang** did all of the work — the research question, data choice and cleaning, the thickness standard and its corrections, the 300 hand labels, running all experiments in Colab, the analysis, and the presentation.

**AI use:** Claude Code (Anthropic) helped write the code (data download and filtering, the text-rule labels, the embedding and training notebooks, the scoring scripts) and helped draft the slides. I checked the outputs and the numbers. Codex (OpenAI) and Gemini (Google) were not used to build anything; they only took the photo test in the last comparison.

## References

- Chen, W. et al. (2019). POG: Personalized outfit generation for fashion recommendation at Alibaba iFashion. *KDD*.
- H&M Group (2022). H&M Personalized Fashion Recommendations. Kaggle.
- He, K. et al. (2016). Deep residual learning for image recognition. *CVPR*.
- Radford, A. et al. (2021). Learning transferable visual models from natural language supervision. *ICML*.
- Oquab, M. et al. (2024). DINOv2: Learning robust visual features without supervision. *TMLR*.
- Siméoni, O. et al. (2025). DINOv3. arXiv:2508.10104.
- ANSI/ASHRAE Standard 55, garment clo table.
- McCullough, E. A., Jones, B. W. & Huck, J. (1985). A comprehensive data base for estimating clothing insulation. *ASHRAE Transactions*.
- Havenith, G. et al. (2012). The UTCI-clothing model. *Int. J. Biometeorology* 56, 461–470.
- Tartarini, F. & Schiavon, S. (2020). pythermalcomfort. *SoftwareX* 12.
