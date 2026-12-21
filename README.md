# Indic Document Layout Parser (Hindi + English)

Fine-tuned **DocLayout-YOLO** to find the layout of scanned Indian-language documents (paragraphs, titles, tables, figures, captions, formulas, headers and footers) on the **IndicDLP** dataset.

On 600 held-out Hindi and English test pages, fine-tuning raised mAP from **29.3 to 43.7** (+14.4) over the English-only model it started from, trained on a single free Kaggle T4 in under 5 hours.

<!-- Add by_domain.png from notebook 2's Kaggle output, then uncomment:
![Before and after by document type](by_domain.png)
-->

## Why

Most layout models are trained on English papers and reports. Indian government notices, acts, question papers and newspapers look very different, and the English model misses much of their structure (it scored 9.5 mAP on question papers). Layout detection is the first step in turning scanned Hindi documents into clean text for search and RAG.

## What I did

1. **Baseline.** Ran the English-trained DocLayout-YOLO (DocStructBench weights) zero-shot on 300 Hindi + 300 English IndicDLP test pages.
2. **Fine-tune.** Trained the same model on all 42 IndicDLP layout classes: 2,700 training pages (Hindi + English), 300 validation pages, 30 epochs, 1024 px, batch 4, left-right flips off.
3. **Evaluate.** Scored three models on the same 600 test pages with COCO mAP@[.5:.95]: the English baseline, my fine-tuned model, and the IndicDLP authors' released model as a reference ceiling.

The baseline and IndicDLP use different label sets, so the before/after comparison maps both onto **7 shared classes**: text, title, figure, table, caption, formula, page-margin.

## Results

**Shared classes, 600 test pages** (mAP@[.5:.95] / mAP@50)

| Model | All | Hindi | English |
|---|---|---|---|
| English baseline (zero-shot) | 29.3 / 40.8 | 29.9 / 40.8 | 29.0 / 40.5 |
| **Fine-tuned (this project)** | **43.7 / 60.9** | **43.9 / 60.6** | **43.1 / 59.9** |
| IndicDLP authors' model (reference) | 58.7 / 76.8 | 59.6 / 77.1 | 58.4 / 75.8 |

**Per class** (mAP@[.5:.95])

| Class | Baseline | Fine-tuned | Authors |
|---|---|---|---|
| text | 51.4 | 67.3 | 80.3 |
| title | 29.6 | 42.7 | 56.7 |
| figure | 29.8 | 53.9 | 69.2 |
| table | 58.8 | 56.0 | 70.7 |
| caption | 12.2 | 27.7 | 47.4 |
| formula | 17.0 | 21.4 | 37.3 |
| page-margin | 6.5 | 37.0 | 49.0 |

**Biggest gains by document type:** novels 26.0 → 54.6, notices 32.9 → 54.7, acts & rules 27.3 → 47.2, question papers 9.5 → 23.8.

**All 42 IndicDLP classes** (only the two IndicDLP-trained models can be scored here): fine-tuned **29.4** mAP vs the authors' **51.4**.

## Limits

- **Still well below the authors' model:** 15 points behind on the shared classes and 22 points on all 42 classes. My model saw 2,700 pages in two languages; the full dataset has about 120k pages in 12 languages.
- **Tables got slightly worse** (58.8 → 56.0). The English model was already good at tables.
- **Weakest areas:** formulas (21.4), captions (27.7), and question papers (23.8) and syllabi (37.7) among document types.
- **Rare classes drag the 42-class score down.** On the validation pages, classes with five or fewer examples (such as answer, index and quote) scored close to zero.
- **The before/after comparison uses 7 hand-mapped shared classes.** "page-margin" merges headers, footers, page numbers and footnotes, which the English model labels differently, so its big jump partly reflects label definitions.
- **The test set is not a random sample.** It is the first 300 pages per language in the dataset's file order, and some document types (question papers, acts & rules) appear only in Hindi. Per-type scores rest on small page counts.
- **One training run, one seed**, no error bars. Validation mAP was still rising slowly at epoch 30 (28.1 at epoch 17, 31.8 at epoch 30), so longer training may help.
- **Layout only.** No OCR or reading order yet.

## Setup

| | |
|---|---|
| Base model | DocLayout-YOLO (YOLOv10m), DocStructBench weights, 19.5M parameters |
| Data | IndicDLP (ai4bharat/indicdlp, MIT), Hindi + English only |
| Hardware | 1× NVIDIA T4 (Kaggle), 30 epochs in 4.8 h |
| Inference | about 126 ms per page on a T4 at 1024 px |
| Metric | COCO mAP@[.5:.95] via pycocotools (max 300 detections) for shared classes; YOLO validator for 42 classes |

## Files

- `01_load_data_and_baseline.ipynb`: loads IndicDLP pages and scores the English baseline.
- `02_finetune.ipynb`: builds the YOLO dataset, fine-tunes, and scores all three models.
- On Kaggle, with outputs: [notebook 1, baseline](https://www.kaggle.com/code/sarthakgupta414/indic-doc-parser-01-baseline-sample) · [notebook 2, fine-tuning and trained weights (`best.pt`)](https://www.kaggle.com/code/sarthakgupta414/indic-doc-parser-02-finetune)

## Next steps

- Train on more pages and more Indian languages.
- Add OCR on the detected regions and reading order, to turn a scanned page into structured Markdown for a legal-document RAG app.

## Credits

IndicDLP dataset and reference model by the IndicDLP authors (ICDAR 2025). DocLayout-YOLO by its authors.
