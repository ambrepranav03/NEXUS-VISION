# Evaluation Datasets Directory

This folder is reserved for **appropriately licensed, consented evaluation datasets** kept separate from pretrained inference models and source code.

## Running Local Model Evaluation

Prepare a CSV file (for example `data/emotion_test.csv`) with two columns:

```csv
image_path,label
data/test_images/sample_01.jpg,Happy
data/test_images/sample_02.jpg,Neutral
```

Then run:

```bash
python eval/evaluate_models.py --task emotion --csv data/emotion_test.csv
```

or for age brackets (`0-2`, `3-9`, `10-19`, `20-29`, `30-39`, `40-49`, `50-59`, `60-69`, `more than 70`):

```bash
python eval/evaluate_models.py --task age --csv data/age_test.csv
```

This generates `data/eval_results.json` containing real **Accuracy, Precision, Recall, F1-score, and Confusion Matrix** metrics, which Page 6 of the NEXUS VISION AI dashboard automatically loads and visualizes.
