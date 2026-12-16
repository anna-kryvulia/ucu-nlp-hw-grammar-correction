# Ukrainian grammatical error correction

Homework for NLP course: correct Ukrainian texts with a LoRA fine-tuned `Qwen/Qwen3-4B-Instruct-2507`. Metric is the edit-level F1.

## Structure

```
src/
  metric.py      official metric (unchanged copy of gec-edit-f1.ipynb)
  analysis.py    edit types and scores by type
  model.py       prompt, training and prediction (from the starter notebook qwen_lora.ipynb)
  predict.py     inference script for the test set
notebooks/
  01_eda.ipynb                 data analysis and validation split
  02_baseline.ipynb            pretrained model
  03_baseline_analysis.ipynb   baseline errors by type
  04_finetune.ipynb            LoRA fine-tune
  05_experiment_chunks.ipynb   experiment 1: long texts split into parts
  06_experiment_fewshot.ipynb  experiment 2: few-shot prompt
  attempts/                    runs that could not be finished (MamayLM, Qwen2.5-7B, 2 epochs)
first_exp_results/             logs and Kaggle submission of the chunks model
data/                          val_*.csv: validation predictions of every run
```

## Setup

```bash
pip install -r requirements.txt
```

Put the competition files `train.csv` and `test.csv` into `data/`. Validation split: `train_df.sample(150, random_state=42)` (see `01_eda.ipynb`).

## Inference

Needs a CUDA GPU with 16 GB (runs in fp16, a Kaggle or Colab T4 is enough). Run from the repository root:

```bash
python src/predict.py kryvulia/ucu-gec-qwen3-4b-lora --data data/test.csv --output submission.csv
```

Quick check on 2 texts:

```bash
python src/predict.py kryvulia/ucu-gec-qwen3-4b-lora --data data/test.csv --rows 2 --output submission_test.csv
```

The script downloads the base model and the LoRA adapter from Hugging Face, saves progress every 10 texts and writes `id,correction`.

Adapter: https://huggingface.co/kryvulia/ucu-gec-qwen3-4b-lora. This is the fine-tune model (validation F1 0.540). The chunks adapter (0.550, used for the Kaggle submission) was lost together with the rented machine, so it cannot be shared.

## Results

Validation, 150 texts, 1,852 reference edits:

| run | F1 | precision | recall |
|---|---|---|---|
| pretrained baseline | 0.371 | 0.342 | 0.405 |
| fine-tune | 0.540 | 0.733 | 0.428 |
| chunks (experiment 1) | **0.550** | 0.732 | 0.440 |
| few-shot prompt (experiment 2) | 0.373 | 0.356 | 0.393 |

Kaggle public leaderboard (chunks): 0.538.
