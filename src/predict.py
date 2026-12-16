"""Predict corrections with a LoRA adapter and write a Kaggle submission.

    python src/predict.py outputs/finetune --rows 2 --output outputs/submission_test.csv
    python src/predict.py outputs/mamay --model INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 \
        --revision d412311be458242624cf1206c0679fa2fd0defdb --output outputs/submission.csv
"""
import argparse

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from model import MODEL, REVISION, load_test_rows, load_tokenizer, pick_device, predict_csv, write_submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", help="Hugging Face id or local folder")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--data", default="data/test.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--rows", type=int, help="only the first N rows")
    args = parser.parse_args()

    rows = load_test_rows(args.data)[:args.rows]
    df = pd.DataFrame(rows)

    tokenizer = load_tokenizer(args.model, args.revision)
    device, dtype = pick_device(torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                                 attn_implementation="sdpa").to(device)
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    progress = args.output.replace(".csv", "_progress.csv")
    predict_csv(model, tokenizer, df, "correction", progress)

    result = df[["id"]].merge(pd.read_csv(progress), on="id")
    write_submission(rows, list(zip(result.correction, result.outcome)), args.output)
