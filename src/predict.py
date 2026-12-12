import argparse

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from model import MODEL, REVISION, load_test_rows, load_tokenizer, pick_device, predict_csv, write_submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", help="Hugging Face id or local folder")
    parser.add_argument("--data", default="data/test.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--rows", type=int, help="only the first N rows")
    args = parser.parse_args()

    rows = load_test_rows(args.data)[:args.rows]
    df = pd.DataFrame(rows)

    tokenizer = load_tokenizer()
    device, dtype = pick_device(torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(device)
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    progress = args.output.replace(".csv", "_progress.csv")
    predict_csv(model, tokenizer, df, "correction", progress)

    result = df[["id"]].merge(pd.read_csv(progress), on="id")
    write_submission(rows, list(zip(result.correction, result.outcome)), args.output)
