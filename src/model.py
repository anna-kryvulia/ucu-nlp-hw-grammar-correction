#from the qwen_lora notebook

import csv
import os
from pathlib import Path

import pandas as pd

os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments, set_seed)

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
MAX_TOKENS = 3072
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)


def encode_prompt(tokenizer, source):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False,
                                         enable_thinking=False)


def load_rows(data, test_run=False):
    with Path(data).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if test_run:
        rows = sorted(rows, key=lambda row: len(row['source']) + len(row['target']))[:2]
    return rows


def pick_device(dtype=None):

    if torch.cuda.is_available():
        return 'cuda', dtype or (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)

    if torch.backends.mps.is_available():
        return 'mps', dtype or torch.float16
        
    return 'cpu', dtype or torch.float32


def load_tokenizer(name=MODEL, revision=REVISION):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    tokenizer.padding_side = 'right'
    return tokenizer


def build_examples(tokenizer, rows, test_run=False):
    examples = []
    for row in rows:
        prompt = encode_prompt(tokenizer, row['source'])
        correction = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prompt) + len(correction) <= MAX_TOKENS:
            examples.append({'input_ids': prompt + correction, 'labels': [-100] * len(prompt) + correction})

    if len(examples) < (2 if test_run else 1):
        raise ValueError('Too few training examples fit the token limit.')
    print(f'Training examples {len(examples)} | Skipped {len(rows) - len(examples)}')
    return examples


def load_model(name=MODEL, revision=REVISION, targets=TARGETS):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA GPU to run fine-tuning.')
    set_seed(42)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map={'': 0}, attn_implementation='sdpa',
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=targets,
    ))
    return model, bf16


def train(model, tokenizer, examples, output, bf16, test_run=False, epochs=1):
    trainer = Trainer(
        model=model,
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        args=TrainingArguments(
            output_dir=str(output), num_train_epochs=epochs, max_steps=2 if test_run else -1,
            per_device_train_batch_size=1, gradient_accumulation_steps=1 if test_run else 8,
            optim='adamw_torch', learning_rate=2e-4, lr_scheduler_type='cosine', warmup_steps=0.03,
            bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            logging_steps=10, save_strategy='no', report_to='none',
        ),
    )
    trainer.train()
    return trainer


def save(trainer, tokenizer, output):
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    print(f'Saved LoRA adapter to {Path(output).resolve()}')


def predict_batch(model, tokenizer, sources, max_new_tokens=3072, context_limit=8192, batch_size=2):
    prompts = [encode_prompt(tokenizer, source) for source in sources]
    if any(len(prompt) >= context_limit for prompt in prompts):
        raise ValueError("An input exceeds the inference context budget.")
    budgets = [min(context_limit - len(prompt), max_new_tokens) for prompt in prompts]
    order = sorted(range(len(prompts)), key=lambda index: (budgets[index], len(prompts[index])))
    device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    results = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        width = max(len(prompts[index]) for index in indices)
        padding = [width - len(prompts[index]) for index in indices]
        input_ids = torch.tensor([[tokenizer.pad_token_id] * pad + prompts[index]
                                  for index, pad in zip(indices, padding)], device=device)
        attention = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=device)
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids, attention_mask=attention, do_sample=False,
                max_new_tokens=max(budgets[index] for index in indices), use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )[:, width:].tolist()
        for index, tokens in zip(indices, outputs):
            eos_index = next((i for i, token in enumerate(tokens[:budgets[index]]) if token in stop_ids), None)
            if eos_index is None:
                results[index] = (sources[index], "copy_on_generation_limit")
                continue
            text = tokenizer.decode(tokens[:eos_index], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).strip()
            results[index] = (text, "generated") if text else (sources[index], "copy_on_empty_output")
    return results


def load_test_rows(path, test_run=False):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        test_rows = list(csv.DictReader(stream))
    if not test_rows or len({row['id'] for row in test_rows}) != len(test_rows):
        raise ValueError('test.csv must contain one row per test ID.')
    if test_run:
        test_rows = [min(test_rows, key=lambda row: len(row['source']))]
    return test_rows


def write_submission(test_rows, predictions, path='submission.csv'):
    submission = Path(path)
    with submission.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id', 'correction'))
        writer.writerows((row['id'], text) for row, (text, _) in zip(test_rows, predictions, strict=True))
    fallbacks = sum(outcome != 'generated' for _, outcome in predictions)
    print(f'Saved {len(predictions)} corrections to {submission.resolve()} | Fallbacks {fallbacks}')


def pair_tokens(tokenizer, source, target):
    return len(encode_prompt(tokenizer, source)) + len(tokenizer.encode(target, add_special_tokens=False)) + 1


def split_long(tokenizer, rows):
    result = []
    for row in rows:
        sources, targets = row['source'].split('\n'), row['target'].split('\n')
        if pair_tokens(tokenizer, row['source'], row['target']) <= MAX_TOKENS or len(sources) != len(targets):
            result.append(row)
            continue
        source, target = [], []
        for s, t in zip(sources, targets):
            if source and pair_tokens(tokenizer, '\n'.join(source + [s]), '\n'.join(target + [t])) > MAX_TOKENS:
                result.append({'source': '\n'.join(source), 'target': '\n'.join(target)})
                source, target = [], []
            source.append(s)
            target.append(t)
        result.append({'source': '\n'.join(source), 'target': '\n'.join(target)})
    return result


def predict_csv(model, tokenizer, df, name, path):
    done = pd.read_csv(path) if os.path.exists(path) else None
    todo = df if done is None else df[~df.id.isin(done.id)]
    for start in range(0, len(todo), 10):
        part = todo.iloc[start:start + 10]
        predictions = predict_batch(model, tokenizer, part.source.tolist())
        new = pd.DataFrame({'id': part.id, name: [text for text, _ in predictions],
                            'outcome': [outcome for _, outcome in predictions]})
        done = pd.concat([done, new])
        done.to_csv(path, index=False)
        print(f'{len(done)} / {len(df)}')
