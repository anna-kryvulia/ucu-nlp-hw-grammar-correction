# helpful functions from qwen_lora notebook

import csv
import os
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments, set_seed)

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
MAX_TOKENS = 3072


TOKEN = re.compile("[^\\W_]+(?:['’][^\\W_]+)*|[^\\s]")


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def replacement_edits(source, revised, start, end, revised_start, revised_end):
    """Split word and punctuation changes when the two spans have the same word count."""
    source_words = [i for i in range(start, end) if source[i][0].isalnum()]
    revised_words = [i for i in range(revised_start, revised_end) if revised[i][0].isalnum()]
    if len(source_words) != len(revised_words):
        yield start, end, tuple(revised[revised_start:revised_end])
        return
    for position, revised_position in zip([*source_words, end], [*revised_words, revised_end]):
        before = source[start:position]
        after = revised[revised_start:revised_position]
        if before != after:
            yield start, position, tuple(after)
        if position < end and source[position] != revised[revised_position]:
            yield position, position + 1, (revised[revised_position],)
        start = position + 1
        revised_start = revised_position + 1


def extract_edits(source_tokens, revised_tokens):
    """Return edits as (source start, source end, replacement tokens)."""
    if source_tokens == revised_tokens:
        return set()
    edits = set()
    alignment = SequenceMatcher(None, source_tokens, revised_tokens, autojunk=False)
    for operation, start, end, revised_start, revised_end in alignment.get_opcodes():
        if operation == "equal":
            continue
        if operation == "replace":
            edits.update(replacement_edits(source_tokens, revised_tokens, start, end, revised_start, revised_end))
        else:
            edits.add((start, end, tuple(revised_tokens[revised_start:revised_end])))
    return edits


def edit_counts(source, reference, prediction):
    """Count matching, extra, and missed edits against one referenced document."""
    original = TOKEN.findall(normalize(source))
    gold = extract_edits(original, TOKEN.findall(normalize(reference)))
    proposed = extract_edits(original, TOKEN.findall(normalize(prediction)))
    matched = len(gold & proposed)
    return matched, len(proposed) - matched, len(gold) - matched


def edit_metrics(counts):
    """Micro-average over the supplied documents."""
    matched = extra = missed = 0
    for true_positive, false_positive, false_negative in counts:
        matched += true_positive
        extra += false_positive
        missed += false_negative
    if matched == extra == missed == 0:
        precision = recall = f1 = 1.0
    else:
        precision = matched / (matched + extra) if matched + extra else 0.0
        recall = matched / (matched + missed) if matched + missed else 0.0
        f1 = 2 * matched / (2 * matched + extra + missed)
    return {"f1": f1, "precision": precision, "recall": recall,
            "tp": matched, "fp": extra, "fn": missed}


SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)


def encode_prompt(tokenizer, source):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def load_rows(data, test_run=False):
    with Path(data).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if test_run:
        rows = sorted(rows, key=lambda row: len(row['source']) + len(row['target']))[:2]
    return rows


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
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


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA GPU to run fine-tuning.')
    set_seed(42)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map={'': 0}, attn_implementation='sdpa',
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    ))
    return model, bf16


def train(model, tokenizer, examples, output, bf16, test_run=False):
    trainer = Trainer(
        model=model,
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        args=TrainingArguments(
            output_dir=str(output), num_train_epochs=1, max_steps=2 if test_run else -1,
            per_device_train_batch_size=1, gradient_accumulation_steps=1 if test_run else 8,
            optim='adamw_torch', learning_rate=2e-4, lr_scheduler_type='cosine', warmup_ratio=0.03,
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


def print_edits(source, reference, prediction):
    """Print matched, extra and missed edits of a prediction against the reference."""
    source_tokens = TOKEN.findall(normalize(source))
    reference_edits = extract_edits(source_tokens, TOKEN.findall(normalize(reference)))
    predicted_edits = extract_edits(source_tokens, TOKEN.findall(normalize(prediction)))

    print(f'Original    {source}')
    print(f'Reference   {reference}')
    print(f'Prediction  {prediction}')
    print()
    for label, edits in (
        ('Matched', reference_edits & predicted_edits),
        ('Extra', predicted_edits - reference_edits),
        ('Missed', reference_edits - predicted_edits),
    ):
        for start, end, replacement in sorted(edits):
            before = ' '.join(source_tokens[start:end]) or 'NaN'
            after = ' '.join(replacement) or 'NaN'
            print(f'{label:<7} {before} -> {after}')

    scores = edit_metrics([edit_counts(source, reference, prediction)])
    print(f"\nEdit F1 {scores['f1']:.2f} | Precision {scores['precision']:.2f} | Recall {scores['recall']:.2f}")

WORD = re.compile('[0-9a-zа-яіїєґ]', re.I)


def get_edits(source, target):
    """Edits as readable (before, after) text, restored from token positions."""
    src = TOKEN.findall(normalize(source))
    for start, end, replacement in extract_edits(src, TOKEN.findall(normalize(target))):
        yield ' '.join(src[start:end]) or 'NaN', ' '.join(replacement) or 'NaN'


def euphony(b, a):
    b, a = b.lower(), a.lower()
    return {b, a} <= {'з', 'із', 'зі'} or (b[1:] == a[1:] and {b[0], a[0]} in ({'в', 'у'}, {'і', 'й'}))


def label(before, after):
    b = [t for t in before.split() if WORD.search(t)]
    a = [t for t in after.split() if WORD.search(t)]
    if not b and not a:
        return 'punctuation'
    if before.lower() == after.lower():
        return 'case'
    if not b:
        return 'word inserted'
    if not a:
        return 'word deleted'
    if len(b) == len(a) == 1 and euphony(b[0], a[0]):
        return 'euphony (в/у, і/й, з/із)'
    if len(b) == len(a) == 1:
        similar = SequenceMatcher(None, b[0].lower(), a[0].lower()).ratio() >= 0.5
        return 'spelling / word form' if similar else 'word replaced'
    return 'multi-word'