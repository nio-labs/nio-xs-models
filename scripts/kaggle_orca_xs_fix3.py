#!/usr/bin/env python3
"""Retrain Orca XS (135M) sql, debugging, and coding-expertise pods on Kaggle T4
with clean bug/typo-fix + SQL/code Q&A data, merge LoRA, and export Q4_K_M GGUFs.
"""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

OUT_DIR = Path("/kaggle/working/orca_xs_fix3")
LLAMA_DIR = Path("/tmp/llama.cpp")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_LEN = 384
BATCH_SIZE = 4
GRAD_ACCUM = 4
MAX_STEPS = 500
LR = 1.5e-4


def build_typo_fix_pairs():
    """High-signal bug/typo-fix pairs so 135M nails short syntax fixes."""
    sql_fixes = [
        ("Fix this SQL typo: SELCT * FORM users;", "```sql\nSELECT * FROM users;\n```"),
        ("Fix this SQL typo: INSRET INTO orders (id, total) VALUS (1, 50);", "```sql\nINSERT INTO orders (id, total) VALUES (1, 50);\n```"),
        ("Fix this SQL typo: UPDTE users SET active = 1 WERE id = 5;", "```sql\nUPDATE users SET active = 1 WHERE id = 5;\n```"),
        ("Fix this SQL typo: DELTE FORM logs WHERE age > 30;", "```sql\nDELETE FROM logs WHERE age > 30;\n```"),
        ("Fix this SQL query: SELECT name, COUNT(*) FORM items GROP BY name;", "```sql\nSELECT name, COUNT(*) FROM items GROUP BY name;\n```"),
        ("Fix this SQL query: SELECT * FROM users ORDR BY created_at DSC;", "```sql\nSELECT * FROM users ORDER BY created_at DESC;\n```"),
        ("Fix this SQL query: SELECT u.name FROM users u INER JON orders o ON u.id = o.user_id;", "```sql\nSELECT u.name FROM users u INNER JOIN orders o ON u.id = o.user_id;\n```"),
        ("Fix this SQL query: CRETE TABLE products (id INT PRIMARY KEY, price DECIMAL);", "```sql\nCREATE TABLE products (id INT PRIMARY KEY, price DECIMAL);\n```"),
    ]
    debug_fixes = [
        ("Fix this Python typo: print('hello world'", "```python\nprint('hello world')\n```"),
        ("Fix this Python bug: def add(a, b)\n    return a + b", "```python\ndef add(a, b):\n    return a + b\n```"),
        ("Fix this Python bug: if x = 5:\n    print(x)", "```python\nif x == 5:\n    print(x)\n```"),
        ("Fix this JavaScript typo: const x = [1, 2, 3;\nconsole.log(x);", "```javascript\nconst x = [1, 2, 3];\nconsole.log(x);\n```"),
        ("In JavaScript, what does === do compared to ==?", "`===` checks strict equality (both value and type without coercion), whereas `==` performs type coercion before comparing."),
        ("In Python, what is the difference between a list and a tuple?", "A `list` is mutable (can be modified after creation) using `[]`, while a `tuple` is immutable using `()`."),
        ("Fix this Rust typo: let mut x: i32 = '5';", "```rust\nlet mut x: i32 = 5;\n```"),
        ("Fix this Bash typo: if [ $x -eq 1 ]; then echo ok; fi", "Use quotes around `$x`: `if [ \"$x\" -eq 1 ]; then echo ok; fi`."),
    ]
    return sql_fixes, debug_fixes


class SimpleDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            l = len(ids)
            input_ids[i, :l] = ids
            labels[i, :l] = lbl
            attn_mask[i, :l] = 1
        return input_ids, labels, attn_mask
    return collate


def encode_qa(tokenizer, system, user, assistant):
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(txt, truncation=True, max_length=MAX_LEN, return_tensors="pt")["input_ids"][0]
    labels = ids.clone()
    marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    id_list = ids.tolist()
    m_len = len(marker)
    for idx in range(len(id_list) - m_len + 1):
        if id_list[idx : idx + m_len] == marker:
            labels[: idx + m_len] = -100
            break
    return ids, labels


def ensure_llama_cpp():
    quant_bin = LLAMA_DIR / "build/bin/llama-quantize"
    if quant_bin.exists():
        return quant_bin
    if not LLAMA_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp", str(LLAMA_DIR)], check=True)
    subprocess.run(["cmake", "-B", str(LLAMA_DIR / "build"), str(LLAMA_DIR), "-DGGML_CUDA=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(LLAMA_DIR / "build"), "--target", "llama-quantize", "-j", "4"], check=True)
    return quant_bin


def train_and_export(pod_name, system_prompt, pairs, tokenizer, device):
    print(f"\n=== Training Orca XS pod '{pod_name}' ({len(pairs)} pairs) ===")
    t0 = time.time()
    samples = [encode_qa(tokenizer, system_prompt, u, a) for u, a in pairs]
    loader = DataLoader(SimpleDataset(samples), batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate(tokenizer.pad_token_id), drop_last=True)

    base = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(device)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["down_proj", "gate_proj", "o_proj", "q_proj", "up_proj", "k_proj", "v_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=40, num_training_steps=MAX_STEPS)

    step, accum = 0, 0
    model.train()
    opt.zero_grad()
    while step < MAX_STEPS:
        for input_ids, labels, attn_mask in loader:
            input_ids, labels, attn_mask = input_ids.to(device), labels.to(device), attn_mask.to(device)
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            shift_l = logits[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_l.view(-1, shift_l.size(-1)), shift_y.view(-1), ignore_index=-100) / GRAD_ACCUM
            loss.backward()
            accum += 1
            if accum == GRAD_ACCUM:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                accum = 0
                if step % 100 == 0 or step == MAX_STEPS:
                    print(f"[{pod_name}] step {step}/{MAX_STEPS} | loss={loss.item()*GRAD_ACCUM:.4f} | elapsed={time.time()-t0:.1f}s")
                if step >= MAX_STEPS:
                    break

    merged = model.merge_and_unload()
    hf_dir = OUT_DIR / f"hf_{pod_name}"
    merged.save_pretrained(hf_dir)
    tokenizer.save_pretrained(hf_dir)
    del model, merged, base
    torch.cuda.empty_cache()

    quant_bin = ensure_llama_cpp()
    f16_path = OUT_DIR / f"orca-xs-{pod_name}-135m-f16.gguf"
    q4_path = OUT_DIR / f"orca-xs-{pod_name}-135m-q4_k_m.gguf"
    subprocess.run([sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"], check=True)
    subprocess.run([str(quant_bin), str(f16_path), str(q4_path), "Q4_K_M"], check=True)
    f16_path.unlink(missing_ok=True)
    print(f"[{pod_name}] Exported {q4_path.name} ({q4_path.stat().st_size/1e6:.2f} MB)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    sql_fixes, debug_fixes = build_typo_fix_pairs()

    print("Loading clean SQL & Code datasets...")
    sql_ds = load_dataset("b-mc2/sql-create-context", split="train[:3000]")
    sql_pairs = [
        (f"Write SQL for: {r['question']}\nSchema: {r['context']}", f"```sql\n{r['answer']}\n```")
        for r in sql_ds
    ] + sql_fixes * 40

    code_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:3000]")
    code_pairs = [
        (f"{r['instruction']}\n{r['input']}".strip(), r["output"].strip())
        for r in code_ds
        if len(r.get("output", "")) < 900
    ] + debug_fixes * 40

    debug_pairs = debug_fixes * 80 + [
        (u, a) for u, a in code_pairs[:1200]
    ]

    random.seed(42)
    random.shuffle(sql_pairs)
    random.shuffle(debug_pairs)
    random.shuffle(code_pairs)

    ensure_llama_cpp()
    train_and_export("sql", "You are Orca XS (SQL). Fix SQL typos and write concise, valid SQL queries.", sql_pairs, tokenizer, device)
    train_and_export("debugging", "You are Orca XS (Debugging). Spot typos and bugs and show the exact fixed snippet.", debug_pairs, tokenizer, device)
    train_and_export("coding-expertise", "You are Orca XS (Coding). Answer coding questions and provide concise fixes.", code_pairs, tokenizer, device)
    print("ALL 3 ORCA XS PODS COMPLETE!")


if __name__ == "__main__":
    main()
