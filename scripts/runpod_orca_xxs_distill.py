#!/usr/bin/env python3
"""Production-grade Orca XXS (70.8M) Prune + Logit-Distillation on Colab T4.

Prunes HuggingFaceTB/SmolLM2-135M-Instruct (30 layers -> 12 layers, 70.8M params)
and distills from HuggingFaceTB/SmolLM2-360M-Instruct (same tokenizer) using
combined CE + KL-divergence loss on SmolTalk + Alpaca-Cleaned.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

SMOKE = os.environ.get("ORCA_SMOKE", "0") == "1"
OUT_ROOT = Path(os.environ.get("ORCA_OUT_ROOT", "/workspace/out"))
OUT_DIR = OUT_ROOT / ("smoke" if SMOKE else "orca_xxs_out")
HF_DIR = OUT_DIR / "hf_70m"
GGUF_DIR = OUT_DIR / "gguf"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GGUF_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
BASE_STUDENT_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
KEEP_LAYERS = [0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 29]  # 12 layers -> 70.8M params

MAX_LEN = 512
TRAIN_SMOLTALK = 600 if SMOKE else 24000
TRAIN_ALPACA = 200 if SMOKE else 8000
VAL_SIZE = 100 if SMOKE else 500
BATCH_SIZE = 8
GRAD_ACCUM = 4
MAX_STEPS = 30 if SMOKE else int(os.environ.get("ORCA_MAX_STEPS", "1500"))
LR = 1.5e-4
TEMP = 2.0
ALPHA_KL = 0.25


def build_pruned_student():
    print(f"Loading base student {BASE_STUDENT_ID} for 30->12 layer pruning...")
    base = AutoModelForCausalLM.from_pretrained(BASE_STUDENT_ID, torch_dtype=torch.float32)
    cfg = AutoConfig.from_pretrained(BASE_STUDENT_ID)
    cfg.num_hidden_layers = len(KEEP_LAYERS)

    student = AutoModelForCausalLM.from_config(cfg).to(torch.float32)
    student.model.embed_tokens.load_state_dict(base.model.embed_tokens.state_dict())
    student.model.norm.load_state_dict(base.model.norm.state_dict())
    if not cfg.tie_word_embeddings:
        student.lm_head.load_state_dict(base.lm_head.state_dict())
    else:
        student.tie_weights()

    for new_i, old_i in enumerate(KEEP_LAYERS):
        student.model.layers[new_i].load_state_dict(base.model.layers[old_i].state_dict())

    del base
    total_params = sum(p.numel() for p in student.parameters())
    print(f"Pruned student ready: {total_params:,} params ({total_params/1e6:.2f}M)")
    return student


def format_messages(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")["input_ids"][0]
    labels = ids.clone()
    # Mask everything before the last assistant turn header if possible, else train on full non-pad
    assistant_marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    id_list = ids.tolist()
    first_asst = -1
    m_len = len(assistant_marker)
    for idx in range(len(id_list) - m_len + 1):
        if id_list[idx : idx + m_len] == assistant_marker:
            first_asst = idx + m_len
            break
    if first_asst > 0:
        labels[:first_asst] = -100
    return ids, labels


class ChatDistillDataset(Dataset):
    def __init__(self, samples, pad_id):
        self.samples = samples
        self.pad_id = pad_id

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


def load_samples(tokenizer):
    print("Loading datasets (smol-smoltalk + alpaca-cleaned)...")
    smol = load_dataset("HuggingFaceTB/smol-smoltalk", split=f"train[:{TRAIN_SMOLTALK + VAL_SIZE}]")
    alpaca = load_dataset("yahma/alpaca-cleaned", split=f"train[:{TRAIN_ALPACA}]")

    train_samples, val_samples = [], []
    for i, row in enumerate(smol):
        msgs = row.get("messages", [])
        if not msgs or len(msgs) < 2:
            continue
        ids, lbl = format_messages(tokenizer, msgs)
        if (lbl != -100).sum() < 8:
            continue
        if i < VAL_SIZE:
            val_samples.append((ids, lbl))
        else:
            train_samples.append((ids, lbl))

    for row in alpaca:
        instr = row.get("instruction", "").strip()
        inp = row.get("input", "").strip()
        out = row.get("output", "").strip()
        if not instr or not out:
            continue
        user_msg = f"{instr}\n\n{inp}" if inp else instr
        msgs = [{"role": "user", "content": user_msg}, {"role": "assistant", "content": out}]
        ids, lbl = format_messages(tokenizer, msgs)
        if (lbl != -100).sum() < 8:
            continue
        train_samples.append((ids, lbl))

    print(f"Prepared {len(train_samples)} train samples, {len(val_samples)} val samples.")
    return train_samples, val_samples


@torch.no_grad()
def evaluate(student, val_loader, device):
    student.eval()
    total_loss, total_tokens = 0.0, 0
    for input_ids, labels, attn_mask in val_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attn_mask = attn_mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student(input_ids=input_ids, attention_mask=attn_mask).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n_tok = (shift_labels != -100).sum().item()
        total_loss += loss.item()
        total_tokens += n_tok
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20.0, avg_loss))
    student.train()
    return avg_loss, ppl


def export_gguf(hf_dir: Path, gguf_dir: Path):
    llama_dir = Path("/workspace/llama.cpp")
    if not llama_dir.exists():
        print("Cloning and building llama.cpp quantize tool...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp", str(llama_dir)], check=True)
        subprocess.run(["cmake", "-B", str(llama_dir / "build"), str(llama_dir), "-DGGML_CUDA=OFF"], check=True)
        subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)], check=True)

    f16_path = gguf_dir / "orca-xxs-70m-f16.gguf"
    q4_path = gguf_dir / "orca-xxs-70m-q4_k_m.gguf"
    q8_path = gguf_dir / "orca-xxs-70m-q8_0.gguf"

    subprocess.run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"], check=True)
    quant_bin = llama_dir / "build/bin/llama-quantize"
    subprocess.run([str(quant_bin), str(f16_path), str(q4_path), "Q4_K_M"], check=True)
    subprocess.run([str(quant_bin), str(f16_path), str(q8_path), "Q8_0"], check=True)
    f16_path.unlink(missing_ok=True)
    print(f"Exported GGUFs: {q4_path} ({q4_path.stat().st_size/1e6:.2f} MB), {q8_path} ({q8_path.stat().st_size/1e6:.2f} MB)")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(BASE_STUDENT_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_samples, val_samples = load_samples(tokenizer)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(ChatDistillDataset(train_samples, tokenizer.pad_token_id), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(ChatDistillDataset(val_samples, tokenizer.pad_token_id), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    student = build_pruned_student().to(device)
    print(f"Loading teacher {TEACHER_ID}...")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, torch_dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    pre_loss, pre_ppl = evaluate(student, val_loader, device)
    print(f"[Pre-Distill Val] loss={pre_loss:.4f}, ppl={pre_ppl:.3f}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=MAX_STEPS)

    step = 0
    last_log_step = 0
    accum = 0
    running_loss = 0.0
    student.train()
    optimizer.zero_grad()

    while step < MAX_STEPS:
        for input_ids, labels, attn_mask in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attn_mask = attn_mask.to(device)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher(input_ids=input_ids, attention_mask=attn_mask).logits

            # Student runs in pure float32 to eliminate fp16/GradScaler NaN on pruned layers
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_logits = student(input_ids=input_ids, attention_mask=attn_mask).logits
            shift_s = s_logits[:, :-1, :].contiguous().float()
            shift_t = t_logits[:, :-1, :].contiguous()
            shift_lbl = labels[:, 1:].contiguous()

            mask = (shift_lbl != -100)
            s_flat = shift_s[mask]
            t_flat = shift_t[mask]
            lbl_flat = shift_lbl[mask]
            del s_logits, t_logits, shift_s, shift_t, shift_lbl

            ce_loss = F.cross_entropy(s_flat, lbl_flat)
            n_tok = s_flat.size(0)
            kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            for start in range(0, n_tok, 512):
                end = min(start + 512, n_tok)
                s_lp = F.log_softmax(s_flat[start:end] / TEMP, dim=-1)
                t_lp = F.log_softmax(t_flat[start:end].float() / TEMP, dim=-1)
                kl_sum = kl_sum + F.kl_div(s_lp, t_lp, reduction="sum", log_target=True)
            kl_loss = (kl_sum / max(1, n_tok)) * (TEMP * TEMP)

            loss = ((1.0 - ALPHA_KL) * ce_loss + ALPHA_KL * kl_loss) / GRAD_ACCUM
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step={step}: ce={ce_loss.item()}, kl={kl_loss.item()}")

            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM
            accum += 1

            if accum == GRAD_ACCUM:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                accum = 0

                if step in (10, 25, 50) or step % 100 == 0 or step == MAX_STEPS:
                    elapsed = time.time() - t0
                    denom = 1  # reports the mean over steps since last log, normalised below
                    denom = max(1, step - last_log_step)
                    last_log_step = step
                    print(f"step {step}/{MAX_STEPS} | train_loss={running_loss/(denom*GRAD_ACCUM):.4f} | elapsed={elapsed:.1f}s")
                    running_loss = 0.0

                if step % 250 == 0 or step == MAX_STEPS:
                    v_loss, v_ppl = evaluate(student, val_loader, device)
                    print(f"[Val @ step {step}] loss={v_loss:.4f}, ppl={v_ppl:.3f}")

                if step >= MAX_STEPS:
                    break

    post_loss, post_ppl = evaluate(student, val_loader, device)
    student.save_pretrained(HF_DIR)
    tokenizer.save_pretrained(HF_DIR)

    report = {
        "base_student": BASE_STUDENT_ID,
        "teacher": TEACHER_ID,
        "keep_layers": KEEP_LAYERS,
        "params": sum(p.numel() for p in student.parameters()),
        "max_steps": MAX_STEPS,
        "smoke": SMOKE,
        "precision": "bf16 autocast, fp32 master weights",
        "pre_val_loss": pre_loss,
        "pre_val_ppl": pre_ppl,
        "post_val_loss": post_loss,
        "post_val_ppl": post_ppl,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2))
    print("Saved HF model & eval_report.json:", json.dumps(report))

    export_gguf(HF_DIR, GGUF_DIR)
    subprocess.run(["tar", "-czf", str(OUT_ROOT / ("smoke_orca_xxs_70m.tar.gz" if SMOKE else "orca_xxs_70m.tar.gz")), "-C", str(OUT_DIR), "gguf", "hf_70m", "eval_report.json"], check=True)
    print("ALL DONE! Archive written under", OUT_ROOT)


if __name__ == "__main__":
    main()
