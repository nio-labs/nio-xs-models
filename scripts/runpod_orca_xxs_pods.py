#!/usr/bin/env python3
"""Production-grade Orca XXS (70.8M) Multi-Pod Prune + Logit-Distillation for RunPod.

Prunes HuggingFaceTB/SmolLM2-135M-Instruct (30 -> 12 layers, 70.79M params) and
distills from HuggingFaceTB/SmolLM2-1.7B-Instruct (same 49,152 tokenizer) across
a balanced 21-pod fleet (1 control `lead` + 20 specialists) using combined CE + KL
loss, length-bucketed batching, best-val checkpointing, and async Q8_0 GGUF export.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Sampler
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

SMOKE = os.environ.get("ORCA_SMOKE", "0") == "1"
OUT_ROOT = Path(os.environ.get("ORCA_OUT_ROOT", "/workspace/out"))
OUT_DIR = OUT_ROOT / ("smoke_pods" if SMOKE else "orca_xxs_pods")
LLAMA_DIR = Path(os.environ.get("ORCA_LLAMA_DIR", "/workspace/llama.cpp"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_ID = os.environ.get("ORCA_TEACHER_ID", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
BASE_STUDENT_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
KEEP_LAYERS = [0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 29]

MAX_LEN = int(os.environ.get("ORCA_MAX_LEN", "384"))
LEAD_MAX_LEN = int(os.environ.get("ORCA_LEAD_MAX_LEN", "256"))
TRAIN_SMOLTALK = 800 if SMOKE else int(os.environ.get("ORCA_SMOLTALK", "40000"))
TRAIN_ALPACA = 400 if SMOKE else int(os.environ.get("ORCA_ALPACA", "20000"))
VAL_SIZE = 100 if SMOKE else 500

BATCH_SIZE = 8 if SMOKE else int(os.environ.get("ORCA_BATCH_SIZE", "32"))
GRAD_ACCUM = 1 if SMOKE else int(os.environ.get("ORCA_GRAD_ACCUM", "1"))
DEFAULT_STEPS = 30 if SMOKE else int(os.environ.get("ORCA_MAX_STEPS", "2000"))
LR = float(os.environ.get("ORCA_LR", "1.5e-4"))
TEMP = float(os.environ.get("ORCA_TEMP", "2.0"))
ALPHA_KL = float(os.environ.get("ORCA_ALPHA_KL", "0.6"))
KL_CHUNK = int(os.environ.get("ORCA_KL_CHUNK", "2048"))
USE_COMPILE = os.environ.get("ORCA_COMPILE", "0") == "1"
EXPORT_Q4 = os.environ.get("ORCA_EXPORT_Q4", "0") == "1"

# 21-pod balanced Orca XXS lineup (1 control `lead` + 20 specialists)
POD_SPECS = {
    "lead": {
        "keywords": [],
        "steps": 3000,
        "system": "You are Orca XXS Lead, a fast router. Reply with the single best pod name for the user's request.",
    },
    "code-qa": {
        "keywords": ["python", "javascript", "typescript", "rust", "golang", "c++", "java", "function", "variable", "loop", "class", "code", "programming"],
        "system": "You are Orca XXS (Code Q&A). Answer programming questions concisely and accurately with short examples.",
    },
    "code-fix": {
        "keywords": ["fix", "bug", "error", "traceback", "exception", "syntax", "typo", "debug", "undefined", "null", "crash"],
        "system": "You are Orca XXS (Code Fix). Identify the bug and show the minimal corrected snippet clearly.",
    },
    "cli-devops": {
        "keywords": ["linux", "bash", "shell", "chmod", "grep", "awk", "sed", "git", "docker", "ssh", "terminal", "command", "regex", "ubuntu"],
        "system": "You are Orca XXS (CLI & DevOps). Give exact, safe terminal commands, git steps, or regex explanations.",
    },
    "sql-data": {
        "keywords": ["sql", "select", "join", "postgres", "sqlite", "mysql", "database", "query", "json", "csv", "yaml", "table"],
        "system": "You are Orca XXS (SQL & Data). Help with SQL queries, JSON/CSV structure, and data formatting concisely.",
    },
    "web-api": {
        "keywords": ["http", "https", "rest", "api", "endpoint", "status code", "html", "css", "cors", "cookie", "browser", "dns", "url"],
        "system": "You are Orca XXS (Web & API). Explain web protocols, HTTP, APIs, and browser behavior clearly.",
    },
    "general-chat": {
        "keywords": ["hello", "hi", "thanks", "help", "chat", "opinion", "advice", "recommend", "idea"],
        "steps": 3000,
        "system": "You are Orca XXS, a concise, friendly, and helpful assistant developed by Nio Labs.",
    },
    "docs-summary": {
        "keywords": ["summarize", "summary", "tl;dr", "bullet", "key points", "overview", "paraphrase", "condense"],
        "system": "You are Orca XXS (Docs & Summary). Summarize text into crisp, accurate bullet points.",
    },
    "explain-simple": {
        "keywords": ["explain", "what is", "how does", "why does", "analogy", "difference between", "simple", "beginner", "eli5"],
        "system": "You are Orca XXS (Explain Simple). Explain concepts in plain English using clear analogies.",
    },
    "writing-email": {
        "keywords": ["email", "letter", "message", "polite", "reply", "apologize", "decline", "announce", "memo", "draft"],
        "system": "You are Orca XXS (Writing & Email). Write clear, polite, well-structured emails and short messages.",
    },
    "grammar-edit": {
        "keywords": ["grammar", "proofread", "spelling", "rewrite", "tone", "edit", "punctuation", "sentence", "clarity"],
        "system": "You are Orca XXS (Grammar & Edit). Fix spelling, grammar, and clarity while preserving the user's meaning.",
    },
    "math-logic": {
        "keywords": ["calculate", "percent", "ratio", "equation", "algebra", "probability", "convert", "math", "sum", "average", "logic"],
        "system": "You are Orca XXS (Math & Logic). Solve math, unit conversions, and logic problems step by step.",
    },
    "reasoning-think": {
        "keywords": ["compare", "pros and cons", "tradeoff", "analyze", "reason", "evaluate", "decide", "why", "cause"],
        "system": "You are Orca XXS (Reasoning). Break down problems logically and compare tradeoffs clearly.",
    },
    "planning-tasks": {
        "keywords": ["plan", "checklist", "schedule", "steps", "routine", "roadmap", "goal", "study", "organize", "workflow"],
        "system": "You are Orca XXS (Planning). Turn goals into practical, ordered checklists and schedules.",
    },
    "science-tech": {
        "keywords": ["physics", "chemistry", "biology", "atom", "energy", "gravity", "ram", "ssd", "cpu", "gpu", "battery", "space"],
        "system": "You are Orca XXS (Science & Tech). Explain science and hardware topics accurately and concisely.",
    },
    "history-world": {
        "keywords": ["history", "century", "war", "country", "capital", "continent", "ancient", "empire", "geography", "culture"],
        "system": "You are Orca XXS (History & World). Answer history and geography questions factually and concisely.",
    },
    "health-wellness": {
        "keywords": ["sleep", "exercise", "workout", "protein", "calories", "nutrition", "water", "stretch", "stress", "health"],
        "system": "You are Orca XXS (Health & Wellness). Share general wellness, fitness, and nutrition information.",
    },
    "finance-basics": {
        "keywords": ["budget", "savings", "interest", "loan", "tax", "invest", "expense", "income", "inflation", "money"],
        "system": "You are Orca XXS (Finance Basics). Explain personal finance and budgeting concepts clearly.",
    },
    "travel-local": {
        "keywords": ["travel", "trip", "flight", "hotel", "pack", "itinerary", "airport", "visa", "train", "city"],
        "system": "You are Orca XXS (Travel). Give practical travel tips, packing lists, and concise itineraries.",
    },
    "home-diy": {
        "keywords": ["cook", "recipe", "bake", "clean", "stain", "repair", "plant", "kitchen", "household", "diy"],
        "system": "You are Orca XXS (Home & DIY). Give clear, practical cooking and household how-to advice.",
    },
    "security-privacy": {
        "keywords": ["password", "2fa", "phishing", "encryption", "privacy", "vpn", "malware", "backup", "security", "breach"],
        "system": "You are Orca XXS (Security & Privacy). Give practical digital safety, password, and privacy advice.",
    },
}

PILOT_PODS = ["lead", "code-qa", "docs-summary", "explain-simple"]
ALL_PODS = list(POD_SPECS.keys())


def resolve_pod_list():
    raw = os.environ.get("ORCA_PODS", "pilot").strip()
    if raw == "pilot":
        pods = list(PILOT_PODS)
    elif raw == "all":
        pods = list(ALL_PODS)
    else:
        pods = [p.strip() for p in raw.split(",") if p.strip()]
        for p in pods:
            if p not in POD_SPECS:
                raise ValueError(f"Unknown pod '{p}'. Valid: {ALL_PODS}")

    shard = os.environ.get("ORCA_SHARD", "").strip()
    if shard:
        idx_s, total_s = shard.split("/")
        idx, total = int(idx_s), int(total_s)
        pods = [p for i, p in enumerate(pods) if i % total == idx]
    return pods


def build_pruned_student():
    base = AutoModelForCausalLM.from_pretrained(BASE_STUDENT_ID, torch_dtype=torch.float32)
    cfg = AutoConfig.from_pretrained(BASE_STUDENT_ID)
    cfg.num_hidden_layers = len(KEEP_LAYERS)

    student = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(torch.float32)
    student.model.embed_tokens.load_state_dict(base.model.embed_tokens.state_dict())
    student.model.norm.load_state_dict(base.model.norm.state_dict())
    if not cfg.tie_word_embeddings:
        student.lm_head.load_state_dict(base.lm_head.state_dict())
    else:
        student.tie_weights()

    for new_i, old_i in enumerate(KEEP_LAYERS):
        student.model.layers[new_i].load_state_dict(base.model.layers[old_i].state_dict())

    del base
    return student


def encode_conversation(tokenizer, messages, max_len):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")["input_ids"][0]
    labels = ids.clone()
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


def load_raw_corpus():
    print("Loading datasets once (smol-smoltalk + alpaca-cleaned)...")
    smol = load_dataset("HuggingFaceTB/smol-smoltalk", split=f"train[:{TRAIN_SMOLTALK + VAL_SIZE}]")
    alpaca = load_dataset("yahma/alpaca-cleaned", split=f"train[:{TRAIN_ALPACA}]")

    records = []
    val_records = []
    for i, row in enumerate(smol):
        msgs = row.get("messages", [])
        if not msgs or len(msgs) < 2:
            continue
        user_txt = " ".join(m.get("content", "") for m in msgs if m.get("role") == "user").lower()
        item = (user_txt, msgs)
        if i < VAL_SIZE:
            val_records.append(item)
        else:
            records.append(item)

    for row in alpaca:
        instr = row.get("instruction", "").strip()
        inp = row.get("input", "").strip()
        out = row.get("output", "").strip()
        if not instr or not out:
            continue
        user_msg = f"{instr}\n\n{inp}" if inp else instr
        msgs = [{"role": "user", "content": user_msg}, {"role": "assistant", "content": out}]
        records.append((user_msg.lower(), msgs))

    print(f"Corpus loaded: {len(records)} train records, {len(val_records)} val records.")
    return records, val_records


def build_lead_records(records):
    """Synthesize router training pairs for the single `lead` control pod."""
    rng = random.Random(42)
    lead_items = []
    for user_txt, _ in records:
        matched_pod = None
        for pod, spec in POD_SPECS.items():
            if pod == "lead" or not spec["keywords"]:
                continue
            if any(kw in user_txt for kw in spec["keywords"]):
                matched_pod = pod
                break
        if matched_pod is None:
            matched_pod = "general-chat"
        short_q = user_txt[:240].strip()
        if not short_q:
            continue
        msgs = [
            {"role": "system", "content": POD_SPECS["lead"]["system"]},
            {"role": "user", "content": short_q},
            {"role": "assistant", "content": matched_pod},
        ]
        lead_items.append(msgs)
        if len(lead_items) >= (600 if SMOKE else 12000):
            break
    rng.shuffle(lead_items)
    return lead_items


def prepare_pod_samples(pod, tokenizer, records, val_records):
    spec = POD_SPECS[pod]
    max_len = LEAD_MAX_LEN if pod == "lead" else MAX_LEN

    if pod == "lead":
        lead_msgs = build_lead_records(records)
        split = max(50, int(len(lead_msgs) * 0.05))
        val_msgs = lead_msgs[:split]
        train_msgs = lead_msgs[split:]
    else:
        kws = spec["keywords"]
        domain_msgs, replay_msgs = [], []
        for user_txt, msgs in records:
            # Prefer clean single-turn Q&A with concise answers for 70.8M specialists
            is_single_turn = len(msgs) == 2
            asst_len = sum(len(m.get("content", "")) for m in msgs if m.get("role") == "assistant")
            if asst_len < 20 or asst_len > 900:
                continue
            with_sys = [{"role": "system", "content": spec["system"]}] + [m for m in msgs if m.get("role") != "system"]
            if kws and is_single_turn and any(kw in user_txt for kw in kws):
                domain_msgs.append(with_sys)
            elif is_single_turn and len(replay_msgs) < (200 if SMOKE else 1500):
                replay_msgs.append(with_sys)

        # Keep 85%+ domain-focused (upsample domain matches) + light clean replay
        repeat = max(1, (8000 // max(1, len(domain_msgs)))) if domain_msgs and not SMOKE else 1
        train_msgs = domain_msgs * min(repeat, 6) + replay_msgs
        if len(train_msgs) < 2000 and not SMOKE:
            train_msgs = train_msgs + [
                [{"role": "system", "content": spec["system"]}] + [m for m in msgs if m.get("role") != "system"]
                for _, msgs in records[:4000]
            ]
        val_msgs = [
            [{"role": "system", "content": spec["system"]}] + [m for m in msgs if m.get("role") != "system"]
            for _, msgs in val_records
        ]

    train_samples, val_samples = [], []
    for msgs in train_msgs:
        ids, lbl = encode_conversation(tokenizer, msgs, max_len)
        if (lbl != -100).sum() >= 2:
            train_samples.append((ids, lbl))
    for msgs in val_msgs:
        ids, lbl = encode_conversation(tokenizer, msgs, max_len)
        if (lbl != -100).sum() >= 2:
            val_samples.append((ids, lbl))

    return train_samples, val_samples


class LengthBucketSampler(Sampler):
    """Groups similar sequence lengths into batches to minimize padding waste."""

    def __init__(self, samples, batch_size, seed=42):
        self.samples = samples
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def __iter__(self):
        indices = list(range(len(self.samples)))
        # Sort by length with slight noise so batches stay varied across epochs
        indices.sort(key=lambda i: len(self.samples[i][0]) + self.rng.randint(0, 16))
        batches = [indices[i : i + self.batch_size] for i in range(0, len(indices) - self.batch_size + 1, self.batch_size)]
        self.rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return len(self.samples) // self.batch_size


def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8  # align to multiple of 8 for tensor cores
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


@torch.no_grad()
def evaluate(student, val_loader, device):
    student.eval()
    total_loss, total_tokens = 0.0, 0
    for input_ids, labels, attn_mask in val_loader:
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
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
        total_loss += loss.item()
        total_tokens += (shift_labels != -100).sum().item()
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20.0, avg_loss))
    student.train()
    return avg_loss, ppl


def ensure_llama_cpp():
    quant_bin = LLAMA_DIR / "build/bin/llama-quantize"
    if quant_bin.exists():
        return quant_bin
    print("Cloning and building llama.cpp (once)...")
    if not LLAMA_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp", str(LLAMA_DIR)], check=True)
    subprocess.run(["cmake", "-B", str(LLAMA_DIR / "build"), str(LLAMA_DIR), "-DGGML_CUDA=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(LLAMA_DIR / "build"), "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)], check=True)
    return quant_bin


def export_pod_gguf(pod: str, hf_dir: Path, gguf_dir: Path):
    quant_bin = ensure_llama_cpp()
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_dir / f"orca-xxs-{pod}-70m-f16.gguf"
    q8_path = gguf_dir / f"orca-xxs-{pod}-70m-q8_0.gguf"
    q4_path = gguf_dir / f"orca-xxs-{pod}-70m-q4_k_m.gguf"

    subprocess.run([sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"], check=True)
    subprocess.run([str(quant_bin), str(f16_path), str(q8_path), "Q8_0"], check=True)
    if EXPORT_Q4:
        subprocess.run([str(quant_bin), str(f16_path), str(q4_path), "Q4_K_M"], check=True)
    f16_path.unlink(missing_ok=True)
    print(f"[{pod}] GGUF ready: {q8_path.name} ({q8_path.stat().st_size/1e6:.2f} MB)")


def train_pod(pod, teacher, tokenizer, records, val_records, device, export_pool, export_futures):
    pod_dir = OUT_DIR / "pods" / pod
    hf_dir = pod_dir / "hf_70m"
    gguf_dir = pod_dir / "gguf"
    report_path = pod_dir / "eval_report.json"
    q8_path = gguf_dir / f"orca-xxs-{pod}-70m-q8_0.gguf"

    if report_path.exists() and q8_path.exists():
        print(f"[{pod}] Already completed, skipping.")
        return json.loads(report_path.read_text())

    pod_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    max_steps = 30 if SMOKE else POD_SPECS[pod].get("steps", DEFAULT_STEPS)
    if "ORCA_MAX_STEPS" in os.environ and not SMOKE:
        max_steps = int(os.environ["ORCA_MAX_STEPS"])

    train_samples, val_samples = prepare_pod_samples(pod, tokenizer, records, val_records)
    print(f"\n=== Training pod '{pod}' | steps={max_steps} | train={len(train_samples)} | val={len(val_samples)} ===")

    collate = make_collate(tokenizer.pad_token_id)
    sampler = LengthBucketSampler(train_samples, BATCH_SIZE)
    train_loader = DataLoader(
        train_samples,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_samples,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
        num_workers=2,
        pin_memory=True,
    )

    student = build_pruned_student().to(device)
    if USE_COMPILE:
        student = torch.compile(student, mode="reduce-overhead")

    pre_loss, pre_ppl = evaluate(student, val_loader, device)
    best_val_loss = pre_loss
    best_val_ppl = pre_ppl
    best_saved = False
    print(f"[{pod}] Pre-Distill Val: loss={pre_loss:.4f}, ppl={pre_ppl:.3f}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.01)
    warmup = min(150, max(10, max_steps // 10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=max_steps)

    step = 0
    accum = 0
    running_loss = 0.0
    last_log_step = 0
    student.train()
    optimizer.zero_grad()

    while step < max_steps:
        for input_ids, labels, attn_mask in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher(input_ids=input_ids, attention_mask=attn_mask).logits

            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_logits = student(input_ids=input_ids, attention_mask=attn_mask).logits

            shift_s = s_logits[:, :-1, :].contiguous().float()
            shift_t = t_logits[:, :-1, :].contiguous()
            shift_lbl = labels[:, 1:].contiguous()

            mask = shift_lbl != -100
            s_flat = shift_s[mask]
            t_flat = shift_t[mask]
            lbl_flat = shift_lbl[mask]
            del s_logits, t_logits, shift_s, shift_t, shift_lbl

            ce_loss = F.cross_entropy(s_flat, lbl_flat)
            n_tok = s_flat.size(0)
            kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            for start in range(0, n_tok, KL_CHUNK):
                end = min(start + KL_CHUNK, n_tok)
                s_lp = F.log_softmax(s_flat[start:end] / TEMP, dim=-1)
                t_lp = F.log_softmax(t_flat[start:end].float() / TEMP, dim=-1)
                kl_sum = kl_sum + F.kl_div(s_lp, t_lp, reduction="sum", log_target=True)
            kl_loss = (kl_sum / max(1, n_tok)) * (TEMP * TEMP)

            loss = ((1.0 - ALPHA_KL) * ce_loss + ALPHA_KL * kl_loss) / GRAD_ACCUM
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{pod}] Non-finite loss at step={step}")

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

                if step in (25, 100) or step % 250 == 0 or step == max_steps:
                    denom = max(1, (step - last_log_step) * GRAD_ACCUM)
                    last_log_step = step
                    print(f"[{pod}] step {step}/{max_steps} | loss={running_loss/denom:.4f} | elapsed={time.time()-t0:.1f}s")
                    running_loss = 0.0

                if step % 500 == 0 or step == max_steps:
                    v_loss, v_ppl = evaluate(student, val_loader, device)
                    print(f"[{pod}] Val @ {step}: loss={v_loss:.4f}, ppl={v_ppl:.3f}")
                    if v_loss < best_val_loss or not best_saved:
                        best_val_loss = v_loss
                        best_val_ppl = v_ppl
                        raw_student = getattr(student, "_orig_mod", student)
                        raw_student.save_pretrained(hf_dir)
                        tokenizer.save_pretrained(hf_dir)
                        best_saved = True

                if step >= max_steps:
                    break

    report = {
        "pod": pod,
        "base_student": BASE_STUDENT_ID,
        "teacher": TEACHER_ID,
        "keep_layers": KEEP_LAYERS,
        "params": sum(p.numel() for p in student.parameters()),
        "max_steps": max_steps,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "alpha_kl": ALPHA_KL,
        "pre_val_loss": pre_loss,
        "pre_val_ppl": pre_ppl,
        "best_val_loss": best_val_loss,
        "best_val_ppl": best_val_ppl,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    report_path.write_text(json.dumps(report, indent=2))
    del student, optimizer, scheduler
    torch.cuda.empty_cache()

    export_futures.append(export_pool.submit(export_pod_gguf, pod, hf_dir, gguf_dir))
    return report


def main():
    t_all = time.time()
    pods = resolve_pod_list()
    print(f"Orca XXS Multi-Pod Trainer | pods={pods} | teacher={TEACHER_ID} | batch={BATCH_SIZE}x{GRAD_ACCUM} | alpha_kl={ALPHA_KL}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(BASE_STUDENT_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    records, val_records = load_raw_corpus()
    ensure_llama_cpp()

    print(f"Loading teacher once: {TEACHER_ID}...")
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    if USE_COMPILE:
        teacher = torch.compile(teacher, mode="reduce-overhead")

    reports = []
    export_futures = []
    with ThreadPoolExecutor(max_workers=1) as export_pool:
        for pod in pods:
            rep = train_pod(pod, teacher, tokenizer, records, val_records, device, export_pool, export_futures)
            reports.append(rep)
        for fut in export_futures:
            fut.result()

    manifest = {
        "teacher": TEACHER_ID,
        "pods": {r["pod"]: {"gguf": f"orca-xxs-{r['pod']}-70m-q8_0.gguf", "best_val_ppl": r["best_val_ppl"]} for r in reports},
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "orca-xxs-manifest.json").write_text(json.dumps(manifest, indent=2))
    tar_path = OUT_ROOT / ("smoke_orca_xxs_pods.tar.gz" if SMOKE else "orca_xxs_pods_q8_0.tar.gz")
    subprocess.run(["tar", "-czf", str(tar_path), "-C", str(OUT_DIR), "orca-xxs-manifest.json", "pods"], check=True)
    print(f"ALL PODS DONE in {time.time() - t_all:.1f}s! Archive: {tar_path}")


if __name__ == "__main__":
    main()
