#!/usr/bin/env python3
"""Modal.com Orca XXS Lead (70.8M, Q8_0) router trainer.

Trains `orca-xxs-lead` on real datasets balanced across the 5 installed pods:
  - sql-data
  - code-fix
  - code-qa
  - docs-summary
  - explain-simple
Exports Q8_0 GGUF to Modal Volume `orca-outputs` (/vol/orca-xxs-v3/lead/).
"""

import modal

app = modal.App("orca-xxs-lead-v3")
vol = modal.Volume.from_name("orca-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.48.3",
        "datasets==3.2.0",
        "accelerate==1.3.0",
        "sentencepiece",
        "protobuf",
        "gguf",
        "jinja2>=3.1.6",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/ggerganov/llama.cpp /opt/llama.cpp && "
        "cmake -B /opt/llama.cpp/build /opt/llama.cpp -DGGML_CUDA=OFF && "
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j 8"
    )
)

SYSTEM_PROMPT = (
    "You are Orca XXS Lead, a fast router. "
    "Reply with the single best pod name for the user's request."
)


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/vol": vol})
def train_lead(max_steps: int = 1000):
    import json
    import random
    import subprocess
    import sys
    import time
    from pathlib import Path

    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    t0 = time.time()
    device = torch.device("cuda")
    base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    keep_layers = [0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 29]

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rng = random.Random(42)
    per_pod = 900

    # 1. sql-data: real SQL queries + programmatic SQL keyword typo perturbations
    kw_typos = {
        "SELECT": ["SELCT", "SELEC", "SLECT"],
        "FROM": ["FORM", "FRMO"],
        "WHERE": ["WERE", "WHRE"],
        "ORDER BY": ["ORDR BY"],
        "GROUP BY": ["GROP BY"],
        "INSERT INTO": ["INSRT INTO"],
        "UPDATE": ["UPDAT"],
    }
    sql_ds = load_dataset("b-mc2/sql-create-context", split="train[:2000]")
    sql_pairs = []
    for r in sql_ds:
        ans = r["answer"].strip()
        sql_pairs.append((f"Write SQL for: {r['question']}\nSchema: {r['context']}", "sql-data"))
        bad = ans
        for kw, reps in kw_typos.items():
            if kw in bad:
                bad = bad.replace(kw, rng.choice(reps), 1)
                break
        if bad != ans:
            sql_pairs.append((f"Fix this SQL typo: {bad}", "sql-data"))
    rng.shuffle(sql_pairs)
    sql_pairs = sql_pairs[:per_pod]

    # 2. code-fix: programmatic Python syntax bugs + bug-fix requests
    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:4000]")
    fix_pairs = []
    qa_pairs = []
    for r in py_ds:
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        if not prompt or len(prompt) > 400:
            continue
        lines = out.splitlines()
        broke = False
        if 1 <= len(lines) <= 10:
            for idx, ln in enumerate(lines):
                s = ln.rstrip()
                if s.endswith(":") and any(k in s for k in ("def ", "if ", "for ", "while ")):
                    broken = list(lines)
                    broken[idx] = s[:-1]
                    fix_pairs.append(("Fix this Python bug:\n" + "\n".join(broken), "code-fix"))
                    broke = True
                    break
        if any(w in inst.lower() for w in ("fix", "debug", "error", "bug", "typo", "correct")):
            fix_pairs.append((prompt, "code-fix"))
        elif not broke:
            qa_pairs.append((prompt, "code-qa"))

    alpaca = load_dataset("yahma/alpaca-cleaned", split="train[:12000]")
    tech_kw = ("python", "linux", "docker", "server", "bash", "shell", "ssh", "firewall", "git", "api", "http", "code", "program", "script", "ubuntu", "chmod")
    sum_kw = ("summarize", "summary", "bullet point", "bullet points", "tldr", "tl;dr", "in short")
    exp_kw = ("explain", "what is", "what are", "difference between", "how does", "how do", "analogy", "in simple terms", "why does")

    sum_pairs = []
    exp_pairs = []
    for r in alpaca:
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        low = inst.lower()
        if not prompt or len(prompt) > 400:
            continue
        if any(k in low for k in sum_kw):
            sum_pairs.append((prompt, "docs-summary"))
        elif any(k in low for k in exp_kw):
            exp_pairs.append((prompt, "explain-simple"))
        elif any(k in low for k in tech_kw):
            qa_pairs.append((prompt, "code-qa"))

    # 3. docs-summary: samsum + alpaca summarize prompts
    samsum = load_dataset("knkarthick/samsum", split="train[:1500]")
    for r in samsum:
        dlg = (r.get("dialogue") or "").strip()
        if dlg:
            sum_pairs.append((f"Summarize this concisely:\n{dlg[:350]}", "docs-summary"))

    for lst in (fix_pairs, qa_pairs, sum_pairs, exp_pairs):
        rng.shuffle(lst)

    all_pairs = (
        sql_pairs
        + fix_pairs[:per_pod]
        + qa_pairs[:per_pod]
        + sum_pairs[:per_pod]
        + exp_pairs[:per_pod]
    )
    rng.shuffle(all_pairs)
    split = max(100, int(len(all_pairs) * 0.05))
    val_pairs, train_pairs = all_pairs[:split], all_pairs[split:]
    print(f"Dataset built: train={len(train_pairs)}, val={len(val_pairs)}")

    def encode(u: str, pod: str):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": u},
            {"role": "assistant", "content": pod},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(txt, truncation=True, max_length=256, return_tensors="pt")["input_ids"][0]
        p_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_len = tok(p_txt, truncation=True, max_length=256, return_tensors="pt")["input_ids"].shape[1]
        lbl = ids.clone()
        lbl[: min(p_len, len(lbl))] = -100
        return ids, lbl

    class DS(Dataset):
        def __init__(self, items):
            self.data = [encode(u, a) for u, a in items]

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            return self.data[i]

    def collate(batch):
        ml = max(x[0].size(0) for x in batch)
        ii = torch.full((len(batch), ml), tok.pad_token_id, dtype=torch.long)
        lb = torch.full((len(batch), ml), -100, dtype=torch.long)
        am = torch.zeros((len(batch), ml), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ii[i, : x.size(0)] = x
            lb[i, : y.size(0)] = y
            am[i, : x.size(0)] = 1
        return ii, lb, am

    tl = DataLoader(DS(train_pairs), batch_size=16, shuffle=True, collate_fn=collate)
    vl = DataLoader(DS(val_pairs), batch_size=16, shuffle=False, collate_fn=collate)

    # Prune SmolLM2-135M-Instruct (30 -> 12 layers = 70.8M)
    full = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    cfg = AutoConfig.from_pretrained(base_id)
    cfg.num_hidden_layers = len(keep_layers)
    student = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.bfloat16)
    sd = student.state_dict()
    fsd = full.state_dict()
    for k in sd:
        if k.startswith("model.layers."):
            parts = k.split(".")
            parts[2] = str(keep_layers[int(parts[2])])
            sd[k].copy_(fsd[".".join(parts)])
        elif k in fsd:
            sd[k].copy_(fsd[k])
    del full
    student.to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(max_steps * 0.08), max_steps)

    step = 0
    accum = 0
    student.train()
    while step < max_steps:
        for ii, lb, am in tl:
            ii, lb, am = ii.to(device), lb.to(device), am.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = student(input_ids=ii, attention_mask=am).logits
            sl = lg[:, :-1, :].contiguous().float()
            sy = lb[:, 1:].contiguous()
            loss = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100) / 2
            loss.backward()
            accum += 1
            if accum == 2:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                accum = 0
                if step % 200 == 0 or step == max_steps:
                    print(f"[lead] step {step}/{max_steps} | elapsed={time.time()-t0:.1f}s")
                if step >= max_steps:
                    break

    # Eval routing accuracy on held-out val_pairs
    student.eval()
    correct = 0
    total = min(100, len(val_pairs))
    with torch.no_grad():
        for u, expected in val_pairs[:total]:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(p_txt, return_tensors="pt").to(device)
            out = student.generate(**inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
            pred = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if expected in pred:
                correct += 1
    val_acc = round(correct / max(1, total), 3)
    print(f"[lead] val_acc={val_acc} ({correct}/{total})")

    out_dir = Path("/vol/orca-xxs-v3/lead")
    hf_dir = out_dir / "hf_70m"
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)

    f16 = out_dir / "orca-xxs-lead-70m-f16.gguf"
    q8 = out_dir / "orca-xxs-lead-70m-q8_0.gguf"
    subprocess.run(
        [sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", str(f16), str(q8), "Q8_0"], check=True)
    f16.unlink(missing_ok=True)
    (out_dir / "eval_report.json").write_text(
        json.dumps({"pod": "lead", "val_acc": val_acc, "elapsed_sec": round(time.time() - t0, 1)}, indent=2)
    )
    vol.commit()
    return {"pod": "lead", "val_acc": val_acc, "gguf": str(q8)}


@app.local_entrypoint()
def main():
    res = train_lead.remote()
    print("ORCA XXS LEAD COMPLETE:", res)
