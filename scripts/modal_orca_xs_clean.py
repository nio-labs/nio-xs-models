#!/usr/bin/env python3
"""Modal.com Orca XS (135M, Q4_K_M) clean general distillation + lead router.

Zero hardcoded prompt-answer pairs, zero keyword filters, zero typo dictionaries:
  1. train_xs_general (A100): Distills SmolLM2-1.7B-Instruct -> SmolLM2-135M-Instruct
     on unfiltered HuggingFaceTB/smol-smoltalk + yahma/alpaca-cleaned.
  2. train_xs_lead (L4): Trains orca-xs-lead to route SQL (b-mc2/sql-create-context
     + general char perturbations) -> `sql` and general/coding/DevOps -> `coding-expertise`.
"""

import modal

app = modal.App("orca-xs-clean-v1")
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

GENERAL_SYSTEM = "You are Orca XS (135M), a concise, helpful assistant developed by Nio Labs."
LEAD_SYSTEM = "You are Orca XS Lead, a fast router. Reply with the single best pod name for the user's request."


def corrupt_token(word: str, rng) -> str:
    if len(word) < 4 or not word.isalpha():
        return word
    op = rng.choice(["drop", "swap", "dup"])
    idx = rng.randint(1, len(word) - 2)
    if op == "drop":
        return word[:idx] + word[idx + 1 :]
    if op == "swap":
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    return word[:idx] + word[idx] + word[idx:]


def perturb_query(text: str, rng) -> str:
    tokens = text.split(" ")
    cand = [i for i, t in enumerate(tokens) if len(t) >= 4 and t.isalpha()]
    if not cand:
        return text
    for i in rng.sample(cand, min(len(cand), rng.choice([1, 2]))):
        tokens[i] = corrupt_token(tokens[i], rng)
    return " ".join(tokens)


@app.function(image=image, gpu="A100", timeout=3600, volumes={"/vol": vol})
def train_xs_general(max_steps: int = 1000):
    import json
    import math
    import random
    import subprocess
    import sys
    import time
    from pathlib import Path

    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    device = torch.device("cuda")
    teacher_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    pairs = []
    smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:20000]")
    for r in smol:
        msgs = r.get("messages") or []
        if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
            u, a = msgs[0]["content"].strip(), msgs[1]["content"].strip()
            if 20 < len(a) < 900 and 5 < len(u) < 500:
                pairs.append((u, a))

    alpaca = load_dataset("yahma/alpaca-cleaned", split="train[:15000]")
    for r in alpaca:
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        u = f"{inst}\n{inp}".strip() if inp else inst
        if 20 < len(out) < 900 and 5 < len(u) < 500:
            pairs.append((u, out))

    rng = random.Random(42)
    rng.shuffle(pairs)
    split = max(200, int(len(pairs) * 0.03))
    val_pairs, train_pairs = pairs[:split], pairs[split:]
    print(f"[xs-general] Dataset built: train={len(train_pairs)}, val={len(val_pairs)}")

    def encode(u, a):
        msgs = [
            {"role": "system", "content": GENERAL_SYSTEM},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(txt, truncation=True, max_length=320, return_tensors="pt")["input_ids"][0]
        p_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_len = tok(p_txt, truncation=True, max_length=320, return_tensors="pt")["input_ids"].shape[1]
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

    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=torch.bfloat16).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(max_steps * 0.08), max_steps)

    step = 0
    accum = 0
    student.train()
    while step < max_steps:
        for ii, lb, am in tl:
            ii, lb, am = ii.to(device), lb.to(device), am.to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tl_out = teacher(input_ids=ii, attention_mask=am).logits
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sl_out = student(input_ids=ii, attention_mask=am).logits

            ss = sl_out[:, :-1, :].contiguous().float()
            st = tl_out[:, :-1, :].contiguous()
            sy = lb[:, 1:].contiguous()
            mask = sy != -100
            sf, tf, yf = ss[mask], st[mask], sy[mask]
            del sl_out, tl_out, ss, st, sy

            ce = F.cross_entropy(sf, yf)
            nt = sf.size(0)
            kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            for s0 in range(0, nt, 2048):
                s1 = min(s0 + 2048, nt)
                kl_sum = kl_sum + F.kl_div(
                    F.log_softmax(sf[s0:s1] / 2.0, dim=-1),
                    F.log_softmax(tf[s0:s1].float() / 2.0, dim=-1),
                    reduction="sum",
                    log_target=True,
                )
            kl = (kl_sum / max(1, nt)) * 4.0
            loss = (0.6 * ce + 0.4 * kl) / 2
            loss.backward()
            accum += 1
            if accum == 2:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                accum = 0
                if step % 100 == 0 or step == max_steps:
                    print(f"[xs-general] step {step}/{max_steps} | elapsed={time.time()-t0:.1f}s")
                if step >= max_steps:
                    break

    student.eval()
    tloss, ttok = 0.0, 0
    with torch.no_grad():
        for ii, lb, am in vl:
            ii, lb, am = ii.to(device), lb.to(device), am.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = student(input_ids=ii, attention_mask=am).logits
            sl = lg[:, :-1, :].contiguous().float()
            sy = lb[:, 1:].contiguous()
            tloss += F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100, reduction="sum").item()
            ttok += (sy != -100).sum().item()
    val_ppl = math.exp(min(20.0, tloss / max(1, ttok)))

    out_dir = Path("/vol/orca-xs-clean")
    hf_dir = out_dir / "hf_general"
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)

    f16 = out_dir / "orca-xs-coding-expertise-135m-f16.gguf"
    q4 = out_dir / "orca-xs-coding-expertise-135m-q4_k_m.gguf"
    subprocess.run(
        [sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", str(f16), str(q4), "Q4_K_M"], check=True)
    f16.unlink(missing_ok=True)
    (out_dir / "general_eval.json").write_text(
        json.dumps({"pod": "coding-expertise", "val_ppl": round(val_ppl, 3), "elapsed_sec": round(time.time() - t0, 1)}, indent=2)
    )
    vol.commit()
    return {"pod": "coding-expertise", "val_ppl": round(val_ppl, 3), "gguf": str(q4)}


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/vol": vol})
def train_xs_lead(max_steps: int = 800):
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
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    device = torch.device("cuda")
    base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rng = random.Random(42)
    sql_pairs = []
    syn_sql = load_dataset("gretelai/synthetic_text_to_sql", split="train[:1500]")
    for r in syn_sql:
        q = (r.get("sql_prompt") or "").strip()
        ans = (r.get("sql") or "").strip()
        if q:
            sql_pairs.append((q, "sql"))
        if ans and len(ans) < 350:
            sql_pairs.append((ans, "sql"))
            bad = perturb_query(ans, rng)
            if bad != ans:
                sql_pairs.append((bad, "sql"))
    sql_ds = load_dataset("b-mc2/sql-create-context", split="train[:1500]")
    for r in sql_ds:
        q = (r.get("question") or "").strip()
        ans = (r.get("answer") or "").strip()
        if q:
            sql_pairs.append((q, "sql"))
        if ans:
            bad = perturb_query(ans, rng)
            if bad != ans:
                sql_pairs.append((bad, "sql"))
    rng.shuffle(sql_pairs)
    sql_pairs = sql_pairs[:2000]

    gen_pairs = []
    smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:2000]")
    for r in smol:
        msgs = r.get("messages") or []
        if msgs and msgs[0].get("role") == "user":
            u = msgs[0]["content"].strip()
            if 5 < len(u) < 400:
                gen_pairs.append((u, "coding-expertise"))
    alpaca = load_dataset("yahma/alpaca-cleaned", split="train[:2000]")
    for r in alpaca:
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        u = f"{inst}\n{inp}".strip() if inp else inst
        if 5 < len(u) < 400:
            gen_pairs.append((u, "coding-expertise"))
    rng.shuffle(gen_pairs)
    gen_pairs = gen_pairs[:2000]

    all_pairs = sql_pairs + gen_pairs
    rng.shuffle(all_pairs)
    split = max(100, int(len(all_pairs) * 0.05))
    val_pairs, train_pairs = all_pairs[:split], all_pairs[split:]
    print(f"[xs-lead] Dataset built: train={len(train_pairs)}, val={len(val_pairs)}")

    def encode(u, pod):
        msgs = [{"role": "system", "content": LEAD_SYSTEM}, {"role": "user", "content": u}, {"role": "assistant", "content": pod}]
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
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(max_steps * 0.08), max_steps)

    step = 0
    accum = 0
    model.train()
    while step < max_steps:
        for ii, lb, am in tl:
            ii, lb, am = ii.to(device), lb.to(device), am.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=ii, attention_mask=am).logits
            sl = lg[:, :-1, :].contiguous().float()
            sy = lb[:, 1:].contiguous()
            loss = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100) / 2
            loss.backward()
            accum += 1
            if accum == 2:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                accum = 0
                if step % 200 == 0 or step == max_steps:
                    print(f"[xs-lead] step {step}/{max_steps} | elapsed={time.time()-t0:.1f}s")
                if step >= max_steps:
                    break

    model.eval()
    correct = 0
    total = min(100, len(val_pairs))
    with torch.no_grad():
        for u, expected in val_pairs[:total]:
            msgs = [{"role": "system", "content": LEAD_SYSTEM}, {"role": "user", "content": u}]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(p_txt, return_tensors="pt").to(device)
            out = model.generate(**inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
            pred = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if expected in pred:
                correct += 1
    val_acc = round(correct / max(1, total), 3)
    print(f"[xs-lead] val_acc={val_acc} ({correct}/{total})")

    out_dir = Path("/vol/orca-xs-clean")
    hf_dir = out_dir / "hf_lead"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)

    f16 = out_dir / "orca-xs-lead-135m-f16.gguf"
    q4 = out_dir / "orca-xs-lead-135m-q4_k_m.gguf"
    subprocess.run(
        [sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", str(f16), str(q4), "Q4_K_M"], check=True)
    f16.unlink(missing_ok=True)
    (out_dir / "lead_eval.json").write_text(
        json.dumps({"pod": "lead", "val_acc": val_acc, "elapsed_sec": round(time.time() - t0, 1)}, indent=2)
    )
    vol.commit()
    return {"pod": "lead", "val_acc": val_acc, "gguf": str(q4)}


@app.local_entrypoint()
def main():
    res = train_xs_lead.remote()
    print("ORCA XS LEAD COMPLETE:", res)
