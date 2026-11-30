#!/usr/bin/env python3
"""Modal.com parallel Orca XXS v4 (70.8M, Q8_0) specialist pod trainer.

Fixes the 4 weak/mismatched pods using real datasets + SmolLM2-1.7B-Instruct
logit distillation (zero hardcoded prompt-answer pairs):
  - sql-data: b-mc2/sql-create-context with 1-2 programmatic SQL keyword typos
  - docs-summary: alpaca-cleaned + smol-smoltalk summary & bullet-point tasks
  - code-qa: python_code_instructions_18k_alpaca + technical/Linux/Docker/Python Q&A
  - explain-simple: alpaca-cleaned + smol-smoltalk conceptual explanations
"""

import modal

app = modal.App("orca-xxs-v4")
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

POD_SYSTEMS = {
    "sql-data": "You are Orca XXS (SQL & Data). Fix SQL typos preserving exact table and column names, or write concise SQL.",
    "docs-summary": "You are Orca XXS (Docs & Summary). Summarize topics into crisp, accurate bullet points.",
    "code-qa": "You are Orca XXS (Code & Systems Q&A). Answer Python, Linux, Docker, and programming questions clearly and concisely.",
    "explain-simple": "You are Orca XXS (Explain Simple). Explain concepts clearly in plain English, using analogies when asked.",
}


@app.function(image=image, gpu="L4", timeout=3600, volumes={"/vol": vol})
def train_xxs_pod(pod: str, max_steps: int = 1200):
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
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    t0 = time.time()
    device = torch.device("cuda")
    teacher_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    keep_layers = [0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 29]
    sys_prompt = POD_SYSTEMS[pod]

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rng = random.Random(123)
    pairs = []

    if pod == "sql-data":
        kw_typos = {
            "SELECT": ["SELCT", "SELEC", "SLECT"],
            "FROM": ["FORM", "FRMO"],
            "WHERE": ["WERE", "WHRE"],
            "ORDER BY": ["ORDR BY"],
            "GROUP BY": ["GROP BY"],
            "INSERT INTO": ["INSRT INTO"],
            "UPDATE": ["UPDAT"],
        }
        ds = load_dataset("b-mc2/sql-create-context", split="train[:4000]")
        for r in ds:
            ans = r["answer"].strip()
            pairs.append((f"Write SQL for: {r['question']}\nSchema: {r['context']}", f"```sql\n{ans}\n```"))
            # Apply 1 or 2 keyword typos so multi-typo queries like SELCT * FORM are covered
            bad = ans
            hits = [kw for kw in kw_typos if kw in bad]
            if hits:
                n_corrupt = min(len(hits), rng.choice([1, 2]))
                for kw in rng.sample(hits, n_corrupt):
                    bad = bad.replace(kw, rng.choice(kw_typos[kw]), 1)
                if bad != ans:
                    pairs.append((f"Fix this SQL typo: {bad}", f"```sql\n{ans}\n```"))

    elif pod == "docs-summary":
        alpaca = load_dataset("yahma/alpaca-cleaned", split="train[:20000]")
        sum_kw = ("summarize", "summary", "bullet", "points", "list 3", "give 3", "give me 3", "overview", "key takeaways")
        for r in alpaca:
            inst = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if not (25 < len(out) < 700):
                continue
            low = inst.lower()
            if any(k in low for k in sum_kw) or "\n- " in out or "\n1." in out:
                u = f"{inst}\n{inp}".strip() if inp else inst
                pairs.append((u, out))
        smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:15000]")
        for r in smol:
            msgs = r.get("messages") or []
            if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                u, a = msgs[0]["content"].strip(), msgs[1]["content"].strip()
                if 25 < len(a) < 700 and any(k in u.lower() for k in sum_kw):
                    pairs.append((u, a))
            if len(pairs) >= 4500:
                break

    elif pod == "code-qa":
        py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:3000]")
        for r in py_ds:
            inst = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if 20 < len(out) < 700:
                pairs.append((f"{inst}\n{inp}".strip() if inp else inst, out))
        tech_kw = ("python", "linux", "docker", "server", "bash", "shell", "ssh", "security", "secure", "network", "dns", "http", "git", "database", "sql", "api", "container", "list", "tuple")
        alpaca = load_dataset("yahma/alpaca-cleaned", split="train[:20000]")
        for r in alpaca:
            inst = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if 20 < len(out) < 700 and any(k in inst.lower() for k in tech_kw):
                pairs.append((f"{inst}\n{inp}".strip() if inp else inst, out))
        smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:15000]")
        for r in smol:
            msgs = r.get("messages") or []
            if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                u, a = msgs[0]["content"].strip(), msgs[1]["content"].strip()
                if 20 < len(a) < 700 and any(k in u.lower() for k in tech_kw):
                    pairs.append((u, a))
            if len(pairs) >= 6000:
                break

    elif pod == "explain-simple":
        exp_kw = ("explain", "what is", "what are", "difference between", "how does", "how do", "analogy", "in simple", "why does")
        alpaca = load_dataset("yahma/alpaca-cleaned", split="train[:20000]")
        for r in alpaca:
            inst = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if 20 < len(out) < 700 and any(k in inst.lower() for k in exp_kw):
                pairs.append((f"{inst}\n{inp}".strip() if inp else inst, out))
        smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:15000]")
        for r in smol:
            msgs = r.get("messages") or []
            if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                u, a = msgs[0]["content"].strip(), msgs[1]["content"].strip()
                if 20 < len(a) < 700 and any(k in u.lower() for k in exp_kw):
                    pairs.append((u, a))
            if len(pairs) >= 5000:
                break

    rng.shuffle(pairs)
    pairs = pairs[:5000]
    split = max(80, int(len(pairs) * 0.05))
    val_pairs, train_pairs = pairs[:split], pairs[split:]
    print(f"[{pod}] Dataset built: train={len(train_pairs)}, val={len(val_pairs)}")

    def encode(u, a):
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]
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

    tl = DataLoader(DS(train_pairs), batch_size=8, shuffle=True, collate_fn=collate)
    vl = DataLoader(DS(val_pairs), batch_size=8, shuffle=False, collate_fn=collate)

    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=torch.bfloat16).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    full = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    cfg = AutoConfig.from_pretrained(base_id)
    cfg.num_hidden_layers = len(keep_layers)
    student = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.bfloat16)
    sd, fsd = student.state_dict(), full.state_dict()
    for k in sd:
        if k.startswith("model.layers."):
            parts = k.split(".")
            parts[2] = str(keep_layers[int(parts[2])])
            sd[k].copy_(fsd[".".join(parts)])
        elif k in fsd:
            sd[k].copy_(fsd[k])
    del full
    student.to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=2.5e-4, weight_decay=0.01)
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
            loss = (0.4 * ce + 0.6 * kl) / 2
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
                    print(f"[{pod}] step {step}/{max_steps} | elapsed={time.time()-t0:.1f}s")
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

    out_dir = Path(f"/vol/orca-xxs-v4/{pod}")
    hf_dir = out_dir / "hf_70m"
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)

    f16 = out_dir / f"orca-xxs-{pod}-70m-f16.gguf"
    q8 = out_dir / f"orca-xxs-{pod}-70m-q8_0.gguf"
    subprocess.run(
        [sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", str(f16), str(q8), "Q8_0"], check=True)
    f16.unlink(missing_ok=True)
    (out_dir / "eval_report.json").write_text(
        json.dumps({"pod": pod, "val_ppl": round(val_ppl, 3), "elapsed_sec": round(time.time() - t0, 1)}, indent=2)
    )
    vol.commit()
    return {"pod": pod, "val_ppl": round(val_ppl, 3), "gguf": str(q8)}


@app.local_entrypoint()
def main():
    pods = ["sql-data", "docs-summary", "code-qa", "explain-simple"]
    results = list(train_xxs_pod.map(pods))
    print("ORCA XXS V4 COMPLETE:", results)
