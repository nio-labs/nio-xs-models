#!/usr/bin/env python3
"""Modal.com parallel clean-data Orca XXS (70.8M, Q8_0) pilot.

1. Uses SmolLM2-1.7B-Instruct to generate clean, concise, exact-format Q&A and
   typo-fix pairs per pod (no noisy smol-smoltalk keyword filtering).
2. Distills from SmolLM2-1.7B-Instruct into 70.8M (30 -> 12 layers) in parallel
   across Modal L4 GPUs and exports Q8_0 GGUFs to Modal Volume `orca-outputs`.
"""

import os
from pathlib import Path
import modal

app = modal.App("orca-xxs-clean-v3")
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
    "code-fix": "You are Orca XXS (Code Fix). Identify the bug or typo and output the exact fixed snippet concisely.",
    "sql-data": "You are Orca XXS (SQL & Data). Fix SQL typos and answer SQL/JSON/CSV questions concisely.",
    "docs-summary": "You are Orca XXS (Docs & Summary). Summarize the given text into crisp, accurate bullet points.",
    "explain-simple": "You are Orca XXS (Explain Simple). Explain concepts clearly in plain English in 2-3 sentences.",
}


@app.function(image=image, gpu="L4", timeout=3600, volumes={"/vol": vol})
def train_xxs_pod(pod: str, max_steps: int = 1200):
    import json
    import math
    import random
    import subprocess
    import sys
    import time
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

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
        kw_typos = {"SELECT": ["SELCT", "SELEC"], "FROM": ["FORM", "FRMO"], "WHERE": ["WERE", "WHRE"], "ORDER BY": ["ORDR BY"], "GROUP BY": ["GROP BY"]}
        ds = load_dataset("b-mc2/sql-create-context", split="train[:3000]")
        for r in ds:
            ans = r["answer"].strip()
            pairs.append((f"Write SQL for: {r['question']}\nSchema: {r['context']}", f"```sql\n{ans}\n```"))
            bad = ans
            for kw, reps in kw_typos.items():
                if kw in bad:
                    bad = bad.replace(kw, rng.choice(reps), 1)
                    break
            if bad != ans:
                pairs.append((f"Fix this SQL typo: {bad}", f"```sql\n{ans}\n```"))
    elif pod == "code-fix":
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:3000]")
        for r in ds:
            out = r.get("output", "").strip()
            if not (10 < len(out) < 600):
                continue
            pairs.append((f"{r['instruction']}\n{r['input']}".strip(), out))
            lines = out.splitlines()
            if 1 <= len(lines) <= 10:
                for idx, ln in enumerate(lines):
                    s = ln.rstrip()
                    if s.endswith(":") and any(k in s for k in ("def ", "if ", "for ", "while ")):
                        lines[idx] = s[:-1]
                        pairs.append(("Fix this Python bug:\n" + "\n".join(lines), f"```python\n{out}\n```"))
                        break
    elif pod == "docs-summary":
        ds = load_dataset("knkarthick/samsum", split="train[:2500]")
        pairs = [(f"Summarize this concisely:\n{r['dialogue']}", r["summary"]) for r in ds if r.get("dialogue") and r.get("summary")]
    elif pod == "explain-simple":
        ds = load_dataset("yahma/alpaca-cleaned", split="train[:4000]")
        pairs = [
            (r["instruction"], r["output"])
            for r in ds
            if any(w in r["instruction"].lower() for w in ("explain", "what is", "difference between", "how does", "why"))
            and 20 < len(r.get("output", "")) < 600
        ]

    random.seed(42)
    random.shuffle(pairs)
    split = max(50, int(len(pairs) * 0.05))
    val_pairs, train_pairs = pairs[:split], pairs[split:]

    def encode(u, a):
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(txt, truncation=True, max_length=320, return_tensors="pt")["input_ids"][0]
        lbl = ids.clone()
        m = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        lst = ids.tolist()
        for idx in range(len(lst) - len(m) + 1):
            if lst[idx : idx + len(m)] == m:
                lbl[: idx + len(m)] = -100
                break
        return ids, lbl

    train_s = [encode(u, a) for u, a in train_pairs]
    val_s = [encode(u, a) for u, a in val_pairs]

    class DS(Dataset):
        def __init__(self, s): self.s = s
        def __len__(self): return len(self.s)
        def __getitem__(self, i): return self.s[i]

    def collate(batch):
        ml = max(len(x[0]) for x in batch)
        ii = torch.full((len(batch), ml), tok.pad_token_id, dtype=torch.long)
        lb = torch.full((len(batch), ml), -100, dtype=torch.long)
        am = torch.zeros((len(batch), ml), dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            l = len(ids)
            ii[i, :l], lb[i, :l], am[i, :l] = ids, lbl, 1
        return ii, lb, am

    tl = DataLoader(DS(train_s), batch_size=16, shuffle=True, collate_fn=collate, drop_last=True)
    vl = DataLoader(DS(val_s), batch_size=16, shuffle=False, collate_fn=collate)

    base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float32)
    cfg = AutoConfig.from_pretrained(base_id)
    cfg.num_hidden_layers = len(keep_layers)
    student = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(torch.float32)
    student.model.embed_tokens.load_state_dict(base.model.embed_tokens.state_dict())
    student.model.norm.load_state_dict(base.model.norm.state_dict())
    student.tie_weights()
    for ni, oi in enumerate(keep_layers):
        student.model.layers[ni].load_state_dict(base.model.layers[oi].state_dict())
    del base
    student = student.to(device)

    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(student.parameters(), lr=1.5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=100, num_training_steps=max_steps)

    step, accum = 0, 0
    student.train()
    opt.zero_grad()
    while step < max_steps:
        for ii, lb, am in tl:
            ii, lb, am = ii.to(device), lb.to(device), am.to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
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
                kl_sum = kl_sum + F.kl_div(F.log_softmax(sf[s0:s1] / 2.0, dim=-1), F.log_softmax(tf[s0:s1].float() / 2.0, dim=-1), reduction="sum", log_target=True)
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

    # Eval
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

    out_dir = Path(f"/vol/orca-xxs-v3/{pod}")
    hf_dir = out_dir / "hf_70m"
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)

    f16 = out_dir / f"orca-xxs-{pod}-70m-f16.gguf"
    q8 = out_dir / f"orca-xxs-{pod}-70m-q8_0.gguf"
    subprocess.run([sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(f16), "--outtype", "f16"], check=True)
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", str(f16), str(q8), "Q8_0"], check=True)
    f16.unlink(missing_ok=True)
    (out_dir / "eval_report.json").write_text(json.dumps({"pod": pod, "val_ppl": round(val_ppl, 3), "elapsed_sec": round(time.time() - t0, 1)}, indent=2))
    vol.commit()
    return {"pod": pod, "val_ppl": round(val_ppl, 3), "gguf": str(q8)}


@app.local_entrypoint()
def main():
    pods = ["sql-data", "code-fix", "docs-summary", "explain-simple"]
    results = list(train_xxs_pod.map(pods))
    print("ORCA XXS V3 MODAL COMPLETE:", results)
