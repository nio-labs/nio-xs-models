#!/usr/bin/env python3
"""Modal.com parallel Orca XS (135M) fix for sql, debugging, and coding-expertise.

Runs all 3 pods simultaneously on L4 GPUs (~4-6 min total) with clean bug/typo-fix
and SQL/code Q&A pairs, merges LoRA, and exports Q4_K_M GGUFs to `orca-xs-outputs`.
"""

from pathlib import Path
import modal

app = modal.App("orca-xs-fix3")
vol = modal.Volume.from_name("orca-xs-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.48.3",
        "datasets==3.2.0",
        "accelerate==1.3.0",
        "peft==0.14.0",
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


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/vol": vol})
def train_xs_pod(pod_name: str, max_steps: int = 500):
    import random
    import subprocess
    import sys
    import time
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    device = torch.device("cuda")
    base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def corrupt_sql(rng, sql_text: str):
        """Programmatically introduce 1-2 realistic typos into a real SQL query."""
        kw_typos = {
            "SELECT": ["SELCT", "SELEC", "SLECT"],
            "FROM": ["FORM", "FRMO", "FOM"],
            "WHERE": ["WERE", "WHRE", "WHEER"],
            "INSERT": ["INSRET", "INSRT"],
            "VALUES": ["VALUS", "VALES"],
            "UPDATE": ["UPDTE", "UPDAE"],
            "DELETE": ["DELTE", "DELET"],
            "ORDER BY": ["ORDR BY", "ODER BY"],
            "GROUP BY": ["GROP BY", "GRUP BY"],
            "INNER JOIN": ["INER JON", "INNER JON"],
            "CREATE TABLE": ["CRETE TABLE", "CREAT TABLE"],
        }
        corrupted = sql_text
        changed = False
        keys = list(kw_typos.keys())
        rng.shuffle(keys)
        for kw in keys:
            if kw in corrupted:
                corrupted = corrupted.replace(kw, rng.choice(kw_typos[kw]), 1)
                changed = True
                if rng.random() < 0.5:
                    break
        if not changed and corrupted.endswith(";"):
            corrupted = corrupted[:-1]
            changed = True
        return corrupted if changed else None

    def corrupt_python(rng, code_text: str):
        """Programmatically introduce 1 realistic syntax bug into a real Python snippet."""
        lines = code_text.splitlines()
        if not lines or len(lines) > 12:
            return None
        cand_idxs = list(range(len(lines)))
        rng.shuffle(cand_idxs)
        for idx in cand_idxs:
            ln = lines[idx]
            s = ln.rstrip()
            if s.endswith(":") and any(k in s for k in ("def ", "if ", "for ", "while ", "elif ", "else")):
                lines[idx] = s[:-1]
                return "\n".join(lines)
            if " == " in s:
                lines[idx] = s.replace(" == ", " = ", 1)
                return "\n".join(lines)
            if s.endswith(")") and "(" in s:
                lines[idx] = s[:-1]
                return "\n".join(lines)
        return None

    rng = random.Random(123)
    if pod_name == "sql":
        sys_prompt = "You are Orca XS (SQL). Fix SQL typos and write concise, valid SQL queries."
        ds = load_dataset("b-mc2/sql-create-context", split="train[:4000]")
        pairs = []
        for r in ds:
            ans = r["answer"].strip()
            pairs.append((f"Write SQL for: {r['question']}\nSchema: {r['context']}", f"```sql\n{ans}\n```"))
            bad = corrupt_sql(rng, ans)
            if bad:
                pairs.append((f"Fix this SQL typo: {bad}", f"```sql\n{ans}\n```"))
    elif pod_name == "debugging":
        sys_prompt = "You are Orca XS (Debugging). Spot typos and bugs and show the exact fixed snippet."
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:4000]")
        pairs = []
        for r in ds:
            out = r.get("output", "").strip()
            if not out or len(out) > 600:
                continue
            bad = corrupt_python(rng, out)
            if bad:
                pairs.append((f"Fix this Python bug:\n{bad}", f"```python\n{out}\n```"))
            elif len(pairs) < 2500:
                pairs.append((f"{r['instruction']}\n{r['input']}".strip(), out))
    else:
        sys_prompt = "You are Orca XS (Coding). Answer coding questions and provide concise fixes."
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:4000]")
        pairs = []
        for r in ds:
            out = r.get("output", "").strip()
            if not out or len(out) > 700:
                continue
            pairs.append((f"{r['instruction']}\n{r['input']}".strip(), out))
            bad = corrupt_python(rng, out)
            if bad and rng.random() < 0.4:
                pairs.append((f"Fix this Python bug:\n{bad}", f"```python\n{out}\n```"))

    random.seed(42)
    random.shuffle(pairs)

    def encode(u, a):
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(txt, truncation=True, max_length=384, return_tensors="pt")["input_ids"][0]
        lbl = ids.clone()
        m = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        lst = ids.tolist()
        for idx in range(len(lst) - len(m) + 1):
            if lst[idx : idx + len(m)] == m:
                lbl[: idx + len(m)] = -100
                break
        return ids, lbl

    samples = [encode(u, a) for u, a in pairs]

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

    loader = DataLoader(DS(samples), batch_size=16, shuffle=True, collate_fn=collate, drop_last=True)
    base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16).to(device)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["down_proj", "gate_proj", "o_proj", "q_proj", "up_proj", "k_proj", "v_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=40, num_training_steps=max_steps)

    step = 0
    model.train()
    opt.zero_grad()
    while step < max_steps:
        for ii, lb, am in loader:
            ii, lb, am = ii.to(device), lb.to(device), am.to(device)
            logits = model(input_ids=ii, attention_mask=am).logits
            sl = logits[:, :-1, :].contiguous().float()
            sy = lb[:, 1:].contiguous()
            loss = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 100 == 0 or step == max_steps:
                print(f"[{pod_name}] step {step}/{max_steps} | loss={loss.item():.4f} | elapsed={time.time()-t0:.1f}s")
            if step >= max_steps:
                break

    merged = model.merge_and_unload().to(torch.float16)
    out_dir = Path(f"/vol/orca_xs_fix3/{pod_name}")
    hf_dir = out_dir / "hf_135m"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)

    f16 = out_dir / f"orca-xs-{pod_name}-135m-f16.gguf"
    q4 = out_dir / f"orca-xs-{pod_name}-135m-q4_k_m.gguf"
    subprocess.run([sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(f16), "--outtype", "f16"], check=True)
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", str(f16), str(q4), "Q4_K_M"], check=True)
    f16.unlink(missing_ok=True)
    vol.commit()
    return {"pod": pod_name, "gguf": str(q4), "elapsed_sec": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main():
    results = list(train_xs_pod.map(["sql", "debugging", "coding-expertise"]))
    print("ORCA XS FIX3 MODAL COMPLETE:", results)
