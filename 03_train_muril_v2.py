import argparse, json, math, os, random, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ["None", "Low", "Medium", "High"]
L2I = {l: i for i, l in enumerate(LABELS)}
HEDGE_RE = re.compile(
    r"\b(?:maybe|perhaps|possibly|might|could be|may be|reportedly|unconfirmed|"
    r"rumou?rs?|think|appears?|seems?|apparently|suspected|likely|not sure|"
    r"unsure|allegedly|unclear|probably|rumoured|sources say|i heard|if true|unverified)\b",
    re.IGNORECASE,
)

def clean_text(s):
    s = re.sub(r"https?\S*", "", str(s))
    s = re.sub(r"^RT\s+@\w+:?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"@\w+", "", s)
    return re.sub(r"\s+", " ", s.replace("#", "")).strip()

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class CrisisDS(Dataset):
    def __init__(self, df, tok, max_len):
        texts = df["text"].map(clean_text).tolist()
        self.enc = tok(texts, truncation=True, max_length=max_len, padding="max_length")
        self.sev = [L2I[x] for x in df["danger_level"].astype(str)]
        self.emg = [float(x) for x in df["is_emergency"]]
        self.hdg = [float(x) for x in df["is_hedge"]] if "is_hedge" in df.columns else [1.0 if HEDGE_RE.search(t) else 0.0 for t in texts]
    def __len__(self):
        return len(self.sev)
    def __getitem__(self, i):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][i], dtype=torch.long),
            "attention_mask": torch.tensor(self.enc["attention_mask"][i], dtype=torch.long),
            "sev": torch.tensor(self.sev[i], dtype=torch.long),
            "emg": torch.tensor(self.emg[i], dtype=torch.float),
            "hdg": torch.tensor(self.hdg[i], dtype=torch.float),
        }

class EucsaEncoder(nn.Module):
    def __init__(self, model_name, drop=0.2, freeze_emb=False, grad_ckpt=False):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        if freeze_emb:
            for p in self.enc.get_input_embeddings().parameters():
                p.requires_grad = False
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(drop)
        self.head_sev = nn.Linear(h, 4)
        self.head_emg = nn.Linear(h, 1)
        self.head_hdg = nn.Linear(h, 1)
    def forward(self, input_ids, attention_mask):
        z = self.drop(self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        return self.head_sev(z), self.head_emg(z).squeeze(-1), self.head_hdg(z).squeeze(-1)

def fit_temp(logits, labels):
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=50)
    lt, yt = torch.tensor(logits, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lt / t.clamp(min=0.05, max=10.0), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.clamp(min=0.05, max=10.0).item())

def ece_score(probs, labels, bins=10):
    confs, preds = probs.max(1), probs.argmax(1)
    accs = (preds == labels).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (confs >= edges[i] if i == 0 else confs > edges[i]) & (confs <= edges[i + 1])
        if m.any():
            ece += abs(accs[m].mean() - confs[m].mean()) * m.mean()
    return float(ece)

def enable_dropout(m):
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()

@torch.no_grad()
def predict(model, loader, dev, temp=1.0, mc_passes=1, use_amp=False):
    model.eval()
    if mc_passes > 1:
        enable_dropout(model)
    sev_l, emg_l, hdg_l, p_passes = None, None, None, []
    for p_idx in range(mc_passes):
        s_all, e_all, h_all, ys, ye = [], [], [], [], []
        for b in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                ls, le, lh = model(b["input_ids"].to(dev), b["attention_mask"].to(dev))
            s_all.append(ls.float().cpu().numpy())
            e_all.append(le.float().cpu().numpy())
            h_all.append(lh.float().cpu().numpy())
            ys.append(b["sev"].numpy())
            ye.append(b["emg"].numpy())
        ls_np = np.concatenate(s_all)
        p_passes.append(F.softmax(torch.tensor(ls_np) / temp, dim=-1).numpy())
        if p_idx == 0:
            sev_l, emg_l, hdg_l = ls_np, np.concatenate(e_all), np.concatenate(h_all)
            y_sev, y_emg = np.concatenate(ys), np.concatenate(ye).astype(int)
    model.eval()
    stack = np.stack(p_passes, axis=0)
    mean_p = stack.mean(axis=0)
    ent = -(mean_p * np.log(np.clip(mean_p, 1e-8, 1.0))).sum(axis=1)
    std_max = stack.std(axis=0).max(axis=1) if mc_passes > 1 else np.zeros(len(mean_p))
    emg_p = 1.0 / (1.0 + np.exp(-np.clip(emg_l, -20, 20)))
    hdg_p = 1.0 / (1.0 + np.exp(-np.clip(hdg_l, -20, 20)))
    return sev_l, mean_p, ent, std_max, emg_p, hdg_p, y_sev, y_emg

def summarize(probs, ent, std_max, emg_p, hdg_p, y_sev, y_emg, high_th, defer_th):
    raw = probs.argmax(1)
    safe = np.where(probs[:, 3] > high_th, 3, raw)
    high_m = y_sev == 3
    rec = recall_score(y_sev, raw, labels=[0, 1, 2, 3], average=None, zero_division=0)
    brier = float(np.mean(np.sum((probs - np.eye(4)[y_sev]) ** 2, axis=1)))
    return {
        "acc": round(float(accuracy_score(y_sev, raw)), 4),
        "macro_f1": round(float(f1_score(y_sev, raw, average="macro")), 4),
        "safe_macro_f1": round(float(f1_score(y_sev, safe, average="macro")), 4),
        "emg_f1": round(float(f1_score(y_emg, (emg_p >= 0.5).astype(int), zero_division=0)), 4),
        "high_recall_raw": round(float(rec[3]), 4),
        "high_recall_safe": round(float((safe[high_m] == 3).mean()) if high_m.any() else 0.0, 4),
        "high_undertriage_raw": int((high_m & (raw < 3)).sum()),
        "high_undertriage_safe": int((high_m & (safe < 3)).sum()),
        "ece": round(ece_score(probs, y_sev), 4),
        "brier": round(brier, 4),
        "mean_entropy": round(float(ent.mean()), 4),
        "mean_mc_std": round(float(std_max.mean()), 4),
        "mean_type1_hedge": round(float(hdg_p.mean()), 4),
        "defer_rate": round(float((probs.max(1) < defer_th).mean()), 4),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/muril-base-cased")
    ap.add_argument("--data_dir", default="Dataset/processed")
    ap.add_argument("--train_file", default="en_train.csv")
    ap.add_argument("--val_file", default="")
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--out_dir", default="models/muril_eucsa")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--emg_w", type=float, default=0.3)
    ap.add_argument("--hedge_w", type=float, default=0.3)
    ap.add_argument("--mc_passes", type=int, default=8)
    ap.add_argument("--high_thresh", type=float, default=0.30)
    ap.add_argument("--defer_thresh", type=float, default=0.65)
    ap.add_argument("--freeze_emb", action="store_true")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--no_class_weights", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    print(f"Device: {dev} | AMP: {use_amp} | Model: {args.model} | train={args.train_file} | init={args.init_ckpt or 'none'}")

    tr_full = pd.read_csv(os.path.join(args.data_dir, args.train_file), keep_default_na=False)
    if args.val_file:
        tr_df = tr_full
        va_df = pd.read_csv(os.path.join(args.data_dir, args.val_file), keep_default_na=False)
    else:
        tr_df, va_df = train_test_split(tr_full, test_size=0.10, stratify=tr_full["danger_level"], random_state=args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    tr_ds, va_ds = CrisisDS(tr_df, tok, args.max_len), CrisisDS(va_df, tok, args.max_len)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=use_amp)
    va_dl = DataLoader(va_ds, batch_size=args.batch * 2, shuffle=False, num_workers=2, pin_memory=use_amp)

    model = EucsaEncoder(args.model, freeze_emb=args.freeze_emb, grad_ckpt=args.grad_ckpt).to(dev)
    if args.init_ckpt:
        model.load_state_dict(torch.load(args.init_ckpt, map_location=dev, weights_only=True))
        print(f"Loaded Stage-1 weights from {args.init_ckpt}")

    cnts = np.bincount(tr_ds.sev, minlength=4).astype(float)
    w_sev = None if args.no_class_weights else torch.tensor(len(tr_ds) / (4.0 * cnts), dtype=torch.float, device=dev)
    pos_h = max(sum(tr_ds.hdg), 1.0)
    w_hdg = torch.tensor([np.sqrt((len(tr_ds) - pos_h) / pos_h)], dtype=torch.float, device=dev)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(tr_dl) / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_f1, ckpt = -1.0, os.path.join(args.out_dir, "model.pt")

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for step, b in enumerate(tqdm(tr_dl, desc=f"Epoch {ep}/{args.epochs}"), 1):
            ids, mask = b["input_ids"].to(dev), b["attention_mask"].to(dev)
            ys, ye, yh = b["sev"].to(dev), b["emg"].to(dev), b["hdg"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                ls, le, lh = model(ids, mask)
                loss = F.cross_entropy(ls, ys, weight=w_sev)
                if args.emg_w > 0:
                    loss = loss + args.emg_w * F.binary_cross_entropy_with_logits(le, ye)
                if args.hedge_w > 0:
                    loss = loss + args.hedge_w * F.binary_cross_entropy_with_logits(lh, yh, pos_weight=w_hdg)
            loss_sum += loss.item()
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(tr_dl):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        _, vp, _, _, _, _, vy, _ = predict(model, va_dl, dev, temp=1.0, mc_passes=1, use_amp=use_amp)
        vf1 = f1_score(vy, vp.argmax(1), average="macro")
        print(f"Epoch {ep} | loss={loss_sum/len(tr_dl):.4f} | val_macro_f1={vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    v_logits, _, _, _, _, _, vy, _ = predict(model, va_dl, dev, temp=1.0, mc_passes=1, use_amp=use_amp)
    temp = fit_temp(v_logits, vy)
    print(f"Calibrated Temperature T = {temp:.4f}", flush=True)

    results, en_f1 = {}, None
    test_map = {"en": "en_test_500.csv", "hi": "hi_test_500.csv", "ta": "ta_test_500.csv"}
    for lang, fname in test_map.items():
        path = os.path.join(args.data_dir, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, keep_default_na=False)
        dl = DataLoader(CrisisDS(df, tok, args.max_len), batch_size=args.batch * 2, shuffle=False)
        _, probs, ent, std_max, emg_p, hdg_p, y_sev, y_emg = predict(
            model, dl, dev, temp=temp, mc_passes=args.mc_passes, use_amp=use_amp
        )
        m = summarize(probs, ent, std_max, emg_p, hdg_p, y_sev, y_emg, args.high_thresh, args.defer_thresh)
        if lang == "en":
            en_f1 = m["macro_f1"]
        m["delta_f1_vs_en"] = round(m["macro_f1"] - en_f1, 4) if en_f1 is not None else 0.0
        results[lang] = m
        print(f"[{lang}] F1={m['macro_f1']:.4f} (d={m['delta_f1_vs_en']:+.4f}) | Acc={m['acc']:.4f} | EmgF1={m['emg_f1']:.4f} | SafeHighRec={m['high_recall_safe']:.4f} | UT={m['high_undertriage_raw']}->{m['high_undertriage_safe']} | ECE={m['ece']:.4f} | Defer={m['defer_rate']:.3f}", flush=True)
        out_df = df.copy()
        out_df["pred_raw"] = [LABELS[i] for i in probs.argmax(1)]
        out_df["pred_safe"] = [LABELS[i] for i in np.where(probs[:, 3] > args.high_thresh, 3, probs.argmax(1))]
        out_df["p_high"] = probs[:, 3].round(4)
        out_df["p_emergency"] = emg_p.round(4)
        out_df["type1_hedge"] = hdg_p.round(4)
        out_df["type2_entropy"] = ent.round(4)
        out_df["type2_mc_std"] = std_max.round(4)
        out_df["deferred"] = (probs.max(1) < args.defer_thresh).astype(int)
        out_df.to_csv(os.path.join(args.out_dir, f"preds_{lang}.csv"), index=False)

    tok.save_pretrained(args.out_dir)
    cfg = {
        "model_name": args.model,
        "labels": LABELS,
        "languages": list(results.keys()),
        "train_file": args.train_file,
        "val_file": args.val_file or "90/10_split",
        "init_ckpt": args.init_ckpt or None,
        "max_len": args.max_len,
        "temperature": round(temp, 5),
        "mc_passes": args.mc_passes,
        "high_thresh": args.high_thresh,
        "defer_thresh": args.defer_thresh,
        "freeze_emb": args.freeze_emb,
        "val_best_macro_f1": round(float(best_f1), 4),
        "class_weights": None if w_sev is None else [round(float(x), 4) for x in w_sev.cpu().tolist()],
        "hedge_pos_weight": round(float(w_hdg.item()), 4),
        "results": results,
    }
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved -> {args.out_dir}", flush=True)

if __name__ == "__main__":
    main()