import argparse, os, re
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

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

@torch.no_grad()
def translate_batch(model, tok, texts, tgt_code, dev, batch=64, max_new=96):
    tok.src_lang = "eng_Latn"
    bos_id = tok.convert_tokens_to_ids(tgt_code)
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            gen = model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=max_new, num_beams=1)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        if (i // batch + 1) % 25 == 0 or i + batch >= len(texts):
            print(f"  {tgt_code}: {min(i + batch, len(texts))}/{len(texts)}", flush=True)
    return out

def build_split(df, model, tok, dev, batch, tag):
    texts = df["text"].tolist()
    hi_txt = translate_batch(model, tok, texts, "hin_Deva", dev, batch)
    ta_txt = translate_batch(model, tok, texts, "tam_Taml", dev, batch)
    parts = []
    for lang, col_txt in [("en", texts), ("hi", hi_txt), ("ta", ta_txt)]:
        p = df[["id", "event", "is_emergency", "danger_level", "is_hedge"]].copy()
        p["text"] = col_txt
        p["lang"] = lang
        parts.append(p[["id", "event", "lang", "text", "is_emergency", "danger_level", "is_hedge"]])
    out = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"[{tag}] rows={len(out)} | langs={out['lang'].value_counts().to_dict()} | classes={out['danger_level'].value_counts().to_dict()}", flush=True)
    return out

def prep(d):
    d = d.copy()
    d["text"] = d["text"].map(clean_text)
    d = d[d["text"].str.len() > 2].copy()
    d["is_hedge"] = d["text"].apply(lambda t: 1 if HEDGE_RE.search(t) else 0)
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Dataset/processed")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--per_class", type=int, default=2000)
    ap.add_argument("--val_per_class", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.data_dir, "en_train.csv"), keep_default_na=False)
    tr_raw, va_raw = train_test_split(df, test_size=0.10, stratify=df["danger_level"], random_state=args.seed)
    tr_full, va_full = prep(tr_raw), prep(va_raw)

    tr_s = pd.concat([g.sample(min(len(g), args.per_class), random_state=args.seed) for _, g in tr_full.groupby("danger_level")], ignore_index=True)
    va_s = pd.concat([g.sample(min(len(g), args.val_per_class), random_state=args.seed) for _, g in va_full.groupby("danger_level")], ignore_index=True)
    print(f"Sampled unique EN -> train={len(tr_s)} | val={len(va_s)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(dev).eval()

    tr_out = build_split(tr_s, model, tok, dev, args.batch, "TRAIN")
    va_out = build_split(va_s, model, tok, dev, args.batch, "VAL")
    tr_path = os.path.join(args.data_dir, "trilingual_train.csv")
    va_path = os.path.join(args.data_dir, "trilingual_val.csv")
    tr_out.to_csv(tr_path, index=False)
    va_out.to_csv(va_path, index=False)
    print(f"Saved -> {tr_path} & {va_path}", flush=True)

if __name__ == "__main__":
    main()