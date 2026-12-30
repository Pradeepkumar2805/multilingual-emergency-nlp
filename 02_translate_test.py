import os, re, time, requests
import pandas as pd
from tqdm import tqdm
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

OUT_DIR = "/media/pradeep/HDD/COLLEGE/sem 6/NLP project/Dataset/processed"
df = pd.read_csv(os.path.join(OUT_DIR, "en_test_500.csv"))
session = requests.Session()

def translate_text(text, target):
    url = "https://translate.googleapis.com/translate_a/single"
    params = {"client": "gtx", "sl": "en", "tl": target, "dt": "t", "q": str(text)[:450]}
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=15)
            r.raise_for_status()
            return "".join(seg[0] for seg in r.json()[0] if seg[0])
        except Exception as e:
            if attempt == 2:
                print(f"\nFailed ({target}): {e}")
                return str(text)
            time.sleep(1.5 * (attempt + 1))

def batch_translate(texts, target):
    out = []
    for t in tqdm(texts, desc=f"Translating -> {target}"):
        out.append(translate_text(t, target))
        time.sleep(0.1)
    return out

def tamil_to_tanglish(text):
    roman = transliterate(str(text), sanscript.TAMIL, sanscript.OPTITRANS)
    return sanscript.SCHEMES[sanscript.OPTITRANS].to_lay_indian(roman).lower()

hi_df = df.copy()
hi_df["text"] = batch_translate(df["text"], "hi")
hi_df.to_csv(os.path.join(OUT_DIR, "hi_test_500.csv"), index=False)

ta_df = df.copy()
ta_df["text"] = batch_translate(df["text"], "ta")
ta_df.to_csv(os.path.join(OUT_DIR, "ta_test_500.csv"), index=False)

tg_df = ta_df.copy()
tg_df["text"] = ta_df["text"].apply(tamil_to_tanglish)
tg_df.to_csv(os.path.join(OUT_DIR, "tanglish_test_500.csv"), index=False)

hi_ok = hi_df["text"].str.contains(r"[\u0900-\u097F]", na=False).sum()
ta_ok = ta_df["text"].str.contains(r"[\u0B80-\u0BFF]", na=False).sum()
print(f"\nVerified -> Hindi: {hi_ok}/500 | Tamil: {ta_ok}/500")
print("Sample HI:", hi_df["text"].iloc[0])
print("Sample TA:", ta_df["text"].iloc[0])
print("Sample TG:", tg_df["text"].iloc[0])