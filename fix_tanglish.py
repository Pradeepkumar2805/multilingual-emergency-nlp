import os, re
import pandas as pd

OUT_DIR = "/media/pradeep/HDD/COLLEGE/sem 6/NLP project/Dataset/processed"
ta = pd.read_csv(os.path.join(OUT_DIR, "ta_test_500.csv"), keep_default_na=False)

VOWELS = {
    'அ':'a','ஆ':'aa','இ':'i','ஈ':'ee','உ':'u','ஊ':'oo',
    'எ':'e','ஏ':'ae','ஐ':'ai','ஒ':'o','ஓ':'oo','ஔ':'au'
}
CONSONANTS = {
    'க':'k','ங':'ng','ச':'s','ஞ':'nj','ட':'t','ண':'n',
    'த':'th','ந':'n','ன':'n','ப':'p','ம':'m','ய':'y',
    'ர':'r','ற':'r','ல':'l','ள':'l','ழ':'zh','வ':'v',
    'ஜ':'j','ஷ':'sh','ஸ':'s','ஹ':'h','ஃ':'h'
}
MATRAS = {
    'ா':'aa','ி':'i','ீ':'ee','ு':'u','ூ':'oo',
    'ெ':'e','ே':'ae','ை':'ai','ொ':'o','ோ':'oo','ௌ':'au','்':''
}

def tamil_to_tanglish(text):
    out, chars, i = [], list(str(text)), 0
    while i < len(chars):
        c = chars[i]
        if c in CONSONANTS:
            if i + 1 < len(chars) and chars[i + 1] in MATRAS:
                out.append(CONSONANTS[c] + MATRAS[chars[i + 1]])
                i += 2
            else:
                out.append(CONSONANTS[c] + 'a')
                i += 1
        elif c in VOWELS:
            out.append(VOWELS[c])
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)

tg = ta.copy()
tg["text"] = ta["text"].apply(tamil_to_tanglish)
tg.to_csv(os.path.join(OUT_DIR, "tanglish_test_500.csv"), index=False)

rem = tg["text"].str.contains(r"[\u0B80-\u0BFF]", na=False).sum()
print(f"Done. Remaining Tamil chars: {rem}/500")
print("Sample:", tg["text"].iloc[0])