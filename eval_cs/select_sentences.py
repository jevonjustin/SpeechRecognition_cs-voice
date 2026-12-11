"""Pilih 54 kalimat (2 per intent x 27 intent) dari splits/test.csv untuk evaluasi suara laptop.

Deterministik: seed 42. Jalankan dari root repo:
    .venv/Scripts/python.exe eval_cs/select_sentences.py

Kriteria:
- tanpa placeholder {{...}} di kolom instruction
- panjang instruction 5-16 kata (split spasi)
- tanpa flag "Z" (di dataset Bitext huruf Z menandai baris dengan typo/kesalahan ejaan;
  makna ini dari dokumentasi Bitext, tidak terukur di repo)
- tanpa token chat-speak (u, ur, ya, pls, ...) yang dibaca lain dari tulisannya,
  termasuk "u" yang menempel ke kata berikutnya (uhelp, uaccept)
- tanpa angka (nomor invoice dsb. sulit dibaca seragam dan dinormalisasi untuk WER)
- tanpa kata langka: setiap kata harus muncul >= MIN_TRAIN_FREQ kali di instruction
  splits/train.csv (heuristik typo); kandidat yang gagal hanya dipakai bila kandidat bersih < 2
  dan ditandai kolom review
- text_norm unik dalam pilihan

Beberapa intent (track_order, cancel_order, change_order) hampir selalu memuat {{Order Number}},
sehingga kandidat ketat < 2. Maka tiap baris diberi tier, dan per intent diambil 2 baris dengan
tier terkecil (dalam satu tier urutan acak seed 42):
  1 = lolos semua kriteria
  2 = lolos filter, tetapi ada angka / chat-speak / kata langka
  3 = tanpa placeholder, tanpa Z, panjang 4-16 kata (batas bawah dilonggarkan 1)
  4 = tanpa placeholder, panjang 5-16, flag Z diizinkan
  5 = tanpa placeholder saja
Tier >= 2 ditandai di kolom review untuk ditinjau manual.

Revisi (tahap 2, setelah pemilihan di atas; semua deterministik seed 42):
- cs01 (cancel_order) dan cs51 (track_order) diganti kalimat test ber-{{Order Number}} yang
  placeholder-nya diisi ORDER_NUMBER (48213); setelah diisi harus lolos kriteria tier 1 selain
  angka, tanpa placeholder lain, tanpa kata kasar. text_norm tetap nilai asli dataset
  (placeholder di sana sudah menjadi "order number").
- cs35 (newsletter_subscription, kata kasar) diganti kalimat newsletter_subscription tier 1 lain
  tanpa kata kasar.
- kolom group: "contains_number" bila instruction memuat angka, selain itu "standard".
- kolom reference_text: kalimat persis seperti diucapkan (referensi WER): spasi dirapikan,
  chat-speak ditulis sebagai kata yang diucapkan (u -> you, dont -> don't, uhelp -> you help).
- konvensi angka (keputusan user, opsi A): pada group contains_number, reference_text memakai
  angka tanpa "#" ("invoice #12588" -> "invoice 12588"); read_hint = "baca angka per digit: ..."
  dengan ejaan tiap digit (12588 -> "one two five eight eight").
"""

import re
from collections import Counter
from pathlib import Path

import pandas as pd

SEED = 42
PER_INTENT = 2
MIN_WORDS, MAX_WORDS = 5, 16
MIN_TRAIN_FREQ = 3
CHAT_TOKENS = {
    "u", "ur", "ya", "pls", "plz", "thx", "ty", "im", "dont", "cant", "wont", "wanna",
    "gonna", "gotta", "r", "y", "k", "ok", "okay", "lemme", "gimme", "donot", "cud", "wud",
}

PROFANITY = {
    "goddamn", "goddam", "damn", "damned", "bloody", "fuck", "fucking", "fucked", "shit",
    "shitty", "crap", "crappy", "hell", "freaking", "frigging", "effing", "bitch", "ass",
}
ORDER_NUMBER = "48213"
REPLACE_WITH_ORDER = {"cs01": "cancel_order", "cs51": "track_order"}
REPLACE_CLEAN = {"cs35": "newsletter_subscription"}
DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SPOKEN_MAP = {
    "u": "you", "ur": "your", "ya": "you", "dont": "don't", "cant": "can't", "wont": "won't",
    "im": "I'm", "donot": "do not", "pls": "please", "plz": "please", "thx": "thanks",
    "wanna": "want to", "gonna": "going to", "gotta": "got to", "lemme": "let me",
    "gimme": "give me", "cud": "could", "wud": "would",
}

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_cs" / "sentences.csv"


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z']+", s.lower())


def spoken_text(s: str, freq_ok: set[str]) -> str:
    """Teks seperti diucapkan: spasi dirapikan, chat-speak -> kata yang diucapkan."""

    def fix(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if lw in SPOKEN_MAP:
            return SPOKEN_MAP[lw]
        if lw.startswith("u") and len(lw) > 4 and lw[1:] in freq_ok:
            return "you " + w[1:]
        return w

    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"[A-Za-z']+", fix, s)


def spell_digits(num: str) -> str:
    return " ".join(DIGIT_WORDS[int(d)] for d in num)


def read_hint(ref: str) -> str:
    nums = re.findall(r"\d+", ref)
    return "baca angka per digit: " + "; ".join(spell_digits(n) for n in nums)


def main() -> None:
    test = pd.read_csv(ROOT / "splits" / "test.csv")
    train = pd.read_csv(ROOT / "splits" / "train.csv")
    freq = Counter(t for s in train["instruction"] for t in tokens(s))
    # kata "wajar": sering muncul di train (>= 20); dipakai untuk mendeteksi "u"+kata (uhelp)
    freq_ok = {t for t, c in freq.items() if c >= 20}

    test = test.reset_index().rename(columns={"index": "row"})
    full = test.copy()
    test = test[~test["instruction"].str.contains(r"\{\{|\}\}", regex=True)].copy()
    n_words = test["instruction"].str.split().str.len()
    has_z = test["flags"].str.contains("Z")

    def review_reason(s: str) -> str:
        toks = tokens(s)
        chat = sorted({t for t in toks if t in CHAT_TOKENS})
        rare = sorted({t for t in toks if freq[t] < MIN_TRAIN_FREQ})
        fused = sorted({t for t in toks if t.startswith("u") and len(t) > 4
                        and t[1:] in freq_ok})
        parts = []
        if re.search(r"\d", s):
            parts.append("memuat angka")
        if fused:
            parts.append("u menempel: " + ",".join(fused))
        if chat:
            parts.append("chat-speak: " + ",".join(chat))
        if rare:
            parts.append("kata langka di train: " + ",".join(rare))
        return "; ".join(parts)

    test["review"] = test["instruction"].map(review_reason)
    in_len = n_words.between(MIN_WORDS, MAX_WORDS)
    strict = in_len & ~has_z
    test["tier"] = 5
    test.loc[in_len, "tier"] = 4
    test.loc[n_words.between(MIN_WORDS - 1, MAX_WORDS) & ~has_z, "tier"] = 3
    test.loc[strict, "tier"] = 2
    test.loc[strict & (test["review"] == ""), "tier"] = 1
    tier_note = {
        3: "panjang di bawah 5 kata",
        4: "flag Z (typo menurut Bitext)",
        5: "di luar kriteria panjang/typo",
    }
    test = test.sort_values(["intent", "row"]).drop_duplicates("text_norm")
    base = test

    picks = []
    for _intent, grp in test.groupby("intent", sort=True):
        shuffled = grp.sample(frac=1, random_state=SEED)
        picks.append(shuffled.sort_values("tier", kind="stable").head(PER_INTENT))
    sel = pd.concat(picks).sort_values(["intent", "row"]).reset_index(drop=True)
    sel["review"] = [
        "; ".join(x for x in (tier_note.get(t, ""), r) if x)
        for t, r in zip(sel["tier"], sel["review"])
    ]

    sel["id"] = [f"cs{i + 1:02d}" for i in range(len(sel))]
    sel = sel[["id", "intent", "instruction", "text_norm", "row", "flags", "tier", "review"]]
    sel = sel.rename(columns={"row": "test_row"})

    # ---- tahap 2: revisi ----
    sel = sel.set_index("id")

    def has_prof(t: str) -> bool:
        return bool(set(tokens(t)) & PROFANITY)

    used_norm = set(sel["text_norm"])

    def pick(cands: pd.DataFrame) -> pd.Series:
        cands = cands[~cands["text_norm"].isin(used_norm)].sort_values("row")
        return cands.sample(n=1, random_state=SEED).iloc[0]

    for cid, intent in REPLACE_WITH_ORDER.items():
        c = full[(full["intent"] == intent)
                 & full["instruction"].str.contains("{{Order Number}}", regex=False)].copy()
        c["filled"] = c["instruction"].str.replace("{{Order Number}}", ORDER_NUMBER, regex=False)
        nw = c["filled"].str.split().str.len()
        ok = (~c["filled"].str.contains(r"\{\{|\}\}", regex=True)
              & nw.between(MIN_WORDS, MAX_WORDS)
              & ~c["flags"].str.contains("Z")
              & (c["filled"].map(review_reason) == "memuat angka")
              & ~c["filled"].map(has_prof))
        r = pick(c[ok])
        old_row = sel.loc[cid, "test_row"]
        sel.loc[cid, ["instruction", "text_norm", "test_row", "flags", "tier"]] = [
            r["filled"], r["text_norm"], r["row"], r["flags"], 2]
        sel.loc[cid, "review"] = (
            f"pengganti test_row {old_row}: kalimat ber-{{{{Order Number}}}} diisi {ORDER_NUMBER} "
            f"(seed {SEED}, {int(ok.sum())} kandidat); text_norm asli dataset")
        used_norm.add(r["text_norm"])

    for cid, intent in REPLACE_CLEAN.items():
        c = test[(test["intent"] == intent) & (test["tier"] == 1)]
        c = c[~c["instruction"].map(has_prof)]
        r = pick(c)
        old_row = sel.loc[cid, "test_row"]
        sel.loc[cid, ["instruction", "text_norm", "test_row", "flags", "tier"]] = [
            r["instruction"], r["text_norm"], r["row"], r["flags"], 1]
        sel.loc[cid, "review"] = (
            f"pengganti test_row {old_row} (kata kasar): tier 1 tanpa kata kasar "
            f"(seed {SEED}, {len(c)} kandidat)")
        used_norm.add(r["text_norm"])

    sel = sel.reset_index()
    num = sel["instruction"].str.contains(r"\d", regex=True)
    sel["group"] = num.map({True: "contains_number", False: "standard"})
    sel["reference_text"] = [spoken_text(t, freq_ok) for t in sel["instruction"]]
    sel.loc[num, "reference_text"] = [re.sub(r"#\s*(?=\d)", "", t)
                                      for t in sel.loc[num, "reference_text"]]
    sel["read_hint"] = ""
    sel.loc[num, "read_hint"] = [read_hint(t) for t in sel.loc[num, "reference_text"]]
    sel.loc[num, "review"] = [
        "; ".join(x for x in (r, "konvensi angka A: angka tanpa '#', dibaca per digit") if x)
        for r in sel.loc[num, "review"]]
    sel = sel[["id", "intent", "group", "instruction", "reference_text", "read_hint", "text_norm",
               "test_row", "flags", "tier", "review"]]
    sel.to_csv(OUT, index=False, encoding="utf-8")
    prof_left = sel[sel["reference_text"].map(has_prof)]

    print(f"kandidat tanpa placeholder (unik text_norm): {len(base)}; "
          f"tier 1: {(base['tier'] == 1).sum()}; intent: {base['intent'].nunique()}; dipilih: {len(sel)}")
    print("tier terpilih:", sel["tier"].value_counts().sort_index().to_dict())
    print(f"ditandai review: {(sel['review'] != '').sum()}")
    print("group:", sel["group"].value_counts().to_dict())
    print(f"sisa kata kasar di reference_text: {prof_left['id'].tolist()}")
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None, "display.width", 250):
        diff = sel[sel["reference_text"] != sel["instruction"]]
        print(f"\nreference_text != instruction: {len(diff)} baris")
        for r in diff.itertuples():
            print(f"  {r.id}  instruction   : {r.instruction!r}")
            print(f"        reference_text: {r.reference_text!r}")
        print("\nReview:")
        print(sel.loc[sel["review"] != "", ["id", "review"]].to_string(index=False))
        print("\nDaftar akhir:")
        print(sel[["id", "intent", "group", "reference_text"]].to_string(index=False))
        print("\nread_hint:")
        print(sel.loc[num, ["id", "reference_text", "read_hint"]].to_string(index=False))


if __name__ == "__main__":
    main()
