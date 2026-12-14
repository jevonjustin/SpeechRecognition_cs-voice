"""Balasan template (Tahap B): validasi app/replies.json, deteksi input kosong, ambang confidence, echo nomor.

Modul ini murni (tanpa torch): klasifikasi dikerjakan app.intent.IntentClassifier dan diteruskan sebagai fungsi,
sehingga logika balasan bisa diuji unit tanpa model.

Alur satu giliran (build_reply):
  teks final -> text_norm (eval_cs/common.text_norm, normalisasi yang sama dengan evaluasi intent)
    kosong                               -> fallback empty_input (tidak diklasifikasi)
    <= 6 kata yang tersusun dari frasa smalltalk (greeting/thanks/goodbye) di replies.json, juga setelah salah dengar
    umum dikoreksi ("thats all tanks")
                                         -> smalltalk.<jenis>, intent "smalltalk_<jenis>" (aturan, BUKAN prediksi RoBERTa)
    satu kata tak bermakna               -> fallback empty_input (tidak diklasifikasi)
    classify(text_norm) gagal (exception) -> fallback error
    confidence < ambang                   -> fallback low_confidence
    selain itu                            -> intents[<intent>].reply, atau reply_with_number bila --echo-number
                                             aktif, template punya versi {number}, dan teks final memuat nomor
"""
from __future__ import annotations

import difflib
import json
import random
import re
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLIES_JSON = Path(__file__).resolve().parent / "replies.json"
LABEL_MAPPING = ROOT / "artifacts" / "roberta-base-gpu" / "label_mapping.json"  # = eval_cs/common.LABEL_MAPPING

sys.path.insert(0, str(ROOT / "eval_cs"))
from common import text_norm

from .itn import NUMBER_MIN_DIGITS, is_number_length

FALLBACKS = ("low_confidence", "empty_input", "error")
SMALLTALK = ("greeting", "how_are_you", "thanks", "goodbye")
SMALLTALK_MAX_WORDS = 4          # panjang maksimal SATU frasa di replies.json
SMALLTALK_COMBO_MAX_WORDS = 6    # giliran boleh berupa gabungan frasa, total maksimal 6 kata
SMALLTALK_PRIORITY = ("goodbye", "thanks", "how_are_you", "greeting")  # ada goodbye -> goodbye; ada thanks -> thanks
INTENT_MAX_WORDS = 60  # template intent: jawaban FAQ singkat (kalimat atau langkah "- ")
# Satu kata yang dianggap tidak bermakna (setelah text_norm): pengisi/backchannel dan halusinasi Whisper yang umum
# pada hening ("you"). Selain daftar ini: kata < 3 huruf atau hanya angka. Kata tunggal lain (mis. "refund",
# "hello") tetap diklasifikasi dan bisa jatuh ke low_confidence.
FILLER_WORDS = frozenset({"uh", "uhh", "um", "umm", "hmm", "hm", "mm", "mhm", "mmm", "ah", "ahh", "er", "erm",
                          "eh", "oh", "huh", "you"})
# Kata pembuka yang diabaikan di AWAL giliran sebelum mencocokkan smalltalk: "mm hi how are you", "alright how are you",
# "no thank you" (jawaban untuk "anything else?")
SMALLTALK_LEAD_FILLERS = frozenset({"uh", "uhh", "um", "umm", "hmm", "hm", "mm", "mmm", "ah", "ahh", "er", "erm", "eh",
                                    "oh", "well", "so", "alright", "okay", "ok", "no", "nope"})
# Salah dengar ASR untuk kata basa-basi ("that's all, thanks" -> "thats all tanks/things/pangs"). Hanya dipakai saat
# mencocokkan smalltalk (seluruh giliran harus tersusun dari frasa smalltalk), jadi tidak mengubah kalimat lain.
SMALLTALK_SOUNDALIKE = {"tanks": "thanks", "thanx": "thanks", "thx": "thanks", "things": "thanks", "pangs": "thanks",
                        "thinks": "thanks", "thang": "thank", "bai": "bye", "by": "bye"}
SMALLTALK_FUZZY_CUTOFF = 0.8  # kata lain yang mirip kata smalltalk ("hallo" ~ "hello", "thenks" ~ "thanks")
# Deretan digit yang boleh dipisah spasi, koma, atau tanda hubung: "48213", "4 8 2 1 3", "1, 2, 5", "48-213".
_NUMBER_RUN = re.compile(r"\d(?:[ \t,\-]*\d)*")


class ReplyConfigError(ValueError):
    """replies.json tidak lengkap / tidak valid; aplikasi menolak start."""


def load_labels(path: Path = LABEL_MAPPING) -> list[str]:
    lm = json.loads(Path(path).read_text(encoding="utf-8"))
    return [lm["id2label"][k] for k in sorted(lm["id2label"], key=int)]


def _fields(tpl: str, where: str) -> set[str]:
    try:
        return {f for _lit, f, _spec, _conv in string.Formatter().parse(tpl) if f is not None}
    except ValueError as e:
        raise ReplyConfigError(f"{where}: format template rusak ({e}): {tpl!r}") from e


class ReplyBook:
    """Isi replies.json yang sudah divalidasi terhadap daftar intent model."""

    def __init__(self, data: dict, labels: list[str], source: str = "replies.json"):
        self.source = source
        self.labels = list(labels)
        problems = self._validate(data, self.labels)
        if problems:
            raise ReplyConfigError(f"{source} tidak valid ({len(problems)} masalah):\n  - " + "\n  - ".join(problems))
        self.intents: dict[str, dict] = data["intents"]
        self.fallbacks: dict[str, dict] = data["fallbacks"]
        self.smalltalk: dict[str, dict] = data["smalltalk"]
        self.number_intents = sorted(k for k, v in self.intents.items() if "reply_with_number" in v)
        # frasa (sudah text_norm) -> jenis smalltalk
        self.smalltalk_phrases = {text_norm(ph): kind for kind in SMALLTALK for ph in self.smalltalk[kind]["phrases"]}
        self.smalltalk_vocab = sorted({w for ph in self.smalltalk_phrases for w in ph.split()})

    def smalltalk_segments(self, tn: str) -> list[tuple[str, str]] | None:
        """Pecah text_norm SELURUHNYA menjadi frasa smalltalk (segmen sesedikit mungkin; seri -> pecahan pertama
        dari kiri dengan frasa terpanjang). None bila > 6 kata atau ada bagian yang bukan frasa di daftar."""
        w = tn.split()
        if not w or len(w) > SMALLTALK_COMBO_MAX_WORDS:
            return None
        best: list[list[tuple[str, str]] | None] = [None] * (len(w) + 1)
        best[0] = []
        for i in range(len(w)):
            if best[i] is None:
                continue
            for j in range(min(len(w), i + SMALLTALK_MAX_WORDS), i, -1):
                ph = " ".join(w[i:j])
                kind = self.smalltalk_phrases.get(ph)
                if kind is not None and (best[j] is None or len(best[i]) + 1 < len(best[j])):
                    best[j] = best[i] + [(ph, kind)]
        return best[len(w)]

    def smalltalk_word(self, w: str) -> str:
        """Kata dari ASR -> kata smalltalk terdekat bila salah dengar umum atau sangat mirip, selain itu apa adanya."""
        if w in SMALLTALK_SOUNDALIKE:
            return SMALLTALK_SOUNDALIKE[w]
        if len(w) < 4 or w in self.smalltalk_vocab:
            return w
        near = difflib.get_close_matches(w, self.smalltalk_vocab, n=1, cutoff=SMALLTALK_FUZZY_CUTOFF)
        return near[0] if near else w

    def match_smalltalk(self, tn: str) -> str | None:
        """Jenis smalltalk bila seluruh text_norm (<= 6 kata) tersusun dari frasa di daftar, selain itu None. Kata
        yang salah dengar ("thats all tanks") dicocokkan ke kata smalltalk terdekat dulu. Gabungan: ada frasa goodbye
        -> goodbye; ada thanks (tanpa goodbye) -> thanks; selain itu greeting."""
        w = tn.split()
        while w and w[0] in SMALLTALK_LEAD_FILLERS and len(w) > 1:
            w = w[1:]
        segs = self.smalltalk_segments(" ".join(w))
        if not segs and len(w) <= SMALLTALK_COMBO_MAX_WORDS:
            segs = self.smalltalk_segments(" ".join(self.smalltalk_word(x) for x in w))
        if not segs:
            return None
        kinds = {k for _ph, k in segs}
        return next(k for k in SMALLTALK_PRIORITY if k in kinds)

    @classmethod
    def load(cls, path: Path = REPLIES_JSON, labels: list[str] | None = None) -> ReplyBook:
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise ReplyConfigError(f"file template tidak ada: {path}") from e
        except json.JSONDecodeError as e:
            raise ReplyConfigError(f"{path} bukan JSON valid: {e}") from e
        return cls(data, labels if labels is not None else load_labels(), source=str(path))

    @staticmethod
    def _validate(data, labels: list[str]) -> list[str]:
        p: list[str] = []
        if not isinstance(data, dict):
            return ["isi file harus objek JSON"]
        intents, fallbacks, smalltalk = data.get("intents"), data.get("fallbacks"), data.get("smalltalk")
        if not isinstance(intents, dict):
            p.append("kunci 'intents' (objek) tidak ada")
            intents = {}
        if not isinstance(fallbacks, dict):
            p.append("kunci 'fallbacks' (objek) tidak ada")
            fallbacks = {}
        missing = [x for x in labels if x not in intents]
        unknown = sorted(set(intents) - set(labels))
        if missing:
            p.append(f"{len(missing)} dari {len(labels)} intent tanpa template: {', '.join(missing)}")
        if unknown:
            p.append(f"intent tidak dikenal model (cek ejaan): {', '.join(unknown)}")
        for name in FALLBACKS:
            if name not in fallbacks:
                p.append(f"fallback '{name}' tidak ada")
        for name in sorted(set(fallbacks) - set(FALLBACKS)):
            p.append(f"fallback tidak dikenal: {name}")
        if not isinstance(smalltalk, dict):
            p.append("kunci 'smalltalk' (objek) tidak ada")
            smalltalk = {}
        for name in SMALLTALK:
            if name not in smalltalk:
                p.append(f"smalltalk '{name}' tidak ada")
        for name in sorted(set(smalltalk) - set(SMALLTALK)):
            p.append(f"smalltalk tidak dikenal: {name} (boleh: {', '.join(SMALLTALK)})")

        def check(where: str, entry, allow_number: bool, intent: bool = False, phrases: bool = False):
            if not isinstance(entry, dict):
                p.append(f"{where}: harus objek dengan kunci 'reply'")
                return
            allowed = {"reply", "reply_with_number"} if allow_number else {"reply"}
            if phrases:
                allowed = allowed | {"phrases", "variants"}
                var = entry.get("variants", [])
                if not isinstance(var, list) or not all(isinstance(v, str) and v.strip() for v in var):
                    p.append(f"{where}.variants: harus daftar teks tidak kosong")
            for k in sorted(set(entry) - allowed):
                p.append(f"{where}: kunci tidak dikenal '{k}' (boleh: {', '.join(sorted(allowed))})")
            for k in sorted((allowed - {"phrases", "variants"}) & set(entry)):
                tpl = entry[k]
                if not isinstance(tpl, str) or not tpl.strip():
                    p.append(f"{where}.{k}: harus teks tidak kosong")
                    continue
                try:
                    f = _fields(tpl, f"{where}.{k}")
                except ReplyConfigError as e:
                    p.append(str(e))
                    continue
                want = {"number"} if k == "reply_with_number" else set()
                if f != want:
                    p.append(f"{where}.{k}: placeholder {sorted(f)} tidak valid (harus {sorted(want)})")
                if re.search(r"\d", tpl):
                    p.append(f"{where}.{k}: template tidak boleh memuat angka (kebijakan ditulis umum)")
                if intent and "?" in tpl:
                    p.append(f"{where}.{k}: template intent tidak boleh bertanya (tanda tanya); aplikasi tidak "
                             f"melayani percakapan lanjutan")
                if intent and len(tpl.split()) > INTENT_MAX_WORDS:
                    p.append(f"{where}.{k}: {len(tpl.split())} kata, maksimal {INTENT_MAX_WORDS}")
            if "reply" not in entry:
                p.append(f"{where}: kunci 'reply' tidak ada")

        for name in labels:
            if name in intents:
                check(f"intents.{name}", intents[name], allow_number=True, intent=True)
        for name in FALLBACKS:
            if name in fallbacks:
                check(f"fallbacks.{name}", fallbacks[name], allow_number=False)
        seen: dict[str, str] = {}
        for name in SMALLTALK:
            if name not in smalltalk:
                continue
            entry = smalltalk[name]
            check(f"smalltalk.{name}", entry, allow_number=False, phrases=True)
            phs = entry.get("phrases") if isinstance(entry, dict) else None
            if not isinstance(phs, list) or not phs:
                p.append(f"smalltalk.{name}.phrases: harus daftar frasa tidak kosong")
                continue
            for ph in phs:
                tn = text_norm(ph) if isinstance(ph, str) else ""
                if not tn:
                    p.append(f"smalltalk.{name}.phrases: frasa kosong/tidak valid {ph!r}")
                elif len(tn.split()) > SMALLTALK_MAX_WORDS:
                    p.append(f"smalltalk.{name}.phrases: {ph!r} lebih dari {SMALLTALK_MAX_WORDS} kata")
                elif tn in seen:
                    p.append(f"smalltalk.{name}.phrases: {ph!r} duplikat (sudah di smalltalk.{seen[tn]})")
                else:
                    seen[tn] = name
        return p


def is_meaningless(tn: str) -> bool:
    """True bila text_norm kosong atau hanya satu kata tak bermakna (lihat FILLER_WORDS)."""
    words = tn.split()
    if not words:
        return True
    if len(words) > 1:
        return False
    w = words[0]
    return w in FILLER_WORDS or len(w) < 3 or w.isdigit()


def extract_number(text: str, min_digits: int = NUMBER_MIN_DIGITS) -> str | None:
    """Deretan digit terpanjang (pemisah spasi/koma/tanda hubung digabung) dengan min_digits..NUMBER_MAX_DIGITS
    digit, atau None. Deretan yang lebih panjang (Whisper melantur: "satu balasan berisi nomor 160 digit") diabaikan.

    Hanya digit; angka yang ditulis sebagai kata ("two one three") tidak dikenali (aplikasi live mengubahnya ke digit
    lebih dulu di app/itn.py).
    """
    best = None
    for m in _NUMBER_RUN.finditer(text or ""):
        digits = re.sub(r"\D", "", m.group(0))
        if is_number_length(digits, min_digits) and (best is None or len(digits) > len(best)):
            best = digits
    return best


def build_reply(text: str, classify, book: ReplyBook, threshold: float, echo_number: bool = True) -> dict:
    """Balasan untuk satu teks final. classify(text_norm) -> {"intent", "confidence", "top3", "inference_ms", ...}.

    Hasil: reply, template_id, fallback (None | low_confidence | empty_input | error), intent, confidence, top3,
    number, number_echoed, inference_ms (None bila tidak diklasifikasi), classified (True = prediksi RoBERTa),
    smalltalk (None | greeting | thanks | goodbye; intent = "smalltalk_<jenis>", classified False), text_final,
    text_norm.
    """
    tn = text_norm(text or "")
    out = {"text_final": text or "", "text_norm": tn, "intent": None, "confidence": None, "top3": None,
           "fallback": None, "template_id": None, "number": None, "number_echoed": False, "inference_ms": None,
           "classified": False, "smalltalk": None, "threshold": threshold, "echo_number": echo_number,
           "error": None}

    def fb(name: str):
        out["fallback"], out["template_id"] = name, f"fallbacks.{name}"
        out["reply"] = book.fallbacks[name]["reply"]
        return out

    if not tn:
        return fb("empty_input")
    kind = book.match_smalltalk(tn)
    if kind is not None:  # aturan basa-basi SEBELUM classifier; tidak dihitung sebagai prediksi RoBERTa
        out.update(intent=f"smalltalk_{kind}", smalltalk=kind, template_id=f"smalltalk.{kind}",
                   reply=random.choice([book.smalltalk[kind]["reply"], *book.smalltalk[kind].get("variants", [])]))
        return out
    if is_meaningless(tn):
        return fb("empty_input")
    t0 = time.perf_counter()
    try:
        res = classify(tn)
    except Exception as e:  # noqa: BLE001  (model gagal -> balasan error, sesi jalan terus)
        out["error"] = f"{type(e).__name__}: {e}"
        out["inference_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return fb("error")
    out.update(classified=True, intent=res["intent"], confidence=res["confidence"], top3=res["top3"],
               inference_ms=res.get("inference_ms", round((time.perf_counter() - t0) * 1000, 3)))
    for k in ("tokenize_ms", "forward_ms", "n_tokens"):
        if k in res:
            out[k] = res[k]
    if res["confidence"] < threshold:  # sama dengan summarize.intent_threshold: dijawab bila confidence >= ambang
        return fb("low_confidence")
    entry = book.intents[res["intent"]]
    number = extract_number(text) if echo_number else None
    out["number"] = number
    if number is not None and "reply_with_number" in entry:
        out["template_id"] = f"intents.{res['intent']}.reply_with_number"
        out["reply"] = entry["reply_with_number"].format(number=number)
        out["number_echoed"] = True
    else:
        out["template_id"] = f"intents.{res['intent']}.reply"
        out["reply"] = entry["reply"]
    return out
