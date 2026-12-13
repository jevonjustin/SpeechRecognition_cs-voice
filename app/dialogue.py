"""Percakapan lanjutan DEMO di atas balasan satu giliran (app.replies.build_reply).

Hanya aplikasi live yang memakai modul ini (engine: satu objek Dialogue per sesi, dimatikan dengan --no-dialogue).
Mode teks (--text-file), functest, dan evaluasi intent tetap memakai build_reply apa adanya, jadi angka evaluasi
tidak berubah. Semua teks ada di bagian "dialogue" replies.json (divalidasi DialogueBook).

Intent pesanan melewati langkah yang sama (Dialogue.pending["step"] = langkah yang sedang ditunggu):

  number    Kiko menanyakan nomor pesanan (ask_number). Tanpa nomor (termasuk permintaan yang sama
            diulang) dan bukan permintaan baru -> tanya ulang max_retries kali, lalu jawaban umum intent.
  readback  nomor dibacakan ulang per digit ("I heard five eight two zero one, is that right?"): menangkap salah
            dengar ASR sebelum nomor dipakai. no -> tanya nomor lagi.
  verify    bukti pemilik: empat digit terakhir nomor HP, DIKETIK di kotak input (tidak diucapkan, supaya tidak
            terdengar orang di sekitar; DEMO: satu nilai tetap di replies.json). Salah max_tries kali -> agen.
            Nomor yang sudah terverifikasi tidak ditanya ulang dalam sesi yang sama.
  address   aksi dengan ask_address (ganti alamat): alamat baru diketik, lalu masuk ke konfirmasi. Alamat yang
            sudah diucapkan di permintaan ("change the address to ...") disimpan dulu dan baru ditanyakan setelah
            verifikasi + cek status (confirm_heard, kotak ketik sudah terisi); no -> alamat diketik (heard_wrong).
  confirm   aksi yang mengubah pesanan (order_actions): status dicek dulu (tidak boleh -> penjelasan + alternatif),
            lalu Kiko meringkas dan meminta yes/no. Hanya yes yang menjalankan; no atau tetap tidak jelas -> tidak
            ada yang berubah.

Kode HP cukup benar SEKALI per sesi (pemilik akun terverifikasi); nomor pesanan baru tetap dibaca ulang. Pesanan
terakhir yang dibahas (current) dipakai untuk permintaan lanjutan tanpa nomor ("cancel it" setelah track), kecuali
user menyebut pesanan lain ("another order"). Perubahan yang sudah dikonfirmasi (alamat, cancelled) diingat sesi.

Setelah verifikasi: track_order/delivery_period (order_status) -> status pesanan DEMO + kartu (cancelled ->
cancelled_order); order_actions -> alur konfirmasi, atau tawaran aksi lain (offer, mis. refund sebelum dikirim ->
cancel); send_invoice -> email diketik lalu "terkirim"; intent lain -> template reply_with_number. offer_agent:
jawab dulu lalu tawarkan agen (yes/no atau tombol), juga setelah gagal paham ketiga. clarify: confidence di bawah
ambang -> "Do you want to ...?" (atau dua pilihan, dengan tombol) dari kata kunci cadangan (clarify.keywords) dan/atau
tebakan model, bukan langsung "not sure". Model yakin tapi kalimat memuat kata yang bertentangan (clarify.conflicts,
mis. "change my EMAIL address") -> ditanya dulu juga. Langkah yang menunggu ketikan menandai balasannya dengan input (jenis
kotak: phone, address, order_number); ketikan masuk lewat respond_typed. Nomor pesanan bisa diketik setelah gagal
diucapkan (tanpa baca ulang: angkanya terlihat di layar). contact_human_agent -> simulasi agen. Gagal paham beruntun
(low_confidence/empty_input): ke-2 -> Kiko memberi pilihan topik, ke-3 -> menawarkan agen. goodbye -> sesi berakhir.

Giliran yang intent-nya diambil dari konteks ditandai classified False dan confidence None; hasil build_reply aslinya
disimpan di dialogue.base untuk audit. Pesanan, nomor HP, dan semua aksi adalah DEMO (tidak ada database).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, timedelta
from pathlib import Path

from .replies import (
    NUMBER_MIN_DIGITS,
    ReplyBook,
    ReplyConfigError,
    _fields,
    extract_number,
    text_norm,
)

ORDER_STEPS = ("ordered", "packed", "shipped", "delivered")
DEMO_ITEMS = ("Running shoes", "Wireless earbuds", "Denim jacket", "Coffee grinder", "Hiking backpack", "Desk lamp",
              "Yoga mat", "Water bottle")
DEMO_ADDRESSES = ("Jl. Sudirman No. 21, Jakarta", "Jl. Kemanggisan Raya No. 8, Jakarta Barat",
                  "Jl. Dago No. 45, Bandung", "Jl. Malioboro No. 12, Yogyakarta", "Jl. Darmo No. 30, Surabaya",
                  "Jl. Gatot Subroto No. 5, Medan")
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
# angka yang diucapkan per digit. Homofon "to/too/for/ate" sengaja tidak dihitung ("I want to track ..." != 2).
_DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9"}
_ZERO_LETTERS = ("oh", "o")  # "five eight two oh one": nol hanya bila di tengah deretan digit
_REPEAT_WORDS = {"double": 2, "triple": 3}
# "this one", "the other one": kata ganti, bukan angka satu (hanya di awal deretan)
_ONE_PRONOUN_BEFORE = frozenset({"this", "that", "which", "the", "another", "other", "no", "any", "each", "first",
                                 "second", "last", "new", "right", "wrong", "same", "different"})
# homofon angka yang sering ditulis Whisper ("five eight to one five one"). HANYA dihitung bila diapit angka
# (sudah ada digit sebelumnya DAN token berikutnya angka), jadi "I want to track" tetap bukan angka.
_HOMOPHONES = {"to": "2", "too": "2", "for": "4", "ate": "8"}
# kata pengisi di jawaban nomor ("it's ...", "my order number is ...", "... please"). Jawaban yang hanya berisi
# nomor + kata ini selalu dianggap jawaban: RoBERTa (27 kelas, tanpa kelas "lainnya") sering memberi intent lain
# dengan confidence tinggi untuk deretan angka saja, mis. "five eight two zero one" -> change_order 0.96.
_ANSWER_FILLER = frozenset({"a", "an", "and", "ah", "er", "erm", "hmm", "i", "id", "is", "it", "its", "s", "my",
                            "number", "ok", "okay", "order", "please", "so", "sure", "that", "thats", "the", "think",
                            "uh", "um", "well", "yeah", "yep", "yes"})


def _tokens(text: str) -> list[str]:
    """Token kata/digit huruf kecil; bentuk jamak angka dari ASR ("fives", "sixes") jadi tunggal."""
    toks = re.findall(r"[a-z]+|\d+", (text or "").lower())
    return [t[:-2] if t.endswith("es") and t[:-2] in _DIGIT_WORDS
            else t[:-1] if t.endswith("s") and t[:-1] in _DIGIT_WORDS else t for t in toks]


def spoken_number(text: str, min_digits: int = NUMBER_MIN_DIGITS) -> str | None:
    """Deretan digit terpanjang (>= min_digits) dari kata angka dan/atau digit: "five eight two zero one" ->
    "58201", "double five 3 1" -> "5531". None bila tidak ada."""
    best, run, rep = None, "", 1
    toks = _tokens(text)
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if tok in _HOMOPHONES and run and (nxt.isdigit() or nxt in _DIGIT_WORDS):
            run += _HOMOPHONES[tok]
            rep = 1
            continue
        if tok in _REPEAT_WORDS:
            rep = _REPEAT_WORDS[tok]
            continue
        if tok.isdigit():
            d = tok
        elif tok == "one" and not run and i and toks[i - 1] in _ONE_PRONOUN_BEFORE:
            d = None
        elif tok in _DIGIT_WORDS:
            d = _DIGIT_WORDS[tok]
        elif tok in _ZERO_LETTERS and run:
            d = "0"
        else:
            d = None
        if d is None:
            if len(run) >= min_digits and (best is None or len(run) > len(best)):
                best = run
            run, rep = "", 1
            continue
        run += d * rep if len(d) == 1 else d
        rep = 1
    if len(run) >= min_digits and (best is None or len(run) > len(best)):
        best = run
    return best


def find_number(text: str) -> str | None:
    """Nomor pesanan dalam teks final: digit (extract_number) lebih dulu, lalu angka yang diucapkan per kata."""
    return extract_number(text) or spoken_number(text)


def only_number(text: str) -> bool:
    """True bila teks hanya berisi angka (digit/kata angka) dan kata pengisi jawaban, tanpa kata isi lain."""
    toks = _tokens(text)
    return bool(toks) and all(t.isdigit() or t in _DIGIT_WORDS or t in _ZERO_LETTERS or t in _REPEAT_WORDS
                              or t in _HOMOPHONES or t in _ANSWER_FILLER for t in toks)


# jawaban ya/tidak untuk baca ulang nomor dan konfirmasi aksi
_YES = frozenset({"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "correct", "right", "absolutely",
                  "definitely", "please"})
_NO = frozenset({"no", "nope", "nah", "dont", "not", "keep", "stop", "wait", "never", "nevermind"})


def yes_no(text: str) -> str | None:
    """"yes" / "no" / None. Kata tidak menang ("yes no wait" -> no): ragu-ragu tidak boleh menjalankan aksi."""
    toks = set(re.findall(r"[a-z]+", (text or "").lower().replace("'", "")))
    if toks & _NO:
        return "no"
    if toks & _YES:
        return "yes"
    return None


# alamat yang diucapkan di permintaan: "change the address to X", "ship it to X", "send my order to X"
_ADDRESS_RE = re.compile(r"\b(?:address|ship|send|deliver)\w*\b.*?\bto\s+(.+)$", re.IGNORECASE)
_ADDRESS_TAIL_RE = re.compile(r"\s+(?:for|of|on)\s+(?:my\s+|the\s+)?order\b.*$|[\s.,!?]+(?:please|instead)?[\s.,!?]*$",
                              re.IGNORECASE)


def spoken_address(text: str) -> str | None:
    """Alamat setelah kata alamat/kirim + "to", tanpa ekor "for order ..."/"please". None bila tidak ada atau
    terlalu pendek. ASR sering salah dengar nama tempat, jadi hasilnya selalu dikonfirmasi dan bisa diketik ulang."""
    m = _ADDRESS_RE.search(text or "")
    if not m:
        return None
    addr = _ADDRESS_TAIL_RE.sub("", m.group(1)).strip()
    return addr if len(addr) >= ADDRESS_MIN_CHARS else None


def mask_email(email: str) -> str:
    """"rani@gmail.com" -> "r•••@gmail.com": cukup untuk dikenali, tidak terbaca utuh di layar/log."""
    name, _, domain = email.partition("@")
    return f"{name[:1]}•••@{domain}"


def with_address(order: dict, address: str | None, done: bool = False) -> dict:
    """Kartu pesanan untuk ganti alamat: sebelum "yes" alamat baru ditampilkan sebagai usulan (new_address), sesudahnya
    menjadi alamat kirim dan alamat lama disimpan di previous_address. Tanpa alamat: kartu apa adanya."""
    if not address:
        return order
    if done:
        return {**order, "address": address, "previous_address": order["address"]}
    return {**order, "new_address": address}


def _date_text(d: date) -> str:
    return f"{_DAYS[d.weekday()]}, {d.day} {_MONTHS[d.month - 1]}"


def demo_order(number: str, today: date | None = None) -> dict:
    """Pesanan DEMO untuk satu nomor: barang, status, dan tanggal dibuat dari hash nomor (nomor sama -> pesanan
    sama). Tidak ada database pesanan; UI wajib menandainya sebagai data demo."""
    h = int(hashlib.sha256(number.encode("utf-8")).hexdigest(), 16)
    today = today or date.today()
    step = h % len(ORDER_STEPS)
    if ORDER_STEPS[step] == "delivered":
        d = today - timedelta(days=1 + (h >> 16) % 3)
    else:
        d = today + timedelta(days=(len(ORDER_STEPS) - 1 - step) + (h >> 16) % 2)
    return {"demo": True, "number": number, "item": DEMO_ITEMS[(h >> 4) % len(DEMO_ITEMS)],
            "quantity": 1 + (h >> 12) % 2, "address": DEMO_ADDRESSES[(h >> 24) % len(DEMO_ADDRESSES)], "status": ORDER_STEPS[step], "step": step, "steps": list(ORDER_STEPS),
            "date": d.isoformat(), "date_text": _date_text(d)}


# teks per bagian -> (placeholder wajib, placeholder opsional)
READBACK_TEXTS = {"ask": ({"digits"}, set()), "retry": ({"digits"}, set()), "wrong": (set(), set())}
VERIFY_TEXTS = {"ask": (set(), set()), "use_keypad": (set(), set()), "wrong": (set(), set()),
                "locked": (set(), set())}
ACTION_TEXTS = {"confirm": ({"number", "item"}, {"date", "address"}), "confirm_retry": ({"number"}, set()),
                "done": ({"number"}, {"address"}), "kept": ({"number"}, set())}
# hanya untuk aksi dengan ask_address: alamat yang diucapkan di permintaan
HEARD_ADDRESS_TEXTS = {"confirm_heard": ({"number", "address"}, {"item", "date"}), "heard_wrong": (set(), set())}
ADDRESS_MIN_CHARS = 10  # alamat (ketikan atau ucapan) yang lebih pendek ditanya ulang / diabaikan
FALLBACK_TEXTS = {"choices": (set(), set()), "offer_agent": (set(), set())}
CANCELLED_TEXTS = {"status": ({"number"}, set()), "action": ({"number"}, set())}
OFFER_AGENT_TEXTS = {"ask": (set(), set()), "declined": (set(), set()), "yes_label": (set(), set()),
                     "no_label": (set(), set())}
CLARIFY_TEXTS = {"ask": ({"what"}, set()), "ask_two": ({"what", "other"}, set()), "pick_one": (set(), set()),
                 "none_label": (set(), set())}
_FIRST, _SECOND = frozenset({"first", "former"}), frozenset({"second", "latter", "last"})
INVOICE_TEXTS = {"ask_email": ({"number"}, set()), "email_retry": (set(), set()), "sent": ({"number", "email"}, set())}
SECTIONS = ("ask_number", "readback", "verify", "order_status", "cancelled_order", "order_actions", "send_invoice",
            "human_agent", "offer_agent", "clarify", "fallback")
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
# "another/other/different order": pesanan lain, jadi pesanan terakhir di sesi tidak dipakai otomatis
_OTHER_ORDER_RE = re.compile(r"\b(?:another|other|different|second|new)\b", re.IGNORECASE)


class DialogueBook:
    """Bagian "dialogue" replies.json yang sudah divalidasi terhadap ReplyBook (label model + template intent)."""

    def __init__(self, data: dict, book: ReplyBook, source: str = "replies.json"):
        problems = self._validate(data, book)
        if problems:
            raise ReplyConfigError(f"{source} bagian 'dialogue' tidak valid ({len(problems)} masalah):\n  - "
                                   + "\n  - ".join(problems))
        ask, order, agent = data["ask_number"], data["order_status"], data["human_agent"]
        self.source = source
        self.ask_intents: list[str] = list(ask["intents"])
        self.ask_reply: str = ask["reply"]
        self.ask_retry: str = ask["retry"]
        self.max_retries: int = int(ask.get("max_retries", 1))
        self.readback: dict[str, str] = {k: data["readback"][k] for k in READBACK_TEXTS}
        self.verify: dict[str, str] = {k: data["verify"][k] for k in VERIFY_TEXTS}
        self.demo_phone_last4: str = data["verify"]["demo_phone_last4"]
        self.verify_max_tries: int = int(data["verify"]["max_tries"])
        self.order_intents: list[str] = list(order["intents"])
        self.order_replies: dict[str, str] = dict(order["replies"])
        self.actions: dict[str, dict] = {k: v for k, v in data["order_actions"].items() if k != "_about"}
        self.agent_intents: list[str] = list(agent["intents"])
        self.agent_reply: str = agent["reply"]
        self.fallback: dict[str, str] = {k: data["fallback"][k] for k in FALLBACK_TEXTS}
        self.cancelled: dict[str, str] = {k: data["cancelled_order"][k] for k in CANCELLED_TEXTS}
        self.offer_agent_intents: list[str] = list(data["offer_agent"]["intents"])
        self.offer_agent: dict[str, str] = {k: data["offer_agent"][k] for k in OFFER_AGENT_TEXTS}
        self.invoice_intents: list[str] = list(data["send_invoice"]["intents"])
        self.invoice: dict[str, str] = {k: data["send_invoice"][k] for k in INVOICE_TEXTS}
        c = data["clarify"]
        self.clarify: dict[str, str] = {k: c[k] for k in CLARIFY_TEXTS}
        self.clarify_min: float = float(c["min_confidence"])
        self.clarify_what: dict[str, str] = dict(c["what"])
        self.keywords: dict[str, list[str]] = {k: list(v) for k, v in c["keywords"].items()}
        self.conflicts: list[dict] = list(c["conflicts"])

    def keyword_intent(self, tn: str, among=None) -> str | None:
        """Intent dari kata kunci terpanjang yang ada di text_norm (frasa utuh). Seri antar intent -> None."""
        best, best_len = [], 0
        padded, words = f" {tn} ", tn.split()
        for intent, phrases in self.keywords.items():
            if among is not None and intent not in among:
                continue
            n = max((len(ph.split()) for ph in phrases
                     if (" " in ph and f" {ph} " in padded) or (" " not in ph and _word_hit(words, ph))), default=0)
            if n > best_len:
                best, best_len = [intent], n
            elif n and n == best_len:
                best.append(intent)
        return best[0] if len(best) == 1 else None

    def conflict(self, intent: str, tn: str) -> str | None:
        """Intent pengganti bila model yakin tapi kalimatnya memuat kata yang bertentangan ("change my EMAIL
        address" bukan alamat kirim). None bila tidak ada."""
        words = tn.split()
        for c in self.conflicts:
            if (c["intent"] == intent and any(_word_hit(words, w) for w in c["words"])
                    and not any(_word_hit(words, w) for w in c.get("unless", []))):
                return c["alternative"]
        return None

    @classmethod
    def load(cls, path: Path, book: ReplyBook) -> DialogueBook | None:
        """None bila replies.json tidak punya bagian "dialogue" (fitur percakapan mati); error bila ada tapi rusak."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "dialogue" not in data:
            return None
        return cls(data["dialogue"], book, source=str(path))

    def config(self) -> dict:
        return {"ask_number_intents": self.ask_intents, "order_status_intents": self.order_intents,
                "order_action_intents": list(self.actions), "human_agent_intents": self.agent_intents,
                "max_retries": self.max_retries, "verify_max_tries": self.verify_max_tries}

    def needs_number(self, intent: str) -> bool:
        return intent in self.ask_intents or intent in self.order_intents or intent in self.actions

    @staticmethod
    def _validate(data, book: ReplyBook) -> list[str]:
        p: list[str] = []
        if not isinstance(data, dict):
            return ["harus objek JSON"]
        labels = set(book.labels)

        def section(name: str) -> dict:
            s = data.get(name)
            if not isinstance(s, dict):
                p.append(f"dialogue.{name} (objek) tidak ada")
                return {}
            return s

        def intents(where: str, s: dict) -> list[str]:
            xs = s.get("intents")
            if not isinstance(xs, list) or not xs or not all(isinstance(x, str) for x in xs):
                p.append(f"{where}.intents: harus daftar nama intent tidak kosong")
                return []
            for x in xs:
                if x not in labels:
                    p.append(f"{where}.intents: intent tidak dikenal model '{x}'")
            return [x for x in xs if x in labels]

        def text(where: str, tpl, need: set[str], may: set[str] = frozenset()) -> None:
            if not isinstance(tpl, str) or not tpl.strip():
                p.append(f"{where}: harus teks tidak kosong")
                return
            try:
                got = _fields(tpl, where)
            except ReplyConfigError as e:
                p.append(str(e))
                return
            if not need <= got <= need | may:
                p.append(f"{where}: placeholder {sorted(got)} tidak valid (wajib {sorted(need)}"
                         + (f", boleh {sorted(may)}" if may else "") + ")")
            if re.search(r"\d", tpl):
                p.append(f"{where}: template tidak boleh memuat angka (tulis contoh nomor dengan kata)")

        def texts(where: str, s: dict, spec: dict) -> None:
            for k, (need, may) in spec.items():
                text(f"{where}.{k}", s.get(k), need, may)

        def keys(where: str, s: dict, allowed: set[str]) -> None:
            for k in sorted(set(s) - allowed - {"_about"}):
                p.append(f"{where}: kunci tidak dikenal '{k}'")

        ask, readback, verify = section("ask_number"), section("readback"), section("verify")
        order, actions, agent, fallback = (section("order_status"), section("order_actions"), section("human_agent"),
                                           section("fallback"))
        cancelled, offer_agent, invoice = section("cancelled_order"), section("offer_agent"), section("send_invoice")
        clarify = section("clarify")
        order_intents = intents("dialogue.order_status", order) if order else []
        if order:
            reps = order.get("replies")
            if not isinstance(reps, dict) or set(reps) != set(ORDER_STEPS):
                p.append(f"dialogue.order_status.replies: harus objek dengan kunci {', '.join(ORDER_STEPS)}")
            else:
                for k in ORDER_STEPS:
                    text(f"dialogue.order_status.replies.{k}", reps[k], {"number", "date"})
        for name, a in actions.items():
            where = f"dialogue.order_actions.{name}"
            if name == "_about":
                continue
            if name not in labels:
                p.append(f"{where}: intent tidak dikenal model '{name}'")
            if not isinstance(a, dict):
                p.append(f"{where}: harus objek")
                continue
            allowed = a.get("allowed")
            if not isinstance(allowed, list) or not allowed or not set(allowed) <= set(ORDER_STEPS):
                p.append(f"{where}.allowed: harus daftar status dari {', '.join(ORDER_STEPS)}")
                allowed = []
            texts(where, a, ACTION_TEXTS)
            na = a.get("not_allowed")
            want = [k for k in ORDER_STEPS if k not in allowed]
            if not isinstance(na, dict) or set(na) != set(want):
                p.append(f"{where}.not_allowed: harus objek dengan kunci {', '.join(want)}")
            else:
                for k in want:
                    text(f"{where}.not_allowed.{k}", na[k], {"number"}, {"date"})
            offer = a.get("offer", {})
            for st, target in (offer.items() if isinstance(offer, dict) else [("?", None)]):
                ok = isinstance(actions.get(target), dict) and st in actions[target].get("allowed", [])
                if st in allowed or not ok:
                    p.append(f"{where}.offer.{st}: harus status yang tidak boleh di sini dan boleh di aksi '{target}'")
            if "card_status" in a and not isinstance(a["card_status"], str):
                p.append(f"{where}.card_status: harus teks")
            if "ask_address" in a:
                text(f"{where}.ask_address", a["ask_address"], set())
                texts(where, a, HEARD_ADDRESS_TEXTS)
            keys(where, a, {"allowed", "not_allowed", "offer", "card_status", "ask_address", *ACTION_TEXTS,
                            *(HEARD_ADDRESS_TEXTS if "ask_address" in a else ())})
        if ask:
            for x in intents("dialogue.ask_number", ask):
                if (x not in order_intents and x not in actions
                        and "reply_with_number" not in book.intents.get(x, {})):
                    p.append(f"dialogue.ask_number.intents: '{x}' tidak punya reply_with_number di intents dan "
                             f"bukan order_status/order_actions, jadi nomor jawabannya tidak bisa dipakai")
            text("dialogue.ask_number.reply", ask.get("reply"), set())
            text("dialogue.ask_number.retry", ask.get("retry"), set())
            mr = ask.get("max_retries", 1)
            if not isinstance(mr, int) or isinstance(mr, bool) or not 0 <= mr <= 3:
                p.append("dialogue.ask_number.max_retries: harus bilangan bulat 0..3")
        if readback:
            texts("dialogue.readback", readback, READBACK_TEXTS)
            keys("dialogue.readback", readback, set(READBACK_TEXTS))
        if verify:
            texts("dialogue.verify", verify, VERIFY_TEXTS)
            ph = verify.get("demo_phone_last4")
            if not (isinstance(ph, str) and re.fullmatch(r"\d{4}", ph)):
                p.append("dialogue.verify.demo_phone_last4: harus teks empat digit")
            mt = verify.get("max_tries")
            if not isinstance(mt, int) or isinstance(mt, bool) or not 1 <= mt <= 5:
                p.append("dialogue.verify.max_tries: harus bilangan bulat 1..5")
            keys("dialogue.verify", verify, {*VERIFY_TEXTS, "demo_phone_last4", "max_tries"})
        if cancelled:
            texts("dialogue.cancelled_order", cancelled, CANCELLED_TEXTS)
            keys("dialogue.cancelled_order", cancelled, set(CANCELLED_TEXTS))
        if offer_agent:
            intents("dialogue.offer_agent", offer_agent)
            texts("dialogue.offer_agent", offer_agent, OFFER_AGENT_TEXTS)
            keys("dialogue.offer_agent", offer_agent, {"intents", *OFFER_AGENT_TEXTS})
        if invoice:
            for x in intents("dialogue.send_invoice", invoice):
                if x not in (ask.get("intents") or []):
                    p.append(f"dialogue.send_invoice.intents: '{x}' harus ada di ask_number.intents")
            texts("dialogue.send_invoice", invoice, INVOICE_TEXTS)
            keys("dialogue.send_invoice", invoice, {"intents", *INVOICE_TEXTS})
        if clarify:
            texts("dialogue.clarify", clarify, CLARIFY_TEXTS)
            kws = clarify.get("keywords")
            if not isinstance(kws, dict) or not kws:
                p.append("dialogue.clarify.keywords: harus objek intent -> daftar frasa")
                kws = {}
            for x, phs in kws.items():
                if x not in labels:
                    p.append(f"dialogue.clarify.keywords: intent tidak dikenal model '{x}'")
                if not isinstance(phs, list) or not phs or not all(
                        isinstance(ph, str) and ph and ph == text_norm(ph) for ph in phs):
                    p.append(f"dialogue.clarify.keywords.{x}: harus daftar frasa dalam bentuk text_norm")
            cons = clarify.get("conflicts")
            if not isinstance(cons, list):
                p.append("dialogue.clarify.conflicts: harus daftar")
                cons = []
            for i, c in enumerate(cons):
                ok = (isinstance(c, dict) and c.get("intent") in labels and c.get("alternative") in labels
                      and isinstance(c.get("words"), list) and c["words"]
                      and isinstance(c.get("unless", []), list) and set(c) <= {"intent", "words", "unless", "alternative"})
                if not ok:
                    p.append(f"dialogue.clarify.conflicts[{i}]: butuh intent, alternative (intent model), words, "
                             f"opsional unless")
            mc = clarify.get("min_confidence")
            if not isinstance(mc, (int, float)) or isinstance(mc, bool) or not 0 < mc < 1:
                p.append("dialogue.clarify.min_confidence: harus angka di antara 0 dan 1")
            what = clarify.get("what")
            if not isinstance(what, dict) or not what:
                p.append("dialogue.clarify.what: harus objek intent -> frasa")
            else:
                for x, phrase in what.items():
                    if x not in labels:
                        p.append(f"dialogue.clarify.what: intent tidak dikenal model '{x}'")
                    text(f"dialogue.clarify.what.{x}", phrase, set())
            have = set(what) if isinstance(what, dict) else set()
            for x in {*kws, *(c.get("alternative") for c in cons if isinstance(c, dict))} - have:
                p.append(f"dialogue.clarify.what: frasa untuk '{x}' tidak ada")
            keys("dialogue.clarify", clarify, {*CLARIFY_TEXTS, "min_confidence", "what", "keywords", "conflicts"})
        if agent:
            intents("dialogue.human_agent", agent)
            text("dialogue.human_agent.reply", agent.get("reply"), set())
        if fallback:
            texts("dialogue.fallback", fallback, FALLBACK_TEXTS)
            keys("dialogue.fallback", fallback, set(FALLBACK_TEXTS))
        keys("dialogue", data, set(SECTIONS))
        return p


def _word_hit(words: list[str], kw: str) -> bool:
    """Kata kunci satu kata cocok juga dengan bentuk turunannya ("track" ~ "tracking", "refund" ~ "refunds");
    kata kunci pendek (< 4 huruf) harus sama persis."""
    return any(w == kw or (len(kw) >= 4 and w.startswith(kw)) for w in words)


def spell_digits(number: str) -> str:
    """"58201" -> "five eight two zero one" (dibacakan ulang per digit, jelas juga untuk TTS)."""
    words = {v: k for k, v in _DIGIT_WORDS.items()}
    return " ".join(words[d] for d in number)


class Dialogue:
    """Status percakapan satu sesi. Dipanggil berurutan (worker intent engine hanya satu thread)."""

    def __init__(self, book: DialogueBook, replies: ReplyBook, today=None):
        self.book, self.replies = book, replies
        self.pending: dict | None = None  # langkah yang sedang ditunggu: {"step", "intent", "tries", ...}
        self.verified: set[str] = set()   # nomor pesanan yang sudah dipakai (terverifikasi) di sesi ini
        self.phone_ok = False              # kode HP benar sekali = pemilik akun terverifikasi untuk sisa sesi
        self.current: str | None = None    # pesanan terakhir yang dibahas: "cancel it" setelah track memakai ini
        self.email: str | None = None      # email ketikan terakhir (isi awal kotak email berikutnya)
        self.changed: dict[str, dict] = {}  # perubahan DEMO yang sudah dikonfirmasi di sesi ini (nomor -> field)
        self.misses = 0                    # gagal paham beruntun (low_confidence / empty_input)
        self.heard_address: str | None = None  # alamat dari permintaan ganti alamat, dipakai setelah verifikasi
        self._today = today  # callable -> date (uji)

    def respond(self, text: str, base: dict) -> dict:
        """base = hasil build_reply untuk text. Hasil: salinan base yang mungkin diubah, ditambah dialogue (None bila
        tidak ada langkah percakapan), dan bila relevan order, handoff, atau end_session."""
        r = dict(base)
        r["dialogue"] = None
        if r.get("smalltalk") == "goodbye":
            self.pending, self.misses, self.heard_address = None, 0, None
            r["dialogue"] = {"step": "goodbye"}
            r["end_session"] = True
            return r
        num = find_number(text)
        confident = bool(r.get("classified")) and r.get("fallback") is None
        alt = self.book.conflict(r["intent"], r.get("text_norm") or text_norm(text)) if confident else None
        if alt and (self.pending is None or self.pending["step"] != "clarify"):
            # model yakin, tapi kata di kalimat bertentangan ("change my EMAIL address"): tanya dua pilihan, juga
            # di tengah langkah lain (kalimat seperti ini selalu permintaan baru)
            return self._ask_choice(r, text, [alt, r["intent"]], "clarify_conflict")
        if self.pending is not None:
            handler = {"number": self._on_number, "readback": self._on_readback, "verify": self._on_verify,
                       "address": self._on_address, "confirm": self._on_confirm, "email": self._on_email,
                       "agent_offer": self._on_agent_offer, "clarify": self._on_clarify}[self.pending["step"]]
            out = handler(r, text, num, confident)
            if out is not None:
                self.misses = 0
                return out
            self.pending = None  # permintaan baru atau basa-basi: langkah yang ditunggu dibatalkan
        return self._fresh(r, text, num, confident)

    def respond_typed(self, value: str) -> dict | None:
        """Ketikan dari kotak input. None bila tidak ada langkah yang menunggu ketikan. text_final hanya memuat versi
        yang aman ditampilkan/dicatat (digit HP disamarkan)."""
        p = self.pending
        if p is None or p["step"] not in ("number", "readback", "verify", "address", "confirm", "email", "agent_offer",
                                          "clarify"):
            return None
        if p["step"] == "confirm" and not p.get("heard"):
            return None  # konfirmasi aksi biasa hanya dengan yes/no
        value = (value or "").strip()
        r = {"text_final": value, "typed": True, "intent": p.get("intent"), "classified": False, "confidence": None,
             "top3": None, "fallback": None, "smalltalk": None, "template_id": None, "dialogue": None}
        if p["step"] == "verify":
            r["text_final"] = "•" * len(value)
            return self._check_phone(r, re.sub(r"\D", "", value))
        if p["step"] in ("address", "confirm"):  # confirm di sini = alamat dari ucapan dikoreksi lewat ketikan
            return self._take_address(r, value)
        if p["step"] == "email":
            return self._take_email(r, value)
        if p["step"] in ("agent_offer", "clarify"):  # tombol pilihan: value = salah satu value tombol
            labels = {o["value"]: o["label"] for o in p["buttons"]}
            if value not in labels:
                return None
            r["text_final"] = labels[value]
            if p["step"] == "agent_offer":
                return self._on_agent_offer(r, value, None, False)
            return self._clarified(r, value)
        num = re.sub(r"\D", "", value)  # nomor pesanan diketik: terlihat di layar, jadi tanpa baca ulang
        if len(num) < NUMBER_MIN_DIGITS:
            return self._say(r, p["intent"], self.book.ask_retry, "dialogue.ask_number.retry", "ask_number_retry",
                             input_kind="order_number")
        r["text_final"] = num
        return self._verify_or_continue(r, p["intent"], num)

    # ------------------------------------------------------------------ giliran tanpa langkah yang ditunggu
    def _fresh(self, r: dict, text: str, num: str | None, confident: bool) -> dict:
        self.heard_address = None
        if r.get("fallback") in ("low_confidence", "empty_input"):
            return self._miss(r, text)
        self.misses = 0
        if not confident:
            return r
        intent = r["intent"]
        if "ask_address" in self.book.actions.get(intent, {}):
            self.heard_address = spoken_address(text)  # belum dibacakan: status pesanan dicek dulu
        if intent in self.book.agent_intents:
            return self._handoff(r, self.book.agent_reply, "dialogue.human_agent.reply", "handoff")
        if intent in self.book.offer_agent_intents:  # jawab dulu, lalu tawarkan agen (tidak langsung disambungkan)
            self._offer_agent(intent)
            return self._say(r, intent, f"{r['reply']}\n{self.book.offer_agent['ask']}", "dialogue.offer_agent.ask",
                             "agent_offer", from_context=False, buttons=self.pending["buttons"])
        if self.book.needs_number(intent):
            if num is not None:
                return self._readback(r, intent, num, "number_in_request")
            if self.current and not _OTHER_ORDER_RE.search(text):  # lanjut pesanan yang sedang dibahas
                return self._continue(r, intent, self.current)
            if intent in self.book.ask_intents:
                self.pending = {"step": "number", "intent": intent, "tries": 0}
                return self._say(r, intent, self.book.ask_reply, "dialogue.ask_number.reply", "ask_number",
                                 from_context=False, input_kind="order_number")
        return r

    def _miss(self, r: dict, text: str) -> dict:
        """Gagal paham bertahap: tebakan teratas cukup yakin -> tanya dulu ("Do you want to ...?"); selain itu ke-1
        fallback biasa, ke-2 pilihan topik. Ke-3 selalu tawarkan agen (yes/no, tidak langsung disambungkan)."""
        self.misses += 1
        guesses = self._guesses(r, text) if r.get("fallback") == "low_confidence" else []
        if self.misses >= 3:
            self.misses = 0
            self._offer_agent(None)
            r.update(reply=self.book.fallback["offer_agent"], template_id="dialogue.fallback.offer_agent",
                     input={"kind": "choice", "options": self.pending["buttons"]})
            r["dialogue"] = {"step": "fallback_offer_agent", "base": _base(r)}
        elif guesses:
            return self._ask_choice(r, text, guesses, "clarify")
        elif self.misses == 2:
            r.update(reply=self.book.fallback["choices"], template_id="dialogue.fallback.choices")
            r["dialogue"] = {"step": "fallback_choices", "base": _base(r)}
        return r

    # ------------------------------------------------------------------ langkah yang ditunggu
    def _on_number(self, r, text, num, confident):
        p = self.pending
        # permintaan baru hanya bila ada kata isi selain nomor ("cancel order 58201"); nomor saja = jawaban
        new_request = confident and r.get("intent") != p["intent"] and not (num and only_number(text))
        if num is not None and not new_request:
            return self._readback(r, p["intent"], num, "number_answer")
        if new_request or r.get("smalltalk"):
            return None
        if p["tries"] < self.book.max_retries:
            p["tries"] += 1
            return self._say(r, p["intent"], self.book.ask_retry, "dialogue.ask_number.retry", "ask_number_retry",
                             input_kind="order_number")
        return self._general(r, p["intent"], "number_gave_up")

    def _on_readback(self, r, text, num, confident):
        p = self.pending
        if num is not None and num != p["number"]:  # user langsung menyebut nomor yang benar
            return self._readback(r, p["intent"], num, "number_corrected")
        # "no" selalu menang, juga bila nomor yang sama ikut terdengar ("no two two two..." = ASR salah lagi)
        ans = yes_no(text) or ("yes" if num == p["number"] else None)  # nomor sama diulang tanpa "no" = benar
        if ans == "yes":
            return self._verify_or_continue(r, p["intent"], p["number"])
        if ans == "no":
            return self._number_again(r, p["intent"])
        if confident and r.get("intent") != p["intent"]:
            return None
        if p["tries"] < 1:
            p["tries"] += 1
            return self._say(r, p["intent"], self.book.readback["retry"].format(digits=spell_digits(p["number"])),
                             "dialogue.readback.retry", "readback_retry", input_kind="order_number")
        return self._number_again(r, p["intent"])

    def _number_again(self, r: dict, intent: str) -> dict:
        """Nomor salah dengar: tanya lagi, sekarang juga dengan kotak ketik."""
        self.pending = {"step": "number", "intent": intent, "tries": 0}
        return self._say(r, intent, self.book.readback["wrong"], "dialogue.readback.wrong", "readback_wrong",
                         input_kind="order_number")

    def _on_verify(self, r, text, num, confident):
        """Kode HP diucapkan: tidak dipakai (bisa terdengar orang lain), minta diketik. Tidak dihitung salah."""
        p = self.pending
        if confident and r.get("intent") != p["intent"] and num is None:
            return None
        return self._say(r, p["intent"], self.book.verify["use_keypad"], "dialogue.verify.use_keypad",
                         "verify_use_keypad", input_kind="phone")

    def _check_phone(self, r: dict, digits: str) -> dict:
        p = self.pending
        if digits == self.book.demo_phone_last4:
            self.phone_ok = True
            return self._continue(r, p["intent"], p["number"])
        p["tries"] += 1
        if p["tries"] >= self.book.verify_max_tries:
            self.pending = None  # berhenti: mencegah tebak-tebakan
            return self._handoff(r, self.book.verify["locked"], "dialogue.verify.locked", "verify_locked",
                                 intent=p["intent"])
        return self._say(r, p["intent"], self.book.verify["wrong"], "dialogue.verify.wrong", "verify_retry",
                         input_kind="phone")

    def _on_address(self, r, text, num, confident):
        """Alamat diucapkan: ASR tidak cukup andal untuk alamat, minta diketik."""
        p = self.pending
        if confident and r.get("intent") != p["intent"]:
            return None
        return self._ask_address(r, p["intent"], p["number"], p["order"], "address_use_keypad")

    def _take_address(self, r: dict, address: str) -> dict:
        p = self.pending
        if len(address) < ADDRESS_MIN_CHARS:
            return self._ask_address(r, p["intent"], p["number"], p["order"], "address_retry")
        return self._confirm(r, p["intent"], p["number"], p["order"], address)

    def _on_confirm(self, r, text, num, confident):
        p = self.pending
        a, n = self.book.actions[p["intent"]], p["number"]
        if num is not None and num != n:  # "not this one, nine eight seven six five": pesanan lain
            return self._readback(r, p.get("origin", p["intent"]), num, "number_corrected")
        ans = yes_no(text)
        if ans is None and confident and r.get("intent") != p["intent"]:
            return None  # permintaan lain: pesanan tidak diubah
        if ans is None and p["tries"] < 1:
            p["tries"] += 1
            r["order"] = with_address(p["order"], p["address"])
            return self._say(r, p["intent"], a["confirm_retry"].format(number=n),
                             f"dialogue.order_actions.{p['intent']}.confirm_retry", "confirm_action_retry", number=n,
                             input_kind="address" if p["heard"] else None, prefill=p["address"] if p["heard"] else None)
        if ans == "no" and p["heard"]:  # alamat dari ucapan salah dengar: minta diketik
            return self._ask_address(r, p["intent"], n, p["order"], "address_heard_wrong", "heard_wrong")
        self.pending = None
        if ans == "yes":
            order = with_address(p["order"], p["address"], done=True)
            if p["address"]:
                self.changed.setdefault(n, {})["address"] = p["address"]  # dipakai lagi di sisa sesi
            if a.get("card_status"):
                self.changed.setdefault(n, {})["status"] = a["card_status"]
            r["order"] = {**order, "status": a["card_status"]} if a.get("card_status") else order
            return self._say(r, p["intent"], a["done"].format(number=n, address=p["address"]),
                             f"dialogue.order_actions.{p['intent']}.done", "action_done", number=n)
        # "no", atau tetap tidak jelas: lebih aman tidak mengubah apa pun
        return self._say(r, p["intent"], a["kept"].format(number=n),
                         f"dialogue.order_actions.{p['intent']}.kept", "action_kept", number=n)

    def _on_email(self, r, text, num, confident):
        """Email diucapkan: ASR tidak andal untuk alamat email, minta diketik. "another order" -> tanya nomor."""
        p = self.pending
        if confident and r.get("intent") != p["intent"]:
            return None
        if _OTHER_ORDER_RE.search(text):
            self.pending = {"step": "number", "intent": p["intent"], "tries": 0}
            return self._say(r, p["intent"], self.book.ask_reply, "dialogue.ask_number.reply", "ask_number",
                             input_kind="order_number")
        return self._say(r, p["intent"], self.book.invoice["email_retry"], "dialogue.send_invoice.email_retry",
                         "email_retry", number=p["number"], input_kind="email", prefill=self.email)

    def _take_email(self, r: dict, email: str) -> dict:
        p = self.pending
        if not EMAIL_RE.fullmatch(email):
            return self._say(r, p["intent"], self.book.invoice["email_retry"], "dialogue.send_invoice.email_retry",
                             "email_retry", number=p["number"], input_kind="email", prefill=email)
        self.pending, self.email = None, email
        return self._say(r, p["intent"], self.book.invoice["sent"].format(number=p["number"], email=mask_email(email)),
                         "dialogue.send_invoice.sent", "invoice_sent", number=p["number"])

    def _on_agent_offer(self, r, text, num, confident):
        ans = yes_no(text)
        intent = self.pending["intent"] or "contact_human_agent"  # tag giliran ini: dari tawaran, bukan prediksi
        if ans == "yes":
            self.pending = None
            return self._handoff(r, self.book.agent_reply, "dialogue.human_agent.reply", "handoff", intent=intent)
        if ans == "no":
            self.pending = None
            return self._say(r, intent, self.book.offer_agent["declined"], "dialogue.offer_agent.declined",
                             "agent_declined")
        return None  # bukan jawaban: tawaran batal, giliran diproses sebagai permintaan baru

    def _guesses(self, r: dict, text: str) -> list[str]:
        """Tebakan untuk giliran low_confidence: kata kunci (lapisan aturan cadangan) dan/atau tebakan model yang
        cukup yakin. Paling banyak dua; kosong = tidak ada tebakan yang layak ditanyakan."""
        top3 = [t for t in r.get("top3") or [] if t["intent"] in self.book.clarify_what]
        kw = self.book.keyword_intent(r.get("text_norm") or text_norm(text))
        model = [t["intent"] for t in top3[:2] if t["confidence"] >= self.book.clarify_min]
        if kw:
            first = top3[0]["intent"] if top3 else None
            return [kw] if first in (None, kw) else [kw, first]
        if len(model) == 1 and len(top3) > 1 and top3[0]["confidence"] - top3[1]["confidence"] < 0.25:
            model.append(top3[1]["intent"])  # dua tebakan teratas berdekatan: tawarkan keduanya
        return model

    def _ask_choice(self, r: dict, text: str, options: list[str], step: str) -> dict:
        """ "Do you want to X?" (satu tebakan) atau "Do you want to X or Y?" (dua), dengan tombol."""
        what = self.book.clarify_what
        buttons = [{"label": what[o][:1].upper() + what[o][1:], "value": o} for o in options]
        buttons.append({"label": self.book.clarify["none_label"], "value": "none"})
        self.pending = {"step": "clarify", "options": options, "text": text, "tries": 0, "buttons": buttons}
        reply = (self.book.clarify["ask"].format(what=what[options[0]]) if len(options) == 1 else
                 self.book.clarify["ask_two"].format(what=what[options[0]], other=what[options[1]]))
        r.update(reply=reply, template_id=f"dialogue.clarify.{'ask' if len(options) == 1 else 'ask_two'}",
                 input={"kind": "choice", "options": buttons})
        r["dialogue"] = {"step": step, "options": options, "base": _base(r)}
        return r

    def _on_clarify(self, r, text, num, confident):
        """Jawaban untuk pertanyaan pilihan: nama/kata kunci pilihan, "the first/second one", yes (satu pilihan),
        atau no / something else -> pilihan topik. Permintaan baru yang jelas -> None (diproses biasa)."""
        p, opts = self.pending, self.pending["options"]
        words = set((r.get("text_norm") or text_norm(text)).split())
        pick = (self.book.keyword_intent(r.get("text_norm") or text_norm(text), among=opts)
                or (r["intent"] if confident and r.get("intent") in opts else None)
                or (opts[0] if words & _FIRST else opts[-1] if words & _SECOND and len(opts) > 1 else None))
        ans = yes_no(text)
        if pick is None and ans == "yes":
            pick = opts[0]  # "yes" = pilihan yang disebut pertama (tebakan terkuat)
        if pick is not None:
            return self._clarified(r, pick)
        if ans == "no" or "else" in words:
            return self._clarified(r, "none")
        if confident and r.get("intent") not in opts:
            return None
        if p["tries"] < 1:
            p["tries"] += 1
            r.update(reply=self.book.clarify["pick_one"], template_id="dialogue.clarify.pick_one",
                     input={"kind": "choice", "options": p["buttons"]})
            r["dialogue"] = {"step": "clarify_retry", "options": opts, "base": _base(r)}
            return r
        return self._clarified(r, "none")

    def _clarified(self, r: dict, choice: str) -> dict:
        """Pilihan dari pertanyaan clarify: intent -> kalimat awal diproses sebagai intent itu (nomor di kalimat
        awal tetap dipakai); "none" -> pilihan topik."""
        p = self.pending
        self.pending = None
        if choice == "none":
            r.update(reply=self.book.fallback["choices"], template_id="dialogue.fallback.choices")
            r["dialogue"] = {"step": "fallback_choices", "base": _base(r)}
            return r
        self.misses = 0
        entry = self.replies.intents[choice]
        r.update(intent=choice, confidence=None, top3=None, classified=False, fallback=None, smalltalk=None,
                 reply=entry["reply"], template_id=f"intents.{choice}.reply", text_norm=text_norm(p["text"]))
        out = self._fresh(r, p["text"], find_number(p["text"]), True)
        if out["dialogue"] is None:
            out["dialogue"] = {"step": "clarified", "for_intent": choice, "base": _base(out)}
        return out

    def _offer_agent(self, intent: str | None) -> None:
        o = self.book.offer_agent
        self.pending = {"step": "agent_offer", "intent": intent,
                        "buttons": [{"label": o["yes_label"], "value": "yes"}, {"label": o["no_label"], "value": "no"}]}

    # ------------------------------------------------------------------ langkah alur pesanan
    def _readback(self, r: dict, intent: str, num: str, via: str) -> dict:
        """Nomor baru: bacakan ulang dulu. Nomor yang sudah terverifikasi di sesi ini langsung dipakai."""
        if num in self.verified:
            return self._continue(r, intent, num)
        self.pending = {"step": "readback", "intent": intent, "number": num, "tries": 0}
        return self._say(r, intent, self.book.readback["ask"].format(digits=spell_digits(num)),
                         "dialogue.readback.ask", "readback", number=num, via=via, input_kind="order_number")

    def _verify_or_continue(self, r: dict, intent: str, num: str) -> dict:
        if self.phone_ok:  # akun sudah terverifikasi di sesi ini: kode HP tidak ditanya lagi
            return self._continue(r, intent, num)
        self.pending = {"step": "verify", "intent": intent, "number": num, "tries": 0}
        return self._say(r, intent, self.book.verify["ask"], "dialogue.verify.ask", "verify", number=num,
                         input_kind="phone")

    def _continue(self, r: dict, intent: str, num: str) -> dict:
        """Nomor sudah benar dan terverifikasi: jawab sesuai jenis intent."""
        self.pending, heard, self.heard_address = None, self.heard_address, None
        self.verified.add(num)
        self.current = num
        order = {**demo_order(num, self._today() if self._today else None), **self.changed.get(num, {})}
        if order["status"] == "cancelled" and (intent in self.book.actions or intent in self.book.order_intents):
            r["order"] = order
            key = "status" if intent in self.book.order_intents else "action"
            return self._say(r, intent, self.book.cancelled[key].format(number=num),
                             f"dialogue.cancelled_order.{key}", "order_cancelled", number=num)
        if intent in self.book.actions:
            a = self.book.actions[intent]
            r["order"] = order
            if order["status"] not in a["allowed"]:
                st = order["status"]
                reply = a["not_allowed"][st].format(number=num, date=order["date_text"])
                target = a.get("offer", {}).get(st)
                if target:  # tawarkan aksi lain yang masih bisa (mis. refund belum dikirim -> cancel); yes = jalan
                    self.pending = {"step": "confirm", "intent": target, "origin": intent, "number": num, "order": order,
                                    "tries": 0, "address": None, "heard": False}
                    return self._say(r, target, reply, f"dialogue.order_actions.{intent}.not_allowed.{st}",
                                     "offer_action", number=num)
                return self._say(r, intent, reply, f"dialogue.order_actions.{intent}.not_allowed.{st}",
                                 "action_not_allowed", number=num)
            if "ask_address" in a:
                if heard:
                    return self._confirm(r, intent, num, order, heard, heard=True)
                return self._ask_address(r, intent, num, order, "ask_address")
            return self._confirm(r, intent, num, order)
        if intent in self.book.order_intents:
            r["order"] = order
            return self._say(r, intent, self.book.order_replies[order["status"]].format(number=num,
                                                                                         date=order["date_text"]),
                             f"dialogue.order_status.replies.{order['status']}", "order_status", number=num)
        if intent in self.book.invoice_intents:  # invoice dikirim ke email yang diketik
            self.pending = {"step": "email", "intent": intent, "number": num}
            return self._say(r, intent, self.book.invoice["ask_email"].format(number=num),
                             "dialogue.send_invoice.ask_email", "ask_email", number=num, input_kind="email",
                             prefill=self.email)
        return self._say(r, intent, self.replies.intents[intent]["reply_with_number"].format(number=num),
                         f"intents.{intent}.reply_with_number", "number_reply", number=num)

    def _ask_address(self, r: dict, intent: str, num: str, order: dict, step: str, key: str = "ask_address") -> dict:
        self.pending = {"step": "address", "intent": intent, "number": num, "order": order}
        r["order"] = order
        return self._say(r, intent, self.book.actions[intent][key], f"dialogue.order_actions.{intent}.{key}", step,
                         number=num, input_kind="address")

    def _confirm(self, r: dict, intent: str, num: str, order: dict, address: str | None = None,
                 heard: bool = False) -> dict:
        """Ringkas aksinya lalu minta yes/no. heard: alamat dari ucapan, kotak alamat ikut tampil terisi supaya
        salah dengar bisa langsung dikoreksi."""
        self.pending = {"step": "confirm", "intent": intent, "number": num, "order": order, "tries": 0,
                        "address": address, "heard": heard}
        r["order"] = with_address(order, address)
        key = "confirm_heard" if heard else "confirm"
        reply = self.book.actions[intent][key].format(number=num, item=order["item"].lower(),
                                                      date=order["date_text"], address=address)
        return self._say(r, intent, reply, f"dialogue.order_actions.{intent}.{key}",
                         "confirm_heard_address" if heard else "confirm_action", number=num,
                         input_kind="address" if heard else None, prefill=address if heard else None)

    # ------------------------------------------------------------------ penyusun hasil
    def _say(self, r: dict, intent: str, reply: str, template_id: str, step: str, number: str | None = None,
             via: str | None = None, from_context: bool = True, input_kind: str | None = None,
             prefill: str | None = None, buttons: list[dict] | None = None) -> dict:
        base = _base(r)
        if from_context:
            self._from_context(r, intent)
        r.update(reply=reply, template_id=template_id, number=number, number_echoed=number is not None)
        r["dialogue"] = {"step": step, "for_intent": intent, "base": base}
        if via:
            r["dialogue"]["via"] = via
        if input_kind:
            r["input"] = {"kind": input_kind}  # UI menampilkan kotak ketik jenis ini
            if prefill:
                r["input"]["value"] = prefill  # isi awal kotak (alamat yang terdengar), bisa diedit
        if buttons:
            r["input"] = {"kind": "choice", "options": buttons}  # tombol jawaban (value dikirim lewat ketikan)
        return r

    def _general(self, r: dict, intent: str, step: str) -> dict:
        """Jawaban umum intent (tanpa nomor): number_gave_up = tanya ulang habis."""
        self.pending = None
        return self._say(r, intent, self.replies.intents[intent]["reply"], f"intents.{intent}.reply", step)

    def _handoff(self, r: dict, reply: str, template_id: str, step: str, intent: str | None = None) -> dict:
        base = _base(r)
        if intent is not None:
            self._from_context(r, intent)
        r.update(reply=reply, template_id=template_id, handoff={"demo": True})
        r["dialogue"] = {"step": step, "base": base}
        return r

    def _from_context(self, r: dict, intent: str) -> None:
        """Intent giliran ini berasal dari langkah sebelumnya, bukan prediksi RoBERTa."""
        if r.get("intent") != intent or not r.get("classified") or r.get("fallback") is not None:
            r.update(intent=intent, confidence=None, top3=None, classified=False, fallback=None, smalltalk=None)


def _base(r: dict) -> dict:
    return {k: r.get(k) for k in ("intent", "confidence", "fallback", "smalltalk", "template_id", "classified")}
