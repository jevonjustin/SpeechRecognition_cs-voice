"""Percakapan lanjutan DEMO di atas balasan satu giliran (app.replies.build_reply).

Hanya aplikasi live yang memakai modul ini (engine: satu objek Dialogue per sesi, dimatikan dengan --no-dialogue).
Mode teks (--text-file), functest, dan evaluasi intent tetap memakai build_reply apa adanya, jadi angka evaluasi
tidak berubah. Isi teks ada di bagian "dialogue" replies.json (divalidasi DialogueBook):

  ask_number    intent pesanan tanpa nomor -> Kiko menanyakan nomor pesanan. Giliran berikutnya yang memuat nomor
                (digit, atau kata seperti "five eight two zero one") dijawab untuk intent itu. Permintaan yang sama
                diulang tanpa nomor: langsung balasan umum intent itu. Tanpa nomor dan bukan permintaan baru: ditanya
                ulang (max_retries kali), lalu balasan umum intent tersebut.
  order_status  track_order dengan nomor -> data pesanan DEMO (dibuat deterministik dari nomor, BUKAN data nyata;
                UI memberi label "Demo data") + kartu pesanan.
  human_agent   contact_human_agent -> simulasi "menghubungkan ke agen". Tidak ada agen; teksnya menyebut demo.
  goodbye       smalltalk goodbye -> end_session True: engine mengakhiri sesi setelah balasan terkirim.

Giliran yang intent-nya diambil dari konteks (jawaban nomor, tanya ulang, menyerah) ditandai classified False dan
confidence None; hasil build_reply aslinya disimpan di dialogue.base untuk audit.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, timedelta
from pathlib import Path

from .replies import NUMBER_MIN_DIGITS, ReplyBook, ReplyConfigError, _fields, extract_number

ORDER_STEPS = ("ordered", "packed", "shipped", "delivered")
DEMO_ITEMS = ("Running shoes", "Wireless earbuds", "Denim jacket", "Coffee grinder", "Hiking backpack", "Desk lamp",
              "Yoga mat", "Water bottle")
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
# angka yang diucapkan per digit. Homofon "to/too/for/ate" sengaja tidak dihitung ("I want to track ..." != 2).
_DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9"}
_ZERO_LETTERS = ("oh", "o")  # "five eight two oh one": nol hanya bila di tengah deretan digit
_REPEAT_WORDS = {"double": 2, "triple": 3}
# kata pengisi di jawaban nomor ("it's ...", "my order number is ...", "... please"). Jawaban yang hanya berisi
# nomor + kata ini selalu dianggap jawaban: RoBERTa (27 kelas, tanpa kelas "lainnya") sering memberi intent lain
# dengan confidence tinggi untuk deretan angka saja, mis. "five eight two zero one" -> change_order 0.96.
_ANSWER_FILLER = frozenset({"a", "an", "and", "ah", "er", "erm", "hmm", "i", "id", "is", "it", "its", "s", "my",
                            "number", "ok", "okay", "order", "please", "so", "sure", "that", "thats", "the", "think",
                            "uh", "um", "well", "yeah", "yep", "yes"})


def spoken_number(text: str, min_digits: int = NUMBER_MIN_DIGITS) -> str | None:
    """Deretan digit terpanjang (>= min_digits) dari kata angka dan/atau digit: "five eight two zero one" ->
    "58201", "double five 3 1" -> "5531". None bila tidak ada."""
    best, run, rep = None, "", 1
    for tok in re.findall(r"[a-z]+|\d+", (text or "").lower()):
        if tok in _REPEAT_WORDS:
            rep = _REPEAT_WORDS[tok]
            continue
        if tok.isdigit():
            d = tok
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
    toks = re.findall(r"[a-z]+|\d+", (text or "").lower())
    return bool(toks) and all(t.isdigit() or t in _DIGIT_WORDS or t in _ZERO_LETTERS or t in _REPEAT_WORDS
                              or t in _ANSWER_FILLER for t in toks)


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
            "quantity": 1 + (h >> 12) % 2, "status": ORDER_STEPS[step], "step": step, "steps": list(ORDER_STEPS),
            "date": d.isoformat(), "date_text": _date_text(d)}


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
        self.order_intents: list[str] = list(order["intents"])
        self.order_replies: dict[str, str] = dict(order["replies"])
        self.agent_intents: list[str] = list(agent["intents"])
        self.agent_reply: str = agent["reply"]

    @classmethod
    def load(cls, path: Path, book: ReplyBook) -> DialogueBook | None:
        """None bila replies.json tidak punya bagian "dialogue" (fitur percakapan mati); error bila ada tapi rusak."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "dialogue" not in data:
            return None
        return cls(data["dialogue"], book, source=str(path))

    def config(self) -> dict:
        return {"ask_number_intents": self.ask_intents, "order_status_intents": self.order_intents,
                "human_agent_intents": self.agent_intents, "max_retries": self.max_retries}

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

        def text(where: str, tpl, fields: set[str]) -> None:
            if not isinstance(tpl, str) or not tpl.strip():
                p.append(f"{where}: harus teks tidak kosong")
                return
            try:
                got = _fields(tpl, where)
            except ReplyConfigError as e:
                p.append(str(e))
                return
            if got != fields:
                p.append(f"{where}: placeholder {sorted(got)} tidak valid (harus {sorted(fields)})")
            if re.search(r"\d", tpl):
                p.append(f"{where}: template tidak boleh memuat angka (tulis contoh nomor dengan kata)")

        ask, order, agent = section("ask_number"), section("order_status"), section("human_agent")
        order_intents = intents("dialogue.order_status", order) if order else []
        if ask:
            for x in intents("dialogue.ask_number", ask):
                if x not in order_intents and "reply_with_number" not in book.intents.get(x, {}):
                    p.append(f"dialogue.ask_number.intents: '{x}' tidak punya reply_with_number di intents dan "
                             f"bukan order_status, jadi nomor jawabannya tidak bisa dipakai")
            text("dialogue.ask_number.reply", ask.get("reply"), set())
            text("dialogue.ask_number.retry", ask.get("retry"), set())
            mr = ask.get("max_retries", 1)
            if not isinstance(mr, int) or isinstance(mr, bool) or not 0 <= mr <= 3:
                p.append("dialogue.ask_number.max_retries: harus bilangan bulat 0..3")
        if order:
            reps = order.get("replies")
            if not isinstance(reps, dict) or set(reps) != set(ORDER_STEPS):
                p.append(f"dialogue.order_status.replies: harus objek dengan kunci {', '.join(ORDER_STEPS)}")
            else:
                for k in ORDER_STEPS:
                    text(f"dialogue.order_status.replies.{k}", reps[k], {"number", "date"})
        if agent:
            intents("dialogue.human_agent", agent)
            text("dialogue.human_agent.reply", agent.get("reply"), set())
        for k in sorted(set(data) - {"_about", "ask_number", "order_status", "human_agent"}):
            p.append(f"dialogue: kunci tidak dikenal '{k}'")
        return p


class Dialogue:
    """Status percakapan satu sesi. Dipanggil berurutan (worker intent engine hanya satu thread)."""

    def __init__(self, book: DialogueBook, replies: ReplyBook, today=None):
        self.book, self.replies = book, replies
        self.pending: dict | None = None  # {"intent", "tries"}: Kiko sedang menunggu nomor pesanan
        self._today = today  # callable -> date (uji)

    def respond(self, text: str, base: dict) -> dict:
        """base = hasil build_reply untuk text. Hasil: salinan base yang mungkin diubah, ditambah dialogue (None bila
        tidak ada langkah percakapan), dan bila relevan order, handoff, atau end_session."""
        r = dict(base)
        r["dialogue"] = None
        if r.get("smalltalk") == "goodbye":
            self.pending = None
            r["dialogue"] = {"step": "goodbye"}
            r["end_session"] = True
            return r
        num = find_number(text)
        confident = bool(r.get("classified")) and r.get("fallback") is None
        p = self.pending
        if p is not None:
            # permintaan baru hanya bila ada kata isi selain nomor ("cancel order 58201"); nomor saja = jawaban
            new_request = confident and r.get("intent") != p["intent"] and not (num and only_number(text))
            if num is not None and not new_request:
                self.pending = None
                return self._answer(r, p["intent"], num, "number_answer")
            if confident and r.get("intent") == p["intent"]:
                # permintaan yang sama diulang tanpa nomor (tidak punya nomornya, atau mengira Kiko salah dengar):
                # beri jawaban umum intent itu, bukan "nomor tidak tertangkap"
                self.pending = None
                return self._give_up(r, p["intent"], "number_skipped")
            if not new_request and not r.get("smalltalk"):
                if p["tries"] < self.book.max_retries:
                    p["tries"] += 1
                    return self._ask(r, p["intent"], retry=True)
                self.pending = None
                return self._give_up(r, p["intent"], "number_gave_up")
            self.pending = None  # permintaan baru atau basa-basi: pertanyaan nomor dibatalkan
        if not confident:
            return r
        intent = r["intent"]
        if intent in self.book.ask_intents or intent in self.book.order_intents:
            if num is not None:
                return self._answer(r, intent, num, "number_in_request")
            if intent in self.book.ask_intents:
                self.pending = {"intent": intent, "tries": 0}
                return self._ask(r, intent, retry=False)
        if intent in self.book.agent_intents:
            r.update(reply=self.book.agent_reply, template_id="dialogue.human_agent.reply",
                     handoff={"demo": True})
            r["dialogue"] = {"step": "handoff", "base": _base(base)}
        return r

    # ------------------------------------------------------------------ langkah
    def _from_context(self, r: dict, intent: str) -> None:
        """Intent giliran ini berasal dari pertanyaan sebelumnya, bukan prediksi RoBERTa."""
        if r.get("intent") != intent or not r.get("classified") or r.get("fallback") is not None:
            r.update(intent=intent, confidence=None, top3=None, classified=False, fallback=None, smalltalk=None)

    def _answer(self, r: dict, intent: str, num: str, step: str) -> dict:
        base = _base(r)
        self._from_context(r, intent)
        r.update(number=num, number_echoed=True)
        if intent in self.book.order_intents:
            order = demo_order(num, self._today() if self._today else None)
            r["order"] = order
            r["reply"] = self.book.order_replies[order["status"]].format(number=num, date=order["date_text"])
            r["template_id"] = f"dialogue.order_status.replies.{order['status']}"
        else:
            r["reply"] = self.replies.intents[intent]["reply_with_number"].format(number=num)
            r["template_id"] = f"intents.{intent}.reply_with_number"
        r["dialogue"] = {"step": step, "for_intent": intent, "base": base}
        return r

    def _ask(self, r: dict, intent: str, retry: bool) -> dict:
        base = _base(r)
        if retry:
            self._from_context(r, intent)
        r.update(reply=self.book.ask_retry if retry else self.book.ask_reply,
                 template_id="dialogue.ask_number.retry" if retry else "dialogue.ask_number.reply",
                 number=None, number_echoed=False)
        r["dialogue"] = {"step": "ask_number_retry" if retry else "ask_number", "for_intent": intent, "base": base}
        return r

    def _give_up(self, r: dict, intent: str, step: str) -> dict:
        """Jawaban umum intent (tanpa nomor): number_gave_up = tanya ulang habis, number_skipped = permintaan diulang."""
        base = _base(r)
        self._from_context(r, intent)
        r.update(reply=self.replies.intents[intent]["reply"], template_id=f"intents.{intent}.reply",
                 number=None, number_echoed=False)
        r["dialogue"] = {"step": step, "for_intent": intent, "base": base}
        return r


def _base(r: dict) -> dict:
    return {k: r.get(k) for k in ("intent", "confidence", "fallback", "smalltalk", "template_id", "classified")}
