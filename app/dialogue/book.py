"""DialogueBook: bagian "dialogue" replies.json yang sudah divalidasi terhadap ReplyBook."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..replies import ReplyBook, ReplyConfigError, _fields, text_norm
from .demo import ORDER_STEPS
from .parse import word_hit

# teks per bagian -> (placeholder wajib, placeholder opsional)
READBACK_TEXTS = {"ask": ({"digits"}, set()), "retry": ({"digits"}, set()), "wrong": (set(), set())}
VERIFY_TEXTS = {"ask": (set(), set()), "use_keypad": (set(), set()), "wrong": (set(), set()),
                "locked": (set(), set())}
ACTION_TEXTS = {"confirm": ({"number", "item"}, {"date", "address"}), "confirm_retry": ({"number"}, set()),
                "done": ({"number"}, {"address"}), "kept": ({"number"}, set())}
# hanya untuk aksi dengan ask_address: alamat yang diucapkan di permintaan
HEARD_ADDRESS_TEXTS = {"confirm_heard": ({"number", "address"}, {"item", "date"}), "heard_wrong": (set(), set())}
FALLBACK_TEXTS = {"choices": (set(), set()), "offer_agent": (set(), set()), "asr_timeout": (set(), set()),
                  "unclear": (set(), set())}
CANCELLED_TEXTS = {"status": ({"number"}, set()), "action": ({"number"}, set())}
OFFER_AGENT_TEXTS = {"ask": (set(), set()), "declined": (set(), set()), "yes_label": (set(), set()),
                     "no_label": (set(), set())}
CLARIFY_TEXTS = {"ask": ({"what"}, set()), "ask_two": ({"what", "other"}, set()), "pick_one": (set(), set()),
                 "none_label": (set(), set())}
CONVERSATION_TEXTS = {k: (set(), set()) for k in ("start_over", "repeat_none", "help", "resume", "type_limit", "calm",
                                                   "calm_offer_agent", "out_of_scope", "yes_label", "no_label")}
# start_over/repeat/help: kalimat berisi frasa itu dan selebihnya hanya kata pengisi ("um can you repeat that
# please"), jadi "help me track my order" tetap permintaan biasa; frustration: di mana saja dalam kalimat
META_PHRASES = ("start_over", "repeat", "help")
META_FILLERS = frozenset({"actually", "again", "ah", "can", "could", "hey", "hi", "hmm", "just", "kiko", "me", "no",
                          "oh", "ok", "okay", "please", "so", "sorry", "uh", "um", "umm", "well", "would", "you"})
# kata kunci clarify yang terlalu umum untuk menandai kalimat "tentang toko" (tidak ikut domain_words)
GENERIC_WORDS = frozenset({"another", "back", "call", "cannot", "cant", "happy", "long", "make", "name", "place",
                           "real", "same", "save", "someone", "talk", "time", "type", "view", "will", "with"})
INVOICE_TEXTS = {"ask_email": ({"number"}, set()), "email_retry": (set(), set()), "sent": ({"number", "email"}, set())}
SECTIONS = ("ask_number", "readback", "verify", "order_status", "cancelled_order", "order_actions", "send_invoice",
            "human_agent", "offer_agent", "clarify", "fallback", "conversation")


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
        self.verify_intents: list[str] = list(data["verify"]["intents"])  # yang butuh kode HP (aksi, invoice)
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
        cv = data["conversation"]
        self.conversation: dict[str, str] = {k: cv[k] for k in CONVERSATION_TEXTS}
        self.phrases: dict[str, list[str]] = {k: list(v) for k, v in cv["phrases"].items()}
        self.out_of_scope_max: float = float(cv["out_of_scope_max_confidence"])
        # kata toko: domain_words + semua kata kata kunci clarify ("refund", "invoice", ...)
        self.domain_words: list[str] = sorted({*cv["domain_words"], *(w for phs in self.keywords.values()
                                                                       for ph in phs for w in ph.split()
                                                                       if len(w) >= 4 and w not in GENERIC_WORDS)})

    def keyword_intent(self, tn: str, among=None) -> str | None:
        """Intent dari kata kunci terpanjang yang ada di text_norm (frasa utuh). Seri antar intent -> None."""
        best, best_len = [], 0
        padded, words = f" {tn} ", tn.split()
        for intent, phrases in self.keywords.items():
            if among is not None and intent not in among:
                continue
            n = max((len(ph.split()) for ph in phrases
                     if (" " in ph and f" {ph} " in padded) or (" " not in ph and word_hit(words, ph))), default=0)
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
            if (c["intent"] == intent and any(word_hit(words, w) for w in c["words"])
                    and not any(word_hit(words, w) for w in c.get("unless", []))):
                return c["alternative"]
        return None

    def meta(self, tn: str) -> str | None:
        """ "start_over" / "repeat" / "help" bila kalimatnya frasa itu ditambah kata pengisi saja, selain itu None."""
        padded = f" {tn} "
        for kind in META_PHRASES:
            for ph in self.phrases[kind]:
                if f" {ph} " in padded and set(padded.replace(f" {ph} ", " ", 1).split()) <= META_FILLERS:
                    return kind
        return None

    def frustrated(self, tn: str) -> bool:
        """Kata kasar atau ungkapan kesal di mana saja dalam kalimat."""
        padded = f" {tn} "
        return any(f" {ph} " in padded for ph in self.phrases["frustration"])

    def out_of_scope(self, tn: str, confidence: float | None) -> bool:
        """Model yakin (di bawah out_of_scope_max_confidence), tapi kalimat >= tiga kata tanpa angka tidak memuat
        satu pun kata toko: "can you recommend a laptop" -> delivery_options 0.905 padahal di luar layanan."""
        words = tn.split()
        return (confidence is not None and confidence < self.out_of_scope_max and len(words) >= 3
                and not any(w.isdigit() for w in words) and not any(word_hit(words, kw) for kw in self.domain_words))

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
        clarify, conversation = section("clarify"), section("conversation")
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
            for x in intents("dialogue.verify", verify):
                if x not in (ask.get("intents") or []):
                    p.append(f"dialogue.verify.intents: '{x}' harus ada di ask_number.intents")
            keys("dialogue.verify", verify, {*VERIFY_TEXTS, "demo_phone_last4", "max_tries", "intents"})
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
        if conversation:
            texts("dialogue.conversation", conversation, CONVERSATION_TEXTS)
            phs = conversation.get("phrases")
            if not isinstance(phs, dict) or set(phs) != {*META_PHRASES, "frustration"}:
                p.append(f"dialogue.conversation.phrases: harus objek dengan kunci {', '.join(META_PHRASES)}, "
                         f"frustration")
                phs = {}
            for k, v in phs.items():
                if not isinstance(v, list) or not v or not all(isinstance(x, str) and x and x == text_norm(x) for x in v):
                    p.append(f"dialogue.conversation.phrases.{k}: harus daftar frasa dalam bentuk text_norm")
            dw = conversation.get("domain_words")
            if not isinstance(dw, list) or not dw or not all(isinstance(x, str) and re.fullmatch(r"[a-z]+", x)
                                                             for x in dw):
                p.append("dialogue.conversation.domain_words: harus daftar kata huruf kecil")
            mx = conversation.get("out_of_scope_max_confidence")
            if not isinstance(mx, (int, float)) or isinstance(mx, bool) or not 0 < mx <= 1:
                p.append("dialogue.conversation.out_of_scope_max_confidence: harus angka di antara 0 dan 1")
            keys("dialogue.conversation", conversation, {*CONVERSATION_TEXTS, "phrases", "domain_words",
                                                         "out_of_scope_max_confidence"})
        keys("dialogue", data, set(SECTIONS))
        return p
