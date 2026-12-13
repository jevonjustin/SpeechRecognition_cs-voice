"""Dialogue: status percakapan satu sesi (langkah yang ditunggu, pesanan yang dibahas, perubahan demo)."""
from __future__ import annotations

import re

from ..replies import NUMBER_MIN_DIGITS, ReplyBook, text_norm
from .book import DialogueBook
from .demo import demo_order, with_address
from .parse import (
    ADDRESS_MIN_CHARS,
    EMAIL_RE,
    FIRST_WORDS,
    OTHER_ORDER_RE,
    SECOND_WORDS,
    find_number,
    mask_email,
    only_number,
    spell_digits,
    spoken_address,
    yes_no,
)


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
            if self.current and not OTHER_ORDER_RE.search(text):  # lanjut pesanan yang sedang dibahas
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
        if OTHER_ORDER_RE.search(text):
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
                or (opts[0] if words & FIRST_WORDS else opts[-1] if words & SECOND_WORDS and len(opts) > 1 else None))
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
