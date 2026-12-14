"""Percakapan lanjutan DEMO di atas balasan satu giliran (app.replies.build_reply).

Hanya aplikasi live yang memakai modul ini (engine: satu objek Dialogue per sesi, dimatikan dengan --no-dialogue).
Mode teks (--text-file), functest, dan evaluasi intent tetap memakai build_reply apa adanya, jadi angka evaluasi
tidak berubah. Semua teks ada di bagian "dialogue" replies.json (divalidasi DialogueBook).

Intent pesanan melewati langkah yang sama (Dialogue.pending["step"] = langkah yang sedang ditunggu):

  number    Kiko menanyakan nomor pesanan (ask_number). Tanpa nomor (termasuk permintaan yang sama
            diulang) dan bukan permintaan baru -> tanya ulang max_retries kali, lalu jawaban umum intent.
  readback  nomor dibacakan ulang per digit ("I heard five eight two zero one, is that right?"): menangkap salah
            dengar ASR sebelum nomor dipakai. no -> tanya nomor lagi.
  verify    HANYA untuk aksi yang mengubah pesanan dan invoice (verify.intents); cek status cukup nomor yang dibaca
            ulang (alamat di kartu disamarkan sampai HP terverifikasi). Bukti pemilik: empat digit terakhir nomor HP,
            DIKETIK di kotak input (tidak diucapkan, supaya tidak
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

Aturan percakapan di atas intent (dialogue.conversation di replies.json): "never mind" membatalkan langkah, "repeat
that" mengulang balasan terakhir, "what can you do" menjelaskan topik; pertanyaan sampingan (FAQ/basa-basi) di tengah
langkah dijawab lalu Kiko kembali ke pertanyaan yang tertunda; kalimat kesal/kasar dijawab dengan maaf dan, bila Kiko
juga tidak paham atau sudah kedua kalinya, agen langsung ditawarkan; model yakin tapi kalimat tanpa satu pun kata toko
-> di luar layanan; pengingat "ketik di kotak" ke-3 menawarkan agen. Teks final kosong karena server ASR timeout
(final_timeout) tidak dihitung gagal paham; ASR ragu (avg_logprob rendah) + model ragu -> minta diulang tanpa
menebak. Baca ulang dan konfirmasi aksi juga punya tombol Yes/No (buttons).

Giliran yang intent-nya diambil dari konteks ditandai classified False dan confidence None; hasil build_reply aslinya
disimpan di dialogue.base untuk audit. Pesanan, nomor HP, dan semua aksi adalah DEMO (tidak ada database).
"""
from .book import DialogueBook
from .demo import DEMO_ADDRESSES, ORDER_STEPS, demo_order
from .flow import Dialogue
from .parse import (
           find_number,
           only_number,
           spell_digits,
           spoken_address,
           spoken_number,
           yes_no,
)

__all__ = ["DEMO_ADDRESSES", "ORDER_STEPS", "Dialogue", "DialogueBook", "demo_order", "find_number", "only_number",
           "spell_digits", "spoken_address", "spoken_number", "yes_no"]
