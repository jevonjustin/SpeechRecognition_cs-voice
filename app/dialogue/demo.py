"""Pesanan DEMO (tidak ada database): barang, status, tanggal, dan alamat dibuat dari hash nomor pesanan."""
from __future__ import annotations

import hashlib
from datetime import date, timedelta

ORDER_STEPS = ("ordered", "packed", "shipped", "delivered")
DEMO_ITEMS = ("Running shoes", "Wireless earbuds", "Denim jacket", "Coffee grinder", "Hiking backpack", "Desk lamp",
              "Yoga mat", "Water bottle")
DEMO_ADDRESSES = ("Jl. Sudirman No. 21, Jakarta", "Jl. Kemanggisan Raya No. 8, Jakarta Barat",
                  "Jl. Dago No. 45, Bandung", "Jl. Malioboro No. 12, Yogyakarta", "Jl. Darmo No. 30, Surabaya",
                  "Jl. Gatot Subroto No. 5, Medan")
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


def masked_address(order: dict) -> dict:
    """Kartu sebelum kode HP diverifikasi (cek status saja): alamat jalan disamarkan, kota tetap terlihat."""
    city = order["address"].rsplit(",", 1)[-1].strip()
    return {**order, "address": f"••• {city}"}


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
