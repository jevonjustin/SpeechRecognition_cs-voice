"""Fixture bersama: ReplyBook dan DialogueBook dari app/replies.json, dimuat sekali per sesi uji."""
from __future__ import annotations

import pytest

from app.dialogue import DialogueBook
from app.replies import REPLIES_JSON, ReplyBook


@pytest.fixture(scope="session")
def book() -> ReplyBook:
    return ReplyBook.load()


@pytest.fixture(scope="session")
def dbook(book) -> DialogueBook:
    return DialogueBook.load(REPLIES_JSON, book)
