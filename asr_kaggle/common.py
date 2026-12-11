"""Shared helpers for building the ASR Kaggle notebooks (K1/K2/K3).

Friend's code lives verbatim in asr_kaggle/_vendor/*.py.txt. Every deviation is an explicit
patch() call in a build script, and each patch must match exactly once.
"""

from pathlib import Path

import nbformat as nbf

VENDOR = Path(__file__).resolve().parent / "_vendor"

# Fixed values from the friend's run (the original notebooks in _vendor/).
MODEL_ID = "openai/whisper-base.en"
MODEL_REVISION = "911407f4214e0e1d82085af863093ec0b66f9cd6"
EXPECTED_DOWNLOAD_CONFIG_HASH = "dc205f52d95ea51c2812ba5c550f43159948e4931ed3357df477956834bcea85"


def vendor(name):
    """Return friend's cell source, verbatim."""
    return (VENDOR / name).read_text(encoding="utf-8").rstrip("\n")


def patch(text, old, new):
    count = text.count(old)
    if count != 1:
        raise ValueError(f"patch target must occur exactly once, found {count}: {old[:80]!r}")
    return text.replace(old, new)


class Notebook:
    def __init__(self):
        self.cells = []

    def md(self, text):
        self.cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(self, text):
        self.cells.append(nbf.v4.new_code_cell(text.strip()))

    def write(self, path):
        nb = nbf.v4.new_notebook()
        nb.cells = self.cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        nbf.validate(nb)
        Path(path).write_text(nbf.writes(nb), encoding="utf-8", newline="\n")
        print("wrote", path, "cells:", len(self.cells))
