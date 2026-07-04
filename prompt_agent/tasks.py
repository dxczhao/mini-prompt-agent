from __future__ import annotations

import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: str


@dataclass(frozen=True)
class ClassificationTask:
    name: str
    labels: list[str]
    dev_examples: list[Example]
    test_examples: list[Example]
    label_descriptions: dict[str, str] | None = None

    def labels_block(self) -> str:
        if not self.label_descriptions:
            return "\n".join(f"- {label}" for label in self.labels)

        lines = []
        for label in self.labels:
            desc = self.label_descriptions.get(label, "")
            lines.append(f"- {label}: {desc}" if desc else f"- {label}")
        return "\n".join(lines)


TREC_URLS = {
    "train": "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label",
    "test": "https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label",
}

TREC_COARSE_LABELS = ["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"]

TREC_FINE_LABELS = [
    "ABBR:abb",
    "ABBR:exp",
    "ENTY:animal",
    "ENTY:body",
    "ENTY:color",
    "ENTY:cremat",
    "ENTY:currency",
    "ENTY:dismed",
    "ENTY:event",
    "ENTY:food",
    "ENTY:instru",
    "ENTY:lang",
    "ENTY:letter",
    "ENTY:other",
    "ENTY:plant",
    "ENTY:product",
    "ENTY:religion",
    "ENTY:sport",
    "ENTY:substance",
    "ENTY:symbol",
    "ENTY:techmeth",
    "ENTY:termeq",
    "ENTY:veh",
    "ENTY:word",
    "DESC:def",
    "DESC:desc",
    "DESC:manner",
    "DESC:reason",
    "HUM:gr",
    "HUM:ind",
    "HUM:title",
    "HUM:desc",
    "LOC:city",
    "LOC:country",
    "LOC:mount",
    "LOC:other",
    "LOC:state",
    "NUM:code",
    "NUM:count",
    "NUM:date",
    "NUM:dist",
    "NUM:money",
    "NUM:ord",
    "NUM:other",
    "NUM:period",
    "NUM:perc",
    "NUM:speed",
    "NUM:temp",
    "NUM:volsize",
    "NUM:weight",
]

TREC_COARSE_DESCRIPTIONS = {
    "ABBR": "abbreviation questions, such as asking what an abbreviation stands for",
    "ENTY": "entity questions, asking what something is",
    "DESC": "description questions, asking for explanation, definition, manner, or reason",
    "HUM": "human questions, asking about a person, group, or title",
    "LOC": "location questions, asking about places",
    "NUM": "numeric questions, asking for counts, dates, sizes, distances, money, or other numbers",
}


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "prompt-agent" / "trec"


def _download_if_missing(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return

    # Set a User-Agent because some academic servers reject default urllib clients.
    req = urllib.request.Request(url, headers={"User-Agent": "prompt-agent/0.1"})
    with urllib.request.urlopen(req, timeout=60) as response:
        path.write_bytes(response.read())


def _read_trec_file(path: Path, *, label_level: Literal["coarse", "fine"]) -> list[Example]:
    examples: list[Example] = []
    for i, raw_line in enumerate(path.read_bytes().splitlines()):
        # Matches the historical HF loader: one bad byte is replaced with a space.
        # errors="replace" guards against any other non-UTF8 bytes in the raw files
        # so a single bad byte cannot crash dataset loading.
        line = raw_line.replace(b"\xf0", b" ").decode("utf-8", errors="replace").strip()
        if not line:
            continue

        fine_label, sep, text = line.partition(" ")
        if not sep:
            raise ValueError(f"Malformed TREC row {i} in {path}: {line!r}")

        label = fine_label if label_level == "fine" else fine_label.split(":", 1)[0]
        examples.append(Example(id=str(i), text=text, label=label))
    return examples


def _shuffled_subset(rows: list[Example], *, n: int, seed: int) -> list[Example]:
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[: min(n, len(rows))]


def load_trec_task(
    *,
    dev_size: int = 100,
    test_size: int = 200,
    seed: int = 0,
    label_level: Literal["coarse", "fine"] = "coarse",
) -> ClassificationTask:
    """
    Load TREC directly from the original CogComp text files.

    This intentionally avoids `datasets.load_dataset("CogComp/trec")` because newer
    versions of Hugging Face `datasets` no longer execute dataset loading scripts, and
    CogComp/trec is still distributed with a `trec.py` script.

    File format per line:
      FINE_LABEL question text...

    Example:
      DESC:manner How did serfdom develop in and then leave Russia ?
    """
    cache = _cache_dir()
    train_path = cache / "train_5500.label"
    test_path = cache / "TREC_10.label"

    _download_if_missing(TREC_URLS["train"], train_path)
    _download_if_missing(TREC_URLS["test"], test_path)

    train = _read_trec_file(train_path, label_level=label_level)
    test = _read_trec_file(test_path, label_level=label_level)

    labels = TREC_COARSE_LABELS if label_level == "coarse" else TREC_FINE_LABELS
    descriptions = TREC_COARSE_DESCRIPTIONS if label_level == "coarse" else None

    return ClassificationTask(
        name=f"trec_{label_level}",
        labels=labels,
        label_descriptions=descriptions,
        dev_examples=_shuffled_subset(train, n=dev_size, seed=seed),
        test_examples=_shuffled_subset(test, n=test_size, seed=seed),
    )
