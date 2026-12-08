"""Subword vocabulary snapshot: token count against snapshot bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import subwordtok as mod

QUALITY_MIN = 0.55
SIZE_MAX = 1400


SYLLABLES = (
    "ka", "to", "ri", "ne", "su", "mo", "la", "pe", "ti", "do",
    "ra", "ge", "no", "vi", "sha", "tem", "pol", "dar", "fen", "gu",
    "mi", "so", "tra", "ben", "cor", "lan", "vin", "ster", "tor", "pel",
)


def make_workload(seed=1, lines=60, words=6, syllables=20, queries=26,
                  repeat=1, empty=False):
    rnd = random.Random(seed)
    pool = SYLLABLES[:syllables]

    def word():
        return "".join(rnd.choice(pool) for _ in range(rnd.randint(3, 5)))

    def line():
        return " ".join(word() for _ in range(words))

    samples = [] if empty else [line() for _ in range(lines)]
    text = [line() for _ in range(queries)]
    text = text * repeat
    return {"samples": samples, "queries": text, "truth": list(text)}


def quality_of(preds, truth):
    total = 0.0
    for pieces, query in zip(preds, truth):
        if not isinstance(pieces, (list, tuple)) or not query:
            continue
        if "".join(str(piece) for piece in pieces) != query:
            continue
        total += max(0.0, 1.0 - len(pieces) / float(len(query)))
    return total / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=101),
    dict(seed=102, lines=70, words=5, syllables=12, queries=24),
    dict(seed=103, lines=40, words=7, syllables=26, queries=20),
    dict(seed=104, lines=80, words=6, syllables=16, queries=24, repeat=2),
    dict(seed=105, lines=64, words=6, syllables=20, queries=22),
]


def check_preds(preds, workload):
    for pieces, query in zip(preds, workload["truth"]):
        assert isinstance(pieces, (list, tuple)) and pieces
        assert all(isinstance(piece, str) and piece for piece in pieces)
        assert "".join(pieces) == query, "tokens must rebuild the query"


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_vocabulary():
    assert_balanced(**CASES[0])


def test_small_alphabet():
    assert_balanced(**CASES[1])


def test_wide_alphabet():
    assert_balanced(**CASES[2])


def test_repeated_queries():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    first = mod.fit(workload["samples"])
    data = mod.serialize(first)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    direct = mod.score(first, workload["queries"])
    through = mod.score(restored, workload["queries"])
    assert direct == through
    quality = quality_of(through, workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
