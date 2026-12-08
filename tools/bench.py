"""Benchmark for the subword vocabulary snapshot."""

import argparse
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


def build(scale):
    if scale == "small":
        seed, lines, words, syllables, queries = 911, 40, 5, 14, 20
    else:
        seed, lines, words, syllables, queries = 912, 130, 8, 22, 28
    rnd = random.Random(seed)
    pool = SYLLABLES[:syllables]

    def word():
        return "".join(rnd.choice(pool) for _ in range(rnd.randint(3, 5)))

    def line():
        return " ".join(word() for _ in range(words))

    samples = [line() for _ in range(lines)]
    asked = [line() for _ in range(queries)]
    return samples, asked, list(asked)


def quality_of(preds, truth):
    total = 0.0
    for pieces, query in zip(preds, truth):
        if not isinstance(pieces, (list, tuple)) or not query:
            continue
        if "".join(str(piece) for piece in pieces) != query:
            continue
        total += max(0.0, 1.0 - len(pieces) / float(len(query)))
    return total / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
