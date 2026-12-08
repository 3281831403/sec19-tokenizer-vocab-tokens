"""Subword vocabulary snapshot (initial implementation).

Short character runs are ranked by how often they occur and the best ranked
ones are kept.  Ranking by raw frequency is cheap and stable, and it keeps the
table small, but it is dominated by the very short runs that appear in almost
every line.
"""

MAGIC = b"SW2"
VOCAB_LIMIT = 90
MAX_SUBWORD = 2


def fit(samples):
    counts = {}
    for raw in samples:
        text = str(raw)
        for width in range(2, MAX_SUBWORD + 1):
            for start in range(len(text) - width + 1):
                piece = text[start:start + width]
                if "\x00" in piece:
                    continue
                counts[piece] = counts.get(piece, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:VOCAB_LIMIT]
    return {"vocab": ranked}


def score(model, queries):
    vocab = model.get("vocab", [])
    table = {piece for piece, _ in vocab}
    widths = [len(piece) for piece, _ in vocab]
    width = max(widths) if widths else 1
    out = []
    for raw in queries:
        text = str(raw)
        pieces = []
        cursor = 0
        while cursor < len(text):
            span = min(width, len(text) - cursor)
            while span >= 2 and text[cursor:cursor + span] not in table:
                span -= 1
            if span >= 2:
                pieces.append(text[cursor:cursor + span])
                cursor += span
            else:
                pieces.append(text[cursor])
                cursor += 1
        out.append(pieces)
    return out


def serialize(model):
    blob = "\n".join("%d\t%s" % (count, piece) for piece, count in model.get("vocab", []))
    return MAGIC + blob.encode("utf-8")


def deserialize(data):
    vocab = []
    for line in data[3:].decode("utf-8").split("\n"):
        if not line:
            continue
        count, _, piece = line.partition("\t")
        vocab.append((piece, int(count)))
    return {"vocab": vocab}
