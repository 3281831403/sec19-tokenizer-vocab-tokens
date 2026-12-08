"""Subword vocabulary snapshot balancing compression against snapshot bytes.

The table is induced from the corpus that ``fit`` receives and is the only
thing that crosses the serialization boundary:

1. Mine every repeated character span of length 2..LMAX with its occurrence
   count (overlapping occurrences counted).
2. Rank spans by their gross saving ``count * (len - 1)`` and keep a bounded
   candidate shortlist.  The ranking is only a pool filter; the actual choice
   is made by the optimizer below.
3. Greedy forward selection under the exact snapshot byte budget.  At every
   round the marginal quality gain of each remaining candidate is measured
   with forward/backward minimum-piece DP costs on a deterministic,
   distribution-preserving slice of the corpus -- the same DP the scorer runs
   -- and the candidate with the largest normalized gain per encoded byte is
   added.  Recomputing the DP after every addition makes the criterion aware of
   overlap and subsumption (a short fragment only earns bytes it actually
   saves once longer spans are available).
4. Serialize the chosen tokens with a compact length-prefixed UTF-8 framing.

``score`` segments every query with a trie plus shortest-path DP, which yields
the minimum number of pieces the table allows.  Single characters are always
available as fallback edges, so the emitted pieces always concatenate back to
the exact query.  Everything is deterministic and uses the standard library
only.
"""

MAGIC = b"SW3"

SIZE_MAX = 1400
_BODY_LIMIT = SIZE_MAX - len(MAGIC)

LMAX = 32
MIN_COUNT = 2
SHORTLIST = 4000

# Value-function slice bounds: selection statistics only need a
# representative sample; the candidate pool itself is mined from all lines.
_SLICE_MAX_LINES = 260
_SLICE_MAX_CHARS = 40000

_TERMINAL = ""  # trie terminal key; no real character is the empty string


# ---------------------------------------------------------------------------
# compact snapshot framing
# ---------------------------------------------------------------------------

def _varint_len(n):
    """Unsigned LEB128 byte length of ``n``."""
    size = 1
    while n >= 0x80:
        n >>= 7
        size += 1
    return size


def _encoded_cost(token):
    """Exact number of snapshot bytes one token contributes (length prefix + UTF-8)."""
    raw = token.encode("utf-8")
    return _varint_len(len(raw)) + len(raw)


def _encode_tokens(tokens):
    parts = []
    for token in tokens:
        raw = token.encode("utf-8")
        n = len(raw)
        prefix = bytearray()
        while n >= 0x80:
            prefix.append((n & 0x7F) | 0x80)
            n >>= 7
        prefix.append(n)
        parts.append(bytes(prefix))
        parts.append(raw)
    return b"".join(parts)


def serialize(model):
    tokens = _tokens_of(model)
    return MAGIC + _encode_tokens(tokens)


def deserialize(data):
    if not isinstance(data, (bytes, bytearray)) or bytes(data[:len(MAGIC)]) != MAGIC:
        raise ValueError("not a subwordtok snapshot")
    pos = len(MAGIC)
    end = len(data)
    tokens = []
    while pos < end:
        shift = 0
        length = 0
        while True:
            if pos >= end:
                raise ValueError("truncated length prefix")
            byte = data[pos]
            pos += 1
            length |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
        if pos + length > end:
            raise ValueError("truncated token payload")
        tokens.append(bytes(data[pos:pos + length]).decode("utf-8"))
        pos += length
    return {"tokens": tokens}


def _tokens_of(model):
    if isinstance(model, dict):
        tokens = model.get("tokens")
        if tokens is not None:
            return [str(t) for t in tokens]
        # Backward-compatible shape of the initial implementation:
        # {"vocab": [(piece, count), ...]}.
        vocab = model.get("vocab", [])
        return [str(piece) for piece, _count in vocab]
    return [str(t) for t in model]


# ---------------------------------------------------------------------------
# candidate mining
# ---------------------------------------------------------------------------

def _mine_counts(texts, lmax=LMAX, min_count=MIN_COUNT):
    counts = {}
    for text in texts:
        n = len(text)
        width_limit = min(lmax, n)
        for width in range(2, width_limit + 1):
            last = n - width + 1
            for start in range(last):
                piece = text[start:start + width]
                counts[piece] = counts.get(piece, 0) + 1
    if min_count <= 1:
        return counts
    return {piece: count for piece, count in counts.items() if count >= min_count}


def _candidate_shortlist(counts, limit=SHORTLIST):
    # Deterministic order: gross saving descending, then lexicographic.
    ranked = sorted(
        counts.items(),
        key=lambda item: (-(item[1] * (len(item[0]) - 1)), item[0]),
    )
    return [piece for piece, _count in ranked[:limit]]


def _value_slice(texts):
    """Deterministic stride slice that keeps the DP value function cheap."""
    if len(texts) <= _SLICE_MAX_LINES and sum(len(t) for t in texts) <= _SLICE_MAX_CHARS:
        return list(texts)
    step = max(1, len(texts) // _SLICE_MAX_LINES)
    subset = texts[::step]
    if sum(len(t) for t in subset) > _SLICE_MAX_CHARS:
        step = max(1, len(texts) // (_SLICE_MAX_LINES // 2))
        subset = texts[::step]
    return subset


def _occurrence_index(lines, candidates):
    """{token: {line_index: [start positions]}} including overlapping hits."""
    occurrences = {}
    for token in candidates:
        per_line = {}
        for line_index, text in enumerate(lines):
            positions = []
            pos = text.find(token)
            while pos != -1:
                positions.append(pos)
                pos = text.find(token, pos + 1)
            if positions:
                per_line[line_index] = positions
        if per_line:
            occurrences[token] = per_line
    return occurrences


# ---------------------------------------------------------------------------
# DP costs and marginal gains
# ---------------------------------------------------------------------------

def _build_trie(tokens):
    root = {}
    for token in tokens:
        node = root
        for char in token:
            node = node.setdefault(char, {})
        node[_TERMINAL] = token
    return root


def _dp_costs(lines, trie):
    """Per line: (forward dp, backward dp, optimal piece count, char length).

    ``dp[i]`` is the minimum number of pieces covering ``text[:i]`` and
    ``rdp[i]`` the minimum covering ``text[i:]`` under the current table.
    """
    results = []
    inf = 10 ** 9
    for text in lines:
        n = len(text)
        forward = [inf] * (n + 1)
        forward[0] = 0
        for i in range(n):
            if forward[i] == inf:
                continue
            if forward[i] + 1 < forward[i + 1]:  # single-character fallback
                forward[i + 1] = forward[i] + 1
            node = trie
            j = i
            while j < n:
                nxt = node.get(text[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if _TERMINAL in node and forward[i] + 1 < forward[j]:
                    forward[j] = forward[i] + 1

        backward = [inf] * (n + 1)
        backward[n] = 0
        for i in range(n - 1, -1, -1):
            best = backward[i + 1] + 1  # single-character fallback
            node = trie
            j = i
            while j < n:
                nxt = node.get(text[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if _TERMINAL in node:
                    candidate = 1 + backward[j]
                    if candidate < best:
                        best = candidate
            backward[i] = best

        results.append((forward, backward, forward[n], n))
    return results


def _marginal_gain(token, occurrences, costs):
    """Normalized quality gain of adding ``token`` to the current table.

    For every occurrence at ``p`` the best path that uses the new span there
    costs ``forward[p] + 1 + backward[p + len(token)]``; the improvement over
    the current optimum is summed as ``pieces_saved / line_length``, which is
    exactly the per-line compression contribution the scorer averages.
    """
    length = len(token)
    gain = 0.0
    for line_index, positions in occurrences.items():
        forward, backward, best, n = costs[line_index]
        improved = best
        for p in positions:
            path_cost = forward[p] + 1 + backward[p + length]
            if path_cost < improved:
                improved = path_cost
        saved = best - improved
        if saved > 0:
            gain += saved / n
    return gain


def _select_tokens(texts, counts):
    candidates = _candidate_shortlist(counts)
    scoring_lines = _value_slice(texts)
    occurrences = _occurrence_index(scoring_lines, candidates)
    # Keep only candidates that actually occur in the value slice; the
    # shortlist order is the deterministic gross-ranking order.
    remaining = [token for token in candidates if token in occurrences]

    chosen = []
    chosen_set = set()
    used_bytes = 0

    while remaining:
        trie = _build_trie(chosen)
        costs = _dp_costs(scoring_lines, trie)

        best_token = None
        best_density = -1.0
        best_gain = 0.0
        best_cost = 0
        for token in remaining:
            cost = _encoded_cost(token)
            if used_bytes + cost > _BODY_LIMIT:
                continue
            gain = _marginal_gain(token, occurrences[token], costs)
            if gain <= 0.0:
                continue
            density = gain / cost
            if (
                best_token is None
                or density > best_density
                or (
                    density == best_density
                    and (gain > best_gain or (gain == best_gain and token < best_token))
                )
            ):
                best_token = token
                best_density = density
                best_gain = gain
                best_cost = cost

        if best_token is None:
            break

        chosen.append(best_token)
        chosen_set.add(best_token)
        used_bytes += best_cost
        remaining.remove(best_token)

    # Use any remaining headroom on the highest gross-value candidates that
    # still fit.  The DP scorer decides actual usage; this only fills the
    # budget with plausible reusable spans.
    for token in candidates:
        if token in chosen_set:
            continue
        cost = _encoded_cost(token)
        if used_bytes + cost <= _BODY_LIMIT:
            chosen.append(token)
            chosen_set.add(token)
            used_bytes += cost

    return sorted(chosen)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def fit(samples):
    """Induce a deterministic, byte-budgeted subword table from ``samples``."""
    texts = [str(sample) for sample in samples]
    if not texts:
        return {"tokens": []}
    counts = _mine_counts(texts)
    tokens = _select_tokens(texts, counts)
    return {"tokens": tokens}


def _segment(text, trie):
    """Minimum-piece segmentation of ``text`` under ``trie``.

    Returns the list of pieces; always reconstructs ``text`` exactly.
    """
    n = len(text)
    inf = 10 ** 9
    dp = [inf] * (n + 1)
    parent = [None] * (n + 1)  # parent[k] = (start, piece_length)
    dp[0] = 0

    for i in range(n):
        if dp[i] == inf:
            continue
        if dp[i] + 1 < dp[i + 1]:
            dp[i + 1] = dp[i] + 1
            parent[i + 1] = (i, 1)

        node = trie
        j = i
        while j < n:
            nxt = node.get(text[j])
            if nxt is None:
                break
            node = nxt
            j += 1
            if _TERMINAL in node and dp[i] + 1 < dp[j]:
                dp[j] = dp[i] + 1
                parent[j] = (i, j - i)

    pieces = []
    cursor = n
    while cursor > 0:
        start, length = parent[cursor]
        pieces.append(text[start:cursor])
        cursor = start
    pieces.reverse()
    return pieces


def score(model, queries):
    """Segment each query with the restored (or in-process) table."""
    trie = _build_trie(_tokens_of(model))
    return [_segment(str(query), trie) for query in queries]
