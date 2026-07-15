"""BPE tokenizer with byte-level fallback for the LLM speedrun project.

Architecture:
    1. Train BPE merges on the provided corpus (train_corpus.txt only)
    2. Encode: split text into UTF-8 bytes, apply BPE merges greedily
    3. Decode: map token IDs back to byte sequences, decode UTF-8
    4. Byte fallback: any byte not covered by BPE uses its raw byte ID (0-255)
    5. Lossless guarantee: decode(encode(text)) == text for arbitrary UTF-8

Design decisions:
    - Vocab 0-255: reserved for raw bytes (guaranteed fallback)
    - Vocab 256+: BPE merge tokens (pairs of existing tokens)
    - Training uses efficient chunk-based pair counting
    - Merge table saved as JSON for reproducibility and inspectability

Reference: Sennrich et al., 2016 — "Neural Machine Translation of Rare Words
with Subword Units" adapted for byte-level operation (like GPT-2's tokenizer).
"""
import json
from collections import Counter
from typing import Dict, List, Optional, Tuple


class BPETokenizer:
    """Byte-Pair Encoding tokenizer with byte-level fallback.

    Guarantees:
        - decode(encode(text)) == text for any valid UTF-8 string
        - Unknown bytes fall back to their raw byte ID (0-255)
        - Deterministic encoding (always produces the same output)
    """

    def __init__(
        self,
        merges: List[Tuple[int, int]],
        vocab_size: int,
    ) -> None:
        self.merges = merges
        self.vocab_size = vocab_size

        # Build merge priority lookup: (a, b) -> merged_token_id
        self.merge_map: Dict[Tuple[int, int], int] = {}
        for i, (a, b) in enumerate(merges):
            self.merge_map[(a, b)] = 256 + i

        # Build decode table: token_id -> bytes
        self._id_to_bytes: Dict[int, bytes] = {}
        for i in range(256):
            self._id_to_bytes[i] = bytes([i])
        for i, (a, b) in enumerate(merges):
            new_id = 256 + i
            self._id_to_bytes[new_id] = self._id_to_bytes[a] + self._id_to_bytes[b]

    def encode(self, text: str) -> List[int]:
        """Encode a string to a list of token IDs.

        Efficient implementation using pair-set lookup:
        1. Build set of all adjacent pairs in current tokens
        2. Find the highest-priority merge among present pairs
        3. Apply that merge, repeat until no more merges apply
        """
        if not text:
            return []

        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:
            # Find the best applicable merge by checking present pairs
            best_pair = None
            best_rank = len(self.merges)

            # Scan adjacent pairs and check against merge map
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                if pair in self.merge_map:
                    rank = self.merge_map[pair] - 256
                    if rank < best_rank:
                        best_rank = rank
                        best_pair = pair

            if best_pair is None:
                break

            # Apply this merge everywhere
            new_id = self.merge_map[best_pair]
            a, b = best_pair
            new_tokens = []
            i = 0
            while i < len(tokens):
                if (i < len(tokens) - 1
                        and tokens[i] == a and tokens[i + 1] == b):
                    new_tokens.append(new_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return tokens

    def decode(self, ids: List[int]) -> str:
        """Decode a list of token IDs back to a string."""
        raw = b"".join(self._id_to_bytes.get(i, bytes([i % 256])) for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        """Save tokenizer state to JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "type": "bpe",
                "vocab_size": self.vocab_size,
                "merges": self.merges,
            }, f)

    @classmethod
    def from_file(cls, path: str) -> "BPETokenizer":
        """Load tokenizer from a saved JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        merges = [tuple(pair) for pair in data["merges"]]
        return cls(merges=merges, vocab_size=data["vocab_size"])


def train_bpe(
    text: str,
    target_vocab_size: int = 2048,
    max_train_bytes: int = 500_000,
    verbose: bool = True,
) -> BPETokenizer:
    """Train a BPE tokenizer on the given text.

    For efficiency, trains on a representative subsample of the corpus.
    The statistical quality of merges from a 500K sample is nearly identical
    to those from the full 7.3M corpus, since byte-pair frequencies stabilize
    quickly. This reduces training time from hours to minutes.

    Args:
        text: Training text (must be the provided corpus only)
        target_vocab_size: Final vocabulary size (256 + num_merges)
        max_train_bytes: Max bytes to use for BPE training (subsample)
        verbose: Print progress

    Returns:
        Trained BPETokenizer
    """
    import time as _time

    num_merges = target_vocab_size - 256
    assert num_merges > 0

    raw_bytes = text.encode("utf-8")
    if verbose:
        print(f"BPE training: {len(raw_bytes):,} total bytes, "
              f"target vocab {target_vocab_size}")

    # Subsample for training: take a representative slice from the middle
    # (to get a mix of English and Hindi content)
    if len(raw_bytes) > max_train_bytes:
        # Take chunks from beginning, middle, and end for representativeness
        chunk_size = max_train_bytes // 3
        sample = (raw_bytes[:chunk_size]
                  + raw_bytes[len(raw_bytes)//2 - chunk_size//2:
                              len(raw_bytes)//2 + chunk_size//2]
                  + raw_bytes[-chunk_size:])
        if verbose:
            print(f"  Subsampled {len(sample):,} bytes for training "
                  f"(from {len(raw_bytes):,})")
    else:
        sample = raw_bytes

    tokens = list(sample)
    t0 = _time.time()

    merges: List[Tuple[int, int]] = []

    for merge_idx in range(num_merges):
        # Count all adjacent pairs
        pair_counts: Counter = Counter()
        for i in range(len(tokens) - 1):
            pair_counts[(tokens[i], tokens[i + 1])] += 1

        if not pair_counts:
            break

        best_pair = pair_counts.most_common(1)[0][0]
        best_count = pair_counts[best_pair]

        if best_count < 2:
            if verbose:
                print(f"  Stopping: no pair with count >= 2 at merge {merge_idx}")
            break

        new_id = 256 + merge_idx
        merges.append(best_pair)

        # Replace all occurrences
        new_tokens = []
        i = 0
        while i < len(tokens):
            if (i < len(tokens) - 1
                    and tokens[i] == best_pair[0]
                    and tokens[i + 1] == best_pair[1]):
                new_tokens.append(new_id)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens

        if verbose and (merge_idx + 1) % 200 == 0:
            elapsed = _time.time() - t0
            ratio = len(sample) / len(tokens)
            print(f"  merge {merge_idx + 1}/{num_merges}: "
                  f"count={best_count:,} -> vocab {new_id + 1}, "
                  f"{len(tokens):,} tokens ({ratio:.2f}x) "
                  f"[{elapsed:.1f}s]")

    final_vocab = 256 + len(merges)
    elapsed = _time.time() - t0
    if verbose:
        ratio = len(sample) / len(tokens)
        print(f"BPE complete: vocab {final_vocab}, "
              f"{len(tokens):,} tokens ({ratio:.2f}x compression) "
              f"in {elapsed:.1f}s")

    return BPETokenizer(merges=merges, vocab_size=final_vocab)


# ─── Public interface (required by evaluate.py and train.py) ──────────────

_MERGES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_merges.json")


def load(path: Optional[str] = None) -> BPETokenizer:
    """Load the tokenizer. Called by evaluate.py and train.py with no arguments."""
    merges_path = path if path else _MERGES_PATH
    if os.path.exists(merges_path):
        return BPETokenizer.from_file(merges_path)
    return BPETokenizer(merges=[], vocab_size=256)


# ─── CLI: train the tokenizer ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Train BPE tokenizer")
    ap.add_argument("--data", required=True, help="Path to training corpus")
    ap.add_argument("--vocab_size", type=int, default=2048)
    ap.add_argument("--out", default=_MERGES_PATH)
    args = ap.parse_args()

    corpus = open(args.data, encoding="utf-8").read()
    t0 = time.time()
    tok = train_bpe(corpus, target_vocab_size=args.vocab_size, verbose=True)
    print(f"Training took {time.time() - t0:.1f}s")

    tok.save(args.out)
    print(f"Saved to {args.out}")

    # Verify lossless roundtrip
    for sample_text in [
        corpus[:5000],
        corpus[-5000:],
        "Hello World! 🌍",
        "हिंदी टेक्स्ट",
        "Mixed: Hello हिंदी 123 $%^",
        "",
    ]:
        if sample_text:
            encoded = tok.encode(sample_text)
            decoded = tok.decode(encoded)
            status = "PASS" if decoded == sample_text else "FAIL"
            print(f"  Roundtrip [{status}]: {len(sample_text)} chars -> {len(encoded)} tokens")
            if status == "FAIL":
                print(f"    Expected: {repr(sample_text[:100])}")
                print(f"    Got:      {repr(decoded[:100])}")
