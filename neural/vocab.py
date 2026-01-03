"""DreamCoder Light - Token Vocabulary

Vocabulary for tokenizing DSL programs.
"""

from __future__ import annotations

# Special tokens
PAD = "<PAD>"
SOS = "<SOS>"
EOS = "<EOS>"
UNK = "<UNK>"

# DSL tokens
DSL_TOKENS = [
    # Structural
    "(",
    ")",
    "lambda",
    # Variables (De Bruijn)
    "$0",
    "$1",
    "$2",
    "$3",
    "$4",
    # Primitives
    "+",
    "-",
    "*",
    "gt",
    "cons",
    "car",
    "cdr",
    "is_empty",
    "if_int",
    "if_list",
    "fold",
    # Terminals
    "nil",
    "x",
    # Small integers (commonly used)
    "0",
    "1",
    "2",
    "3",
]

# Full vocabulary
VOCAB = [PAD, SOS, EOS, UNK] + DSL_TOKENS

# Token to index mapping
TOKEN2IDX = {tok: idx for idx, tok in enumerate(VOCAB)}
IDX2TOKEN = {idx: tok for idx, tok in enumerate(VOCAB)}

# Special indices
PAD_IDX = TOKEN2IDX[PAD]
SOS_IDX = TOKEN2IDX[SOS]
EOS_IDX = TOKEN2IDX[EOS]
UNK_IDX = TOKEN2IDX[UNK]


def tokenize(code: str) -> list[str]:
    """Tokenize a DSL program string into tokens."""
    # Add spaces around parentheses for splitting
    code = code.replace("(", " ( ").replace(")", " ) ")
    tokens = code.split()
    return tokens


def encode(code: str) -> list[int]:
    """Encode a DSL program string to token indices."""
    tokens = tokenize(code)
    return [SOS_IDX] + [TOKEN2IDX.get(t, UNK_IDX) for t in tokens] + [EOS_IDX]


def decode(indices: list[int]) -> str:
    """Decode token indices to a DSL program string."""
    tokens = []
    for idx in indices:
        if idx == EOS_IDX:
            break
        if idx in (PAD_IDX, SOS_IDX):
            continue
        tokens.append(IDX2TOKEN.get(idx, UNK))
    return " ".join(tokens)


def vocab_size() -> int:
    """Return the vocabulary size."""
    return len(VOCAB)
