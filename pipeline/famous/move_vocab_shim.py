"""Vocab index -> UCI in board orientation (lib/move_vocab indices are side-to-move relative)."""
from move_vocab import _build_vocab, mirror_uci

_V = _build_vocab()


def vocab_uci(idx: int, white_to_move: bool) -> str:
    return _V[idx] if white_to_move else mirror_uci(_V[idx])
