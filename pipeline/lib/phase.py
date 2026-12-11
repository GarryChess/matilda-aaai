"""Game-phase heuristic (vendored from the companion repo's rl/eval/evaluate.py)."""


def game_phase(board) -> str:
    import chess

    pieces = chess.popcount(board.occupied)
    if board.fullmove_number <= 10:
        return "opening"
    return "endgame" if pieces <= 12 else "middlegame"
