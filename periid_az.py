#!/usr/bin/env python3
"""
Minimal AlphaZero-style engine for Periid.

- Implements your Periid rules (same encoding & moves).
- Small CNN policy+value net (PyTorch).
- MCTS for move selection.
- Self-play training loop (very bare-bones).
- Two modes:
    * train: continue self-play training, auto-load latest net, save every 200 games
    * play:  interactively pick a saved version (or random if none) to play against

Requires:
    pip install numpy torch
"""

import math
import random
import time
import os
import glob
import json
from collections import defaultdict, deque
from functools import lru_cache
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Game definitions ----------

BOARD_SIZE = 6

# Piece encodings
EMPTY = 0

G_SWORD = 1
G_SWORD_USED = 2
G_VELITE = 3

R_SWORD = 4
R_SWORD_USED = 5
R_VELITE = 6

GREEN, RED = 1, -1

Board = Tuple[int, ...]
Move = Tuple[int, int, bool]  # from_idx, to_idx, use_sideways


def owner_of(piece: int) -> int:
    if piece in (G_SWORD, G_SWORD_USED, G_VELITE):
        return GREEN
    if piece in (R_SWORD, R_SWORD_USED, R_VELITE):
        return RED
    return 0


def is_sword(piece: int) -> bool:
    return piece in (G_SWORD, G_SWORD_USED, R_SWORD, R_SWORD_USED)


def sideways_used(piece: int) -> bool:
    return piece in (G_SWORD_USED, R_SWORD_USED)


def mark_sideways_used(piece: int) -> int:
    if piece == G_SWORD:
        return G_SWORD_USED
    if piece == R_SWORD:
        return R_SWORD_USED
    return piece


def is_velite(piece: int) -> bool:
    return piece in (G_VELITE, R_VELITE)


def rc_to_idx(r, c):
    return r * BOARD_SIZE + c


def idx_to_rc(idx):
    return divmod(idx, BOARD_SIZE)


def in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


# ---------- Initial position ----------

def initial_board_default() -> Board:
    """
    New starting position:

    Row 5 (Red, top):    Y W W Y Y W
    Row 0 (Green, bottom): S V V S S V
    """
    b = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)

    # --- Green bottom row (row 0) ---
    green_row = [G_SWORD, G_VELITE, G_VELITE,
                 G_SWORD, G_SWORD, G_VELITE]

    # --- Red top row (row 5) ---
    red_row = [R_VELITE, R_SWORD, R_SWORD,
               R_VELITE, R_VELITE, R_SWORD]

    # Place Green row (row 0)
    for c in range(BOARD_SIZE):
        b[rc_to_idx(0, c)] = green_row[c]

    # Place Red row (row 5)
    for c in range(BOARD_SIZE):
        b[rc_to_idx(BOARD_SIZE - 1, c)] = red_row[c]

    return tuple(b)


# ---------- Move generation & application ----------

@lru_cache(maxsize=None)
def cached_generate_moves(board: Board, player: int) -> Tuple[Move, ...]:
    moves: List[Move] = []
    dr = 1 if player == GREEN else -1

    for idx, piece in enumerate(board):
        if piece == EMPTY or owner_of(piece) != player:
            continue
        r, c = idx_to_rc(idx)

        if is_sword(piece):
            # Forward move
            fr, fc = r + dr, c
            if in_bounds(fr, fc):
                to_idx = rc_to_idx(fr, fc)
                moves.append((idx, to_idx, False))

            # Sideways move (once per sword)
            if not sideways_used(piece):
                for dc in (-1, 1):
                    sr, sc = r, c + dc
                    if in_bounds(sr, sc):
                        to_idx = rc_to_idx(sr, sc)
                        moves.append((idx, to_idx, True))

        elif is_velite(piece):
            # Diagonal forward moves
            for dc in (-1, 1):
                fr, fc = r + dr, c + dc
                if in_bounds(fr, fc):
                    to_idx = rc_to_idx(fr, fc)
                    moves.append((idx, to_idx, False))

    return tuple(moves)


def apply_move(board: Board, move: Move) -> Board:
    """
    Apply a move and return the new board.
    Captures both friendly and enemy pieces on the destination.
    """
    from_idx, to_idx, use_sideways = move
    src_piece = board[from_idx]
    assert src_piece != EMPTY
    dst_piece = mark_sideways_used(src_piece) if use_sideways else src_piece

    b = list(board)
    b[to_idx] = dst_piece   # capture friend or foe
    b[from_idx] = EMPTY
    return tuple(b)


# ---------- Game helpers ----------

def initial_state():
    return initial_board_default(), GREEN  # board, side to move


def legal_moves(state) -> List[Move]:
    board, player = state
    return list(cached_generate_moves(board, player))


def next_state(state, move: Move):
    board, player = state
    new_board = apply_move(board, move)
    return new_board, -player


def terminal_value(board: Board, player: int) -> Optional[float]:
    """
    Returns:
        None if non-terminal
        -1.0 if current player has no moves but opponent does (loss)
         0.0 if both have no moves (draw)
    """
    my_moves = cached_generate_moves(board, player)
    if my_moves:
        return None
    opp_moves = cached_generate_moves(board, -player)
    if opp_moves:
        return -1.0
    return 0

# ---------- Human I/O ----------

def pretty_square(idx: int) -> str:
    r, c = idx_to_rc(idx)
    return f"{chr(ord('a') + c)}{r + 1}"  # a1..f6


def format_move(mv: Move) -> str:
    return f"{pretty_square(mv[0])}->{pretty_square(mv[1])}"


def print_board(board: Board, reverse: bool):
    """
    Print board with Green at bottom (row 1) and Red at top (row 6).
    Green pieces: S/s = swords (unused/used sideways), V = velites
    Red pieces:   W/w = swords (unused/used sideways), Y = velites
    """
    symbols = {
        EMPTY: '.',
        G_SWORD: 'S',
        G_SWORD_USED: 's',
        G_VELITE: 'V',
        R_SWORD: 'W',
        R_SWORD_USED: 'w',
        R_VELITE: 'Y',
    }
    if not reverse:
        print("   a b c d e f")
        for r in reversed(range(BOARD_SIZE)):
            row_syms = []
            for c in range(BOARD_SIZE):
                row_syms.append(symbols[board[rc_to_idx(r, c)]])
            print(f"{r+1}  " + " ".join(row_syms))
    else:
        print("   f e d c b a")
        for r in range(BOARD_SIZE):
            row_syms = []
            for c in reversed(range(BOARD_SIZE)):
                row_syms.append(symbols[board[rc_to_idx(r, c)]])
            print(f"{r+1}  " + " ".join(row_syms))
    print()


def parse_square(s: str) -> Optional[int]:
    s = s.strip().lower()
    if len(s) < 2:
        return None
    file = s[0]
    rank = s[1:]
    if file < 'a' or file > 'f':
        return None
    try:
        r = int(rank) - 1
    except ValueError:
        return None
    c = ord(file) - ord('a')
    if not in_bounds(r, c):
        return None
    return rc_to_idx(r, c)


def parse_move_input(s: str) -> Optional[Tuple[int, int]]:
    """
    Accepts 'a1 a2' or 'a1->a2' or 'a1-a2'.
    Returns (from_idx, to_idx) or None.
    """
    s = s.strip()
    if '->' in s:
        parts = s.split('->')
    elif '-' in s:
        parts = s.split('-')
    else:
        parts = s.split()

    if len(parts) != 2:
        return None

    from_sq = parse_square(parts[0])
    to_sq = parse_square(parts[1])
    if from_sq is None or to_sq is None:
        return None
    return from_sq, to_sq


# ---------- AlphaZero-style encoding ----------

N_PLANES = 7  # 6 piece planes + 1 side-to-move plane


def encode_board(board: Board, player: int) -> np.ndarray:
    planes = np.zeros((N_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    for idx, piece in enumerate(board):
        if piece == EMPTY:
            continue
        r, c = idx_to_rc(idx)

        if piece == G_SWORD:
            planes[0, r, c] = 1.0
        elif piece == G_SWORD_USED:
            planes[1, r, c] = 1.0
        elif piece == G_VELITE:
            planes[2, r, c] = 1.0
        elif piece == R_SWORD:
            planes[3, r, c] = 1.0
        elif piece == R_SWORD_USED:
            planes[4, r, c] = 1.0
        elif piece == R_VELITE:
            planes[5, r, c] = 1.0

    # Side to move plane
    if player == GREEN:
        planes[6, :, :] = 1.0
    else:
        planes[6, :, :] = -1.0

    return planes


# ---------- Move indexing for policy vector ----------

# Total actions = from_square (36) * to_square (36) * sideways_flag (2) = 2592
ACTION_SIZE = BOARD_SIZE * BOARD_SIZE * BOARD_SIZE * BOARD_SIZE * 2


def move_to_index(mv: Move) -> int:
    from_idx, to_idx, use_sideways = mv
    s_flag = 1 if use_sideways else 0
    return (from_idx * BOARD_SIZE * BOARD_SIZE + to_idx) * 2 + s_flag


def index_to_move(idx: int) -> Move:
    s_flag = idx % 2
    tmp = idx // 2
    from_idx = tmp // (BOARD_SIZE * BOARD_SIZE)
    to_idx = tmp % (BOARD_SIZE * BOARD_SIZE)
    return (from_idx, to_idx, bool(s_flag))


# ---------- Neural net ----------

class PeriidNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(N_PLANES, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        self.fc_common = nn.Linear(64 * BOARD_SIZE * BOARD_SIZE, 128)

        # Policy head
        self.fc_policy = nn.Linear(128, ACTION_SIZE)

        # Value head
        self.fc_value1 = nn.Linear(128, 64)
        self.fc_value2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, N_PLANES, 6, 6)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc_common(x))

        logits = self.fc_policy(x)
        v = torch.tanh(self.fc_value2(F.relu(self.fc_value1(x))))  # in [-1, 1]

        return logits, v.squeeze(-1)


# ---------- Model save/load helpers ----------

MODEL_PATTERN = "periid_net_g*.pt"
LATEST_MODEL = "periid_net_latest.pt"


def find_all_models():
    """Return sorted list of (games, path) for all periid_net_g*.pt files."""
    files = glob.glob(MODEL_PATTERN)
    models = []
    for path in files:
        base = os.path.basename(path)
        try:
            # Expect something like 'periid_net_g200.pt'
            part = base.split("_g", 1)[1]
            num_str = part.split(".pt", 1)[0]
            games = int(num_str)
            models.append((games, path))
        except Exception:
            continue
    models.sort(key=lambda x: x[0])
    return models


def save_model(net: PeriidNet, total_games: int):
    """Save checkpoint for given total_games and also update latest snapshot."""
    path = f"periid_net_g{total_games}.pt"
    torch.save(net.state_dict(), path)
    torch.save(net.state_dict(), LATEST_MODEL)
    print(f"[save] Saved checkpoint to {path} and {LATEST_MODEL}")


def load_latest_model(net: PeriidNet) -> int:
    """
    Load the latest checkpoint if any.
    Returns the number of games corresponding to that checkpoint, or 0 if none.
    """
    models = find_all_models()
    if models:
        games, path = models[-1]
        net.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"[load] Loaded latest checkpoint {path} (after {games} games).")
        return games

    # Fallback: if only a generic latest file exists
    if os.path.exists(LATEST_MODEL):
        net.load_state_dict(torch.load(LATEST_MODEL, map_location="cpu"))
        print(f"[load] Loaded {LATEST_MODEL} (game count unknown, treating as 0).")
        return 0

    print("[load] No existing model found, starting from scratch.")
    return 0


def choose_model_interactive(net: PeriidNet):
    """
    For play mode: let the user pick a saved model (or use random if none).
    """
    models = find_all_models()
    if not models:
        if os.path.exists(LATEST_MODEL):
            net.load_state_dict(torch.load(LATEST_MODEL, map_location="cpu"))
            print(f"[load] No numbered checkpoints found, using {LATEST_MODEL}.")
            return
        print("[load] No saved models found. Playing with random (untrained) network.")
        return

    print("Available saved models:")
    for i, (games, path) in enumerate(models):
        print(f"  [{i}] games={games:5d} file={path}")
    default_index = len(models) - 1
    choice = input(f"Select model index [default {default_index}]: ").strip()
    if choice == "":
        idx = default_index
    else:
        try:
            idx = int(choice)
        except ValueError:
            print(f"Invalid input, using default {default_index}.")
            idx = default_index
    if idx < 0 or idx >= len(models):
        print(f"Index out of range, using default {default_index}.")
        idx = default_index
    games, path = models[idx]
    net.load_state_dict(torch.load(path, map_location="cpu"))
    print(f"[load] Loaded model {path} (after {games} games) for play.")


from typing import Optional

def select_model_interactive(prompt: str) -> Optional[str]:
    """
    Let the user pick a checkpoint file and return its path.
    Does NOT load it into a network.
    """
    models = find_all_models()
    if not models:
        print("[select] No numbered checkpoints found.")
        if os.path.exists(LATEST_MODEL):
            print(f"[select] You can also use {LATEST_MODEL} directly.")
        return None

    print(prompt)
    for i, (games, path) in enumerate(models):
        print(f"  [{i}] games={games:5d} file={path}")
    default_index = len(models) - 1
    choice = input(f"Select model index [default {default_index}]: ").strip()
    if choice == "":
        idx = default_index
    else:
        try:
            idx = int(choice)
        except ValueError:
            print(f"Invalid input, using default {default_index}.")
            idx = default_index
    if idx < 0 or idx >= len(models):
        print(f"Index out of range, using default {default_index}.")
        idx = default_index

    games, path = models[idx]
    print(f"[select] Selected {path} (after {games} games)")
    return path


# ---------- ELO calculations --------------- #

ELO_FILE = "periid_elo.json"
ELO_K = 32.0  # K-factor; you can tune this


def load_ratings(path: str = ELO_FILE) -> dict:
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        print(f"[elo] Loaded ratings from {path}")
        return data
    print(f"[elo] No existing ratings found, starting fresh.")
    return {}


def save_ratings(ratings: dict, path: str = ELO_FILE):
    with open(path, "w") as f:
        json.dump(ratings, f, indent=2)
    print(f"[elo] Saved ratings to {path}")


def ensure_model_rating(ratings: dict, model_path: str):
    """
    Make sure ratings[model_path] exists and has rating, games, wins, losses, draws.
    This is backward compatible with older JSON files that only had rating/games.
    """
    if model_path not in ratings:
        ratings[model_path] = {
            "rating": 1500.0,
            "games": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
        }
    else:
        data = ratings[model_path]
        # Backwards compatibility: fill in missing fields
        if "rating" not in data:
            data["rating"] = 1500.0
        if "games" not in data:
            data["games"] = 0
        if "wins" not in data:
            data["wins"] = 0
        if "losses" not in data:
            data["losses"] = 0
        if "draws" not in data:
            data["draws"] = 0

def expected_score(Ra: float, Rb: float) -> float:
    """Expected score for A vs B using logistic Elo."""
    return 1.0 / (1.0 + 10.0 ** ((Rb - Ra) / 400.0))


def update_elo_pair(ratings: dict, model_a: str, model_b: str, result: float):
    """
    result is from A's perspective:
        1.0 = A wins
        0.5 = draw
        0.0 = A loses
    """
    ensure_model_rating(ratings, model_a)
    ensure_model_rating(ratings, model_b)

    # ---- ELO update ----
    Ra = ratings[model_a]["rating"]
    Rb = ratings[model_b]["rating"]
    Ea = expected_score(Ra, Rb)
    Sa = result

    Ra_new = Ra + ELO_K * (Sa - Ea)
    Rb_new = Rb + ELO_K * ((1 - Sa) - (1 - Ea))

    ratings[model_a]["rating"] = Ra_new
    ratings[model_b]["rating"] = Rb_new

    ratings[model_a]["games"] += 1
    ratings[model_b]["games"] += 1

    # ---- WLD update ----
    if result == 1.0:
        ratings[model_a]["wins"] += 1
        ratings[model_b]["losses"] += 1
    elif result == 0.0:
        ratings[model_a]["losses"] += 1
        ratings[model_b]["wins"] += 1
    else:  # draw
        ratings[model_a]["draws"] += 1
        ratings[model_b]["draws"] += 1


# ---------- MCTS ----------

CPUCT = 1.5


class MCTS:
    def __init__(self, net: PeriidNet, n_simulations: int = 200):
        self.net = net
        self.n_simulations = n_simulations
        self.P = {}   # state_key -> np.array(ACTION_SIZE)
        self.V = {}   # state_key -> float
        self.Nsa = defaultdict(int)  # (state_key, action_idx) -> int
        self.Wsa = defaultdict(float)
        self.Ns = defaultdict(int)

    def state_key(self, board: Board, player: int):
        return (board, player)

    def run(self, board: Board, player: int):
        """
        Run MCTS from (board, player).

        Returns:
            pi: np.array(ACTION_SIZE)        -- policy from root visit counts
            root_q: float                    -- MCTS root Q-value from side-to-move POV
            q_values: np.array(ACTION_SIZE)  -- per-action Q at root (0 for unvisited)
        """
        for _ in range(self.n_simulations):
            self._simulate(board, player)

        sk = self.state_key(board, player)
        legals = legal_moves((board, player))

        # --- policy from visit counts ---
        counts = np.zeros(ACTION_SIZE, dtype=np.float32)
        for mv in legals:
            a = move_to_index(mv)
            counts[a] = self.Nsa[(sk, a)]
        if counts.sum() == 0:
            counts += 1.0
        pi = counts / counts.sum()

        # --- per-action Q-values at root ---
        q_values = np.zeros(ACTION_SIZE, dtype=np.float32)
        Ns_root = self.Ns[sk]
        total_W = 0.0

        for mv in legals:
            a = move_to_index(mv)
            n = self.Nsa[(sk, a)]
            w = self.Wsa[(sk, a)]
            if n > 0:
                q = w / n
                q_values[a] = q
                total_W += w

        # --- root Q (visit-weighted) ---
        if Ns_root > 0:
            root_q = total_W / Ns_root
        else:
            root_q = 0.0

        return pi, root_q, q_values


    def _simulate(self, board: Board, player: int) -> float:
        sk = self.state_key(board, player)
        tv = terminal_value(board, player)
        if tv is not None:
            # tv is from POV of current player
            return tv

        legals = legal_moves((board, player))
        if not legals:
            # Should be covered by terminal_value, but just in case
            return -1.0

        # Leaf node: expand
        if sk not in self.P:
            with torch.no_grad():
                x_np = encode_board(board, player)
                x = torch.tensor(x_np[None, :, :, :], dtype=torch.float32)
                self.net.eval()
                logits, v = self.net(x)
                logits = logits[0].cpu().numpy()
                v = float(v.item())

            # Mask illegal moves
            mask = np.full(ACTION_SIZE, -1e9, dtype=np.float32)
            for mv in legals:
                a = move_to_index(mv)
                mask[a] = logits[a]
            probs = np.exp(mask - np.max(mask))
            probs /= probs.sum()

            self.P[sk] = probs
            self.V[sk] = v
            return v

        # Selection
        best_a = None
        best_ucb = -1e9
        sum_Ns = self.Ns[sk] + 1e-8

        for mv in legals:
            a = move_to_index(mv)
            Nsa = self.Nsa[(sk, a)]
            Wsa = self.Wsa[(sk, a)]
            Qsa = Wsa / Nsa if Nsa > 0 else 0.0
            Psa = self.P[sk][a]
            u = Qsa + CPUCT * Psa * math.sqrt(sum_Ns) / (1 + Nsa)
            if u > best_ucb:
                best_ucb = u
                best_a = a

        best_mv = index_to_move(best_a)
        new_board, next_player = next_state((board, player), best_mv)
        v = -self._simulate(new_board, next_player)  # from current POV

        # Backup
        self.Nsa[(sk, best_a)] += 1
        self.Wsa[(sk, best_a)] += v
        self.Ns[sk] += 1

        return v

def azero_choose_move(net: PeriidNet,
                    board: Board,
                    player: int,
                    mcts_sims: int,
                    temp: float = 1.0):
    mcts = MCTS(net, n_simulations=mcts_sims)
    pi, root_q, q_values = mcts.run(board, player)

    legals = legal_moves((board, player))
    legal_idxs = [move_to_index(mv) for mv in legals]
    probs = np.array([pi[i] for i in legal_idxs], dtype=np.float32)

    if temp == 0.0:
        best_idx = int(np.argmax(probs))
        chosen = legals[best_idx]
    else:
        probs = probs ** (1.0 / temp)
        if probs.sum() <= 0:
            probs = np.ones_like(probs) / len(probs)
        else:
            probs /= probs.sum()
        idx = np.random.choice(len(legals), p=probs)
        chosen = legals[idx]

    return chosen, pi, root_q, q_values

# ---------- Self-play & training ----------

def self_play_game(net: PeriidNet,
                   mcts_sims: int = 50,
                   temperature_moves: int = 10):
    """
    Plays one self-play game with MCTS+net.
    Returns list of (planes, pi, z) where:
        planes: (7, 6, 6) numpy array
        pi: policy over ACTION_SIZE (numpy)
        z: game result from POV of side to move at that position
    """
    board, player = initial_state()
    history = []  # (planes, pi, player_at_state)

    while True:
        move_number = len(history)
        temp = 1.0 if move_number < temperature_moves else 0.0

        mv, pi, _, _ = azero_choose_move(net, board, player, mcts_sims, temp=temp)
        planes = encode_board(board, player)
        history.append((planes, pi, player))

        board, player = next_state((board, player), mv)

        tv = terminal_value(board, player)
        if tv is not None:
            # tv is result from POV of player to move in this final state
            if tv == 0.0:
                # Draw: z=0 for all
                examples = [(p, pi_vec, 0) for (p, pi_vec, _) in history]
                return examples, 0
            else:
                # Current player (player) has value tv=-1 → they lost
                loser = player
                winner = -player
                examples = []
                for planes, pi_vec, p_at_s in history:
                    if p_at_s == winner:
                        z = 1.0
                    elif p_at_s == loser:
                        z = -1.0
                    else:
                        z = 0.0  # shouldn't really happen in 2p alt-move
                    examples.append((planes, pi_vec, z))
                return examples, winner


def train(net: PeriidNet,
          n_games: int = 100,
          batch_size: int = 64,
          lr: float = 1e-3,
          mcts_sims: int = 50,
          start_games: int = 0,
          save_every: int = 200):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buffer = deque(maxlen=50_000)
    games_played = 0
    green_wins = 0
    red_wins = 0
    draws = 0

    for game_idx in range(n_games):
        total_games = start_games + game_idx + 1

        t0 = time.time()
        game_data, outcome = self_play_game(net, mcts_sims=mcts_sims)
        buffer.extend(game_data)
        t1 = time.time()

        # --- update outcome stats ---
        games_played += 1
        if outcome == GREEN:
            green_wins += 1
        elif outcome == RED:
            red_wins += 1
        else:
            draws += 1

        green_win_rate = green_wins / games_played
        red_win_rate = red_wins / games_played
        draw_rate = draws / games_played

        if len(buffer) < batch_size:
            print(f"[train] game {total_games}: buffer {len(buffer)} (warming up)")
        else:
            # Sample one minibatch
            batch = random.sample(buffer, batch_size)
            planes_batch = torch.tensor(
                [b[0] for b in batch], dtype=torch.float32
            )  # (B, 7, 6, 6)
            pi_batch = torch.tensor(
                [b[1] for b in batch], dtype=torch.float32
            )  # (B, ACTION_SIZE)
            z_batch = torch.tensor(
                [b[2] for b in batch], dtype=torch.float32
            )  # (B,)

            net.train()
            logits, v = net(planes_batch)
            log_probs = F.log_softmax(logits, dim=1)

            value_loss = F.mse_loss(v, z_batch)
            policy_loss = -(pi_batch * log_probs).sum(dim=1).mean()
            loss = value_loss + policy_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            t2 = time.time()
            if total_games % 5 == 0 or total_games == start_games + 1:
                print(f"[train] game {total_games}: "
                    f"loss={loss.item():.3f}, "
                    f"v_loss={value_loss.item():.3f}, "
                    f"p_loss={policy_loss.item():.3f}, "
                    f"green_win={green_win_rate:.3f}, "
                    f"red_win={red_win_rate:.3f}, "
                    f"draw_rate={draw_rate:.3f}, "
                    f"game_time={t1-t0:.1f}s, train_time={t2-t1:.1f}s, "
                    f"buffer={len(buffer)}")


        # Periodic checkpoint
        if total_games % save_every == 0:
            save_model(net, total_games)

    # Save at end even if not on save_every boundary
    final_total = start_games + n_games
    save_model(net, final_total)
    print(f"[train] Finished {n_games} games (total {final_total}).")


# ---------- Play vs net ----------

def engine_move_with_net(net: PeriidNet,
                         board: Board,
                         player: int,
                         mcts_sims: int,
                         show_stats: bool = False) -> Move:
    mv, pi, root_q, q_values = azero_choose_move(net, board, player, mcts_sims, temp=0.3)

    if show_stats:
        # 1) Network value from side-to-move POV
        net.eval()
        with torch.no_grad():
            x = torch.tensor(
                encode_board(board, player)[None, :, :, :],
                dtype=torch.float32
            )
            _, v = net(x)
        val = float(v.item())  # NN value in [-1,1]

        # 2) Per-move stats from MCTS (pi & q_values)
        legals = legal_moves((board, player))
        legal_idxs = [move_to_index(m) for m in legals]

        # Policy probs restricted to legal moves
        probs = np.array([pi[i] for i in legal_idxs], dtype=np.float32)
        if probs.sum() > 0:
            probs = probs / probs.sum()

        # Q-values restricted to legal moves
        # (if some entries in q_values are uninitialized, you may want to handle that here)
        qs = np.array([q_values[i] for i in legal_idxs], dtype=np.float32)

        # Sort by policy (or change to sort by Q if you prefer)
        order = np.argsort(-probs)
        k = min(3, len(legals))

        win_prob_nn = (val + 1.0) / 2.0
        win_prob_mcts = (root_q + 1.0) / 2.0

        print(f"  [eval] NN value={val:+.3f} (~win%={win_prob_nn*100:.1f}%), "
              f"MCTS rootQ={root_q:+.3f} (~win%={win_prob_mcts*100:.1f}%) "
              f"(from {'Green' if player==GREEN else 'Red'} POV)")
        print(f"  [eval] top {k} moves (by MCTS pi):")

        for rank in range(k):
            idx = order[rank]
            m = legals[idx]
            p = probs[idx]
            q = qs[idx]

            win_prob_q = (q + 1.0) / 2.0
            adv_vs_root = q - root_q
            adv_vs_nn = q - val

            marker = "*" if m == mv else " "
            print(
                f"    {marker} #{rank+1}: {format_move(m)}  "
                f"p={p:.3f}  "
                f"Q={q:+.3f} (~win%={win_prob_q*100:.1f}%)  "
                f"ΔQ_root={adv_vs_root:+.3f}  "
                f"ΔQ_NN={adv_vs_nn:+.3f}"
            )
        print()

    return mv

def play_vs_net(net: PeriidNet, mcts_sims: int = 100, color: str = 'green'):
    board, player_to_move = initial_state()

    print("Welcome to Periid AlphaZero-ish!")

    if color == "green":
        human_player = GREEN  # You as Green, moving "up"
        print("You are Green (S/V), engine is Red (W/Y).")
    else:
        human_player = RED
        print("You are Red (W/Y), engine is Green (S/V).")
    
    print("Enter moves like 'a1 a2' or 'a1->b2'. Type 'q' to quit.\n")

    while True:
        if human_player == GREEN:
            print_board(board, reverse=False)
        else:
            print_board(board, reverse=True)
        
        tv = terminal_value(board, player_to_move)
        if tv is not None:
            if tv == 0.0:
                print("Game over: draw.")
            else:
                loser = player_to_move
                if loser == human_player:
                    print("You have no legal moves. You lose.")
                else:
                    print("Engine has no legal moves. You win!")
            break

        if player_to_move == human_player:
            # Human turn
            moves = legal_moves((board, player_to_move))
            while True:
                user_input = input("Your move: ").strip()
                if user_input.lower() in ('q', 'quit', 'exit'):
                    print("Goodbye!")
                    return
                parsed = parse_move_input(user_input)
                if parsed is None:
                    print("Could not parse move. Try again (e.g. 'a1 a2').")
                    continue
                from_idx, to_idx = parsed
                legal_move = None
                for mv in moves:
                    if mv[0] == from_idx and mv[1] == to_idx:
                        legal_move = mv
                        break
                if legal_move is None:
                    print("Illegal move for current position. Try again.")
                    continue
                board = apply_move(board, legal_move)
                player_to_move = -player_to_move
                break
        else:
            # Engine turn
            print("Engine is thinking...")
            mv = engine_move_with_net(net, board, player_to_move,
                                    mcts_sims, show_stats=True)
            print(f"Engine plays {format_move(mv)}\n")
            board = apply_move(board, mv)
            player_to_move = -player_to_move

def play_head_to_head_game(model_a_path: str,
                           model_b_path: str,
                           mcts_sims: int = None,
                           mcts_sims_a: int = None,
                           mcts_sims_b: int = None,
                           swap_colors: bool = False) -> float:
    """
    Play one game between A and B using MCTS.

    mcts_sims_a: sims for Bot A
    mcts_sims_b: sims for Bot B
    mcts_sims:   legacy param – if provided, used for both A and B

    swap_colors=False: A=Green, B=Red
    swap_colors=True:  A=Red,   B=Green

    Returns result from A's POV: 1.0 win, 0.5 draw, 0.0 loss
    """
    # Backwards compatibility: if mcts_sims (old param) is given, use it
    if mcts_sims_a is None and mcts_sims is not None:
        mcts_sims_a = mcts_sims
    if mcts_sims_b is None and mcts_sims is not None:
        mcts_sims_b = mcts_sims

    # Default if nothing given
    if mcts_sims_a is None:
        mcts_sims_a = 100
    if mcts_sims_b is None:
        mcts_sims_b = mcts_sims_a  # symmetric if only A is set

    net_a = PeriidNet()
    net_b = PeriidNet()
    net_a.load_state_dict(torch.load(model_a_path, map_location="cpu"))
    net_b.load_state_dict(torch.load(model_b_path, map_location="cpu"))

    board, player_to_move = initial_state()

    # Color assignment
    # swap_colors=False: A=Green, B=Red
    # swap_colors=True:  A=Red, B=Green
    a_is_green = not swap_colors
    if a_is_green:
        net_green, net_red = net_a, net_b
    else:
        net_green, net_red = net_b, net_a

    while True:
        tv = terminal_value(board, player_to_move)
        if tv is not None:
            if tv == 0.0:
                return 0.5  # draw
            else:
                loser = player_to_move
                # loser GREEN => winner RED; loser RED => winner GREEN
                winner_is_green = (loser == RED)

                # Map winner_is_green to A's perspective
                if (a_is_green and winner_is_green) or ((not a_is_green) and (not winner_is_green)):
                    return 1.0
                else:
                    return 0.0

        # Decide whose net and sims to use
        if player_to_move == GREEN:
            # side to move is Green
            if a_is_green:
                sims = mcts_sims_a
            else:
                sims = mcts_sims_b
            mv, _, _, _ = azero_choose_move(net_green, board, player_to_move, sims, temp=0.3)
        else:
            # side to move is Red
            if a_is_green:
                sims = mcts_sims_b
            else:
                sims = mcts_sims_a
            mv, _, _, _ = azero_choose_move(net_red, board, player_to_move, sims, temp=0.3)

        board, player_to_move = next_state((board, player_to_move), mv)

# ---------- ELO ladder ------------

def run_ladder(mcts_sims: int = 100,
               ladder_games: int = 100):
    """
    Continuously pit saved models against each other and update Elo.

    ladder_games: number of games to play this run (each iteration does 1 game).
    """
    models = find_all_models()
    if len(models) < 2:
        print("[ladder] Need at least 2 checkpoints to run ladder.")
        return

    ratings = load_ratings()

    model_paths = [path for (_, path) in models]
    for p in model_paths:
        ensure_model_rating(ratings, p)

    print("[ladder] Starting ladder run with models:")
    for p in model_paths:
        r = ratings[p]["rating"]
        g = ratings[p]["games"]
        print(f"  {p}: rating={r:.1f}, games={g}")

    for game_idx in range(ladder_games):
        # Pick two distinct models at random
        a, b = random.sample(model_paths, 2)
        # Alternate colors based on index to avoid bias
        swap_colors = (game_idx % 2 == 1)

        print(f"\n[ladder] Game {game_idx+1}/{ladder_games}: "
              f"{os.path.basename(a)} vs {os.path.basename(b)}, "
              f"{'A=Red' if swap_colors else 'A=Green'}")

        result = play_head_to_head_game(a, b, mcts_sims=mcts_sims, swap_colors=swap_colors)

        if result == 1.0:
            outcome_str = "A wins"
        elif result == 0.5:
            outcome_str = "draw"
        else:
            outcome_str = "B wins"

        print(f"[ladder] Result: {outcome_str} (score={result})")
        update_elo_pair(ratings, a, b, result)
        save_ratings(ratings)

    print("\n[ladder] Final ratings:")
    for p in sorted(ratings.keys(), key=lambda x: ratings[x]["rating"], reverse=True):
        data = ratings[p]
        r = data["rating"]
        w = data["wins"]
        l = data["losses"]
        d = data["draws"]
        g = data["games"]
        tracked_games = w + l + d
        winrate = (w + 0.5 * d) / tracked_games if tracked_games > 0 else 0.0
        print(f"  {p}: rating={r:.1f}, W/L/D={w}/{l}/{d}, games={g}, win%={winrate*100:.1f}%")

def run_bot_match(model_a_path: str,
                  model_b_path: str,
                  num_games: int = 20,
                  mcts_sims_a: int = 100,
                  mcts_sims_b: int = 100):
    """
    Play num_games between two bots A and B.

    - Games alternate colors:
        game 0: A=Green, B=Red
        game 1: A=Red,   B=Green
    - mcts_sims_a: sims for Bot A
    - mcts_sims_b: sims for Bot B
    - Elo ratings are updated via update_elo_pair.
    """
    print(f"[bots] Bot A: {model_a_path} (sims={mcts_sims_a})")
    print(f"[bots] Bot B: {model_b_path} (sims={mcts_sims_b})")
    print(f"[bots] Games: {num_games}")

    ratings = load_ratings()
    ensure_model_rating(ratings, model_a_path)
    ensure_model_rating(ratings, model_b_path)

    stats = {
        "A": {
            "wins": 0, "losses": 0, "draws": 0,
            "as_green": {"wins": 0, "losses": 0, "draws": 0},
            "as_red":   {"wins": 0, "losses": 0, "draws": 0},
        },
        "B": {
            "wins": 0, "losses": 0, "draws": 0,
            "as_green": {"wins": 0, "losses": 0, "draws": 0},
            "as_red":   {"wins": 0, "losses": 0, "draws": 0},
        },
    }

    for game_idx in range(num_games):
        a_is_green = (game_idx % 2 == 0)
        swap_colors = not a_is_green
        color_desc = "A=Green, B=Red" if a_is_green else "A=Red, B=Green"
        print(f"\n[bots] Game {game_idx+1}/{num_games}: {color_desc}")

        result = play_head_to_head_game(
            model_a_path,
            model_b_path,
            mcts_sims_a=mcts_sims_a,
            mcts_sims_b=mcts_sims_b,
            swap_colors=swap_colors,
        )

        if result == 1.0:
            print("[bots] Result: A wins")
            stats["A"]["wins"] += 1
            stats["B"]["losses"] += 1
            if a_is_green:
                stats["A"]["as_green"]["wins"] += 1
                stats["B"]["as_red"]["losses"] += 1
            else:
                stats["A"]["as_red"]["wins"] += 1
                stats["B"]["as_green"]["losses"] += 1
        elif result == 0.0:
            print("[bots] Result: B wins")
            stats["A"]["losses"] += 1
            stats["B"]["wins"] += 1
            if a_is_green:
                stats["A"]["as_green"]["losses"] += 1
                stats["B"]["as_red"]["wins"] += 1
            else:
                stats["A"]["as_red"]["losses"] += 1
                stats["B"]["as_green"]["wins"] += 1
        else:
            print("[bots] Result: draw")
            stats["A"]["draws"] += 1
            stats["B"]["draws"] += 1
            if a_is_green:
                stats["A"]["as_green"]["draws"] += 1
                stats["B"]["as_red"]["draws"] += 1
            else:
                stats["A"]["as_red"]["draws"] += 1
                stats["B"]["as_green"]["draws"] += 1

        update_elo_pair(ratings, model_a_path, model_b_path, result)
        if (game_idx + 1) % 5 == 0 or (game_idx + 1) == num_games:
            save_ratings(ratings)

    print("\n[bots] Final stats:")

    def summarize(label, path, s):
        total = s["wins"] + s["losses"] + s["draws"]
        score = (s["wins"] + 0.5 * s["draws"]) / total if total > 0 else 0.0
        rating = ratings[path]["rating"]
        print(f"  {label} ({path}): rating={rating:.1f}, "
              f"{s['wins']}-{s['losses']}-{s['draws']} "
              f"(games={total}, score={score*100:.1f}%)")
        for color in ["as_green", "as_red"]:
            cs = s[color]
            ct = cs["wins"] + cs["losses"] + cs["draws"]
            if ct == 0:
                continue
            cscore = (cs["wins"] + 0.5 * cs["draws"]) / ct
            print(f"    {color}: {cs['wins']}-{cs['losses']}-{cs['draws']} "
                  f"(games={ct}, score={cscore*100:.1f}%)")

    summarize("Bot A", model_a_path, stats["A"])
    summarize("Bot B", model_b_path, stats["B"])

def watch_bot_game(model_a_path: str,
                   model_b_path: str,
                   mcts_sims_a: int = 100,
                   mcts_sims_b: int = 100,
                   delay: float = 0.5,
                   swap_colors: bool = False):
    """
    Show a single game between Bot A and Bot B on the console.

    - A and B are two checkpoints.
    - If swap_colors=False: A=Green, B=Red
      If swap_colors=True:  A=Red,   B=Green
    - Prints the board and moves as they happen.
    """
    net_a = PeriidNet()
    net_b = PeriidNet()
    net_a.load_state_dict(torch.load(model_a_path, map_location="cpu"))
    net_b.load_state_dict(torch.load(model_b_path, map_location="cpu"))

    board, player_to_move = initial_state()
    a_is_green = not swap_colors

    print("Watching bots play Periid!")
    print(f"  Bot A: {model_a_path} (sims={mcts_sims_a})")
    print(f"  Bot B: {model_b_path} (sims={mcts_sims_b})")
    print(f"  Colors: {'A=Green, B=Red' if a_is_green else 'A=Red, B=Green'}")
    print()

    move_no = 1
    while True:
        # Always show with Green at bottom (like human mode)
        print_board(board, reverse=False)

        tv = terminal_value(board, player_to_move)
        if tv is not None:
            if tv == 0.0:
                print("Game over: draw.")
            else:
                loser = player_to_move
                winner = -loser
                winner_is_green = (winner == GREEN)

                if (a_is_green and winner_is_green) or ((not a_is_green) and (not winner_is_green)):
                    winner_bot = "A"
                else:
                    winner_bot = "B"
                print(f"Game over: Bot {winner_bot} wins.")
            break

        # Decide whose turn it is and which net/sims to use
        side_str = "Green" if player_to_move == GREEN else "Red"
        if player_to_move == GREEN:
            if a_is_green:
                net = net_a
                sims = mcts_sims_a
                bot_label = "A"
            else:
                net = net_b
                sims = mcts_sims_b
                bot_label = "B"
        else:
            if a_is_green:
                net = net_b
                sims = mcts_sims_b
                bot_label = "B"
            else:
                net = net_a
                sims = mcts_sims_a
                bot_label = "A"

        print(f"Move {move_no}: {side_str} (Bot {bot_label}) is thinking...")
        # This will print NN value, MCTS rootQ, and top moves:
        mv = engine_move_with_net(net, board, player_to_move,
                                  mcts_sims=sims,
                                  show_stats=True)

        print(f"Chosen move: {format_move(mv)} (Bot {bot_label}, {side_str})\n")
        board, player_to_move = next_state((board, player_to_move), mv)
        move_no += 1

        if delay > 0:
            time.sleep(delay)

# ---------- Main ----------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="AlphaZero-style Periid engine")
    parser.add_argument("--mode",
                        choices=["train", "play", "ladder", "match", "watch"],
                        default="play",
                        help="Mode: 'train' continues training; "
                            "'play' lets you play vs a saved model; "
                            "'ladder' runs Elo matches; "
                            "'match' plays two bots against each other; "
                            "'watch' shows a single bot-vs-bot game.")

    parser.add_argument("--color", choices=["green", "red"], default="green",
                        help="Color of human player")
    parser.add_argument("--train_games", type=int, default=0,
                        help="Number of self-play games for training (used in train mode).")
    parser.add_argument("--ladder_games", type=int, default=100,
                        help="Number of head-to-head games to play in ladder mode (default: 100)")
    parser.add_argument("--bot_a", type=str, default=None,
                        help="Checkpoint path for bot A (used in bots mode). If omitted, select interactively.")
    parser.add_argument("--bot_b", type=str, default=None,
                        help="Checkpoint path for bot B (used in bots mode). If omitted, select interactively.")
    parser.add_argument("--bot_a_sims", type=int, default=None,
                        help="MCTS simulations per move for Bot A in bots mode (default: use --mcts_sims).")
    parser.add_argument("--bot_b_sims", type=int, default=None,
                        help="MCTS simulations per move for Bot B in bots mode (default: use --mcts_sims).")
    parser.add_argument("--match_games", type=int, default=20,
                        help="Number of games for bots mode (default: 20)")
    parser.add_argument("--mcts_sims", type=int, default=100,
                        help="MCTS simulations per move (default: 100)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for training (default: 64)")
    parser.add_argument("--save_every", type=int, default=200,
                        help="Save a new checkpoint every this many games (default: 200)")
    args = parser.parse_args()

    net = PeriidNet()

    if args.mode == "train":
        if args.train_games <= 0:
            print("[error] In train mode you must specify --train_games > 0.")
            return
        start_games = load_latest_model(net)
        print(f"[train] Continuing training for {args.train_games} games "
              f"from starting game count {start_games}.")
        train(net,
              n_games=args.train_games,
              batch_size=args.batch_size,
              lr=args.lr,
              mcts_sims=args.mcts_sims,
              start_games=start_games,
              save_every=args.save_every)

    elif args.mode == "play":
        if args.train_games > 0:
            print("[warning] --train_games is ignored in play mode.")
        choose_model_interactive(net)
        play_vs_net(net, mcts_sims=args.mcts_sims, color=args.color)
    elif args.mode == "ladder":
        run_ladder(mcts_sims=args.mcts_sims,
                ladder_games=args.ladder_games)
    elif args.mode == "match":
        # Select models for A and B if not given
        model_a = args.bot_a
        model_b = args.bot_b

        if model_a is None:
            model_a = select_model_interactive("Select model for Bot A:")
            if model_a is None:
                print("[bots] No model selected for A, aborting.")
                return

        if model_b is None:
            model_b = select_model_interactive("Select model for Bot B:")
            if model_b is None:
                print("[bots] No model selected for B, aborting.")
                return

        run_bot_match(
            model_a_path=model_a,
            model_b_path=model_b,
            num_games=args.match_games,
            mcts_sims_a=args.bot_a_sims,
            mcts_sims_b=args.bot_b_sims,
        )
    elif args.mode == "watch":
        # Choose bots like in match mode, but only 1 game, visible
        model_a = args.bot_a
        model_b = args.bot_b

        if model_a is None:
            model_a = select_model_interactive("Select model for Bot A:")
            if model_a is None:
                print("[watch] No model selected for A, aborting.")
                return

        if model_b is None:
            model_b = select_model_interactive("Select model for Bot B:")
            if model_b is None:
                print("[watch] No model selected for B, aborting.")
                return

        # If sims not given, fall back to --mcts_sims
        sims_a = args.bot_a_sims if args.bot_a_sims is not None else args.mcts_sims
        sims_b = args.bot_b_sims if args.bot_b_sims is not None else args.mcts_sims

        # swap_colors=False => A=Green, B=Red
        watch_bot_game(
            model_a_path=model_a,
            model_b_path=model_b,
            mcts_sims_a=sims_a,
            mcts_sims_b=sims_b,
            delay=0.5,
            swap_colors=False,
        )

if __name__ == "__main__":
    main()
