"""Conspiracy inputs for the AlphaZero net (appended to encode_obs when the
game has gs.cs). Everything here is visible to the acting player: their own
Conspiracy hand, every seat's played (face-up) Conspiracy cards and chips,
the Edict, and every seat's Leader. Seats are ordered from the acting player
(me, next, next+1, next+2)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

_NAMES: List[str] = []
_IDX: Dict[str, int] = {}
_LEADERS: Dict[str, int] = {}
CHIP_ORDER = ("water", "spice", "solari", "swords", "persuasion", "acquire", "troops",
              "start_sword", "start_acquire")
N_EDICTS = 25


def _init() -> None:
    if _NAMES:
        return
    from src.game.conspiracy.cards import create_conspiracy_cards
    from src.game.conspiracy.leaders import CONSPIRACY_LEADER_NAMES
    from src.game.leader.leader_definitions import LEADER_NAMES
    for c in create_conspiracy_cards():
        _IDX[c.name] = len(_NAMES)
        _NAMES.append(c.name)
    for n in list(LEADER_NAMES) + list(CONSPIRACY_LEADER_NAMES):
        _LEADERS.setdefault(n, len(_LEADERS))


def cs_dim() -> int:
    _init()
    nc, nl = len(_NAMES), len(_LEADERS)
    return (nc                    # my Conspiracy hand
            + 4 * nc              # played cards per seat
            + 4 * 7               # per seat: chips up / flipped, 2 starting chips, keep, stoneburner, hand
            + len(CHIP_ORDER)     # my unflipped chips by kind
            + 2                   # VP goal 10 / 11
            + 2 * N_EDICTS        # Edict in force, missions waiting
            + 6                   # my turn flags
            + 2                   # Conspiracy deck, chip bank
            + 4 * nl)             # Leader of each seat


def cs_block(gs, pid: int) -> np.ndarray:
    _init()
    if gs.num_players != 4:
        raise ValueError("the Conspiracy network plays 4-player games only "
                         f"(this game has {gs.num_players} players)")
    cs = gs.cs
    nc, nl = len(_NAMES), len(_LEADERS)
    out = np.zeros(cs_dim(), np.float32)
    o = 0
    me = gs.players[pid]
    for c in me.cs_hand:
        if c.name in _IDX:
            out[o + _IDX[c.name]] = 1.0
    o += nc
    n = gs.num_players
    seats = [gs.players[(pid + k) % n] for k in range(n)]
    for k in range(4):
        if k < n:
            for c in seats[k].cs_played:
                if c.name in _IDX:
                    out[o + _IDX[c.name]] = 1.0
        o += nc
    for k in range(4):
        if k < n:
            p = seats[k]
            up = sum(1 for c in p.cs_chips if not c["flipped"])
            fl = sum(1 for c in p.cs_chips if c["flipped"])
            out[o:o + 7] = (up / 5, fl / 5,
                            any(c["kind"] == "start_sword" and not c["flipped"] for c in p.cs_chips),
                            any(c["kind"] == "start_acquire" and not c["flipped"] for c in p.cs_chips),
                            float(p.cs_keep), float(p.cs_stoneburners > 0), len(p.cs_hand) / 4)
        o += 7
    for c in me.cs_chips:
        if not c["flipped"] and c["kind"] in CHIP_ORDER:
            out[o + CHIP_ORDER.index(c["kind"])] += 0.5
    o += len(CHIP_ORDER)
    out[o + (0 if cs.vp_goal <= 10 else 1)] = 1.0
    o += 2
    if cs.edict_current:
        out[o + cs.edict_current - 1] = 1.0
    o += N_EDICTS
    for m in cs.missions:
        out[o + m - 1] = 1.0
    o += N_EDICTS
    acq = cs._acq_avail(me)
    t, pers = me.cs_persuasion_turn
    out[o:o + 6] = (float(me.cs_grafted_this_turn), float(me.cs_graft_any_turn),
                    float(me.cs_all_bene), float(me.cs_torpedo_round == gs.round),
                    acq / 2, (pers if t == cs.turn_no else 0) / 10)
    o += 6
    out[o:o + 2] = (len(cs.deck) / 40, len(cs.chip_bank) / 36)
    o += 2
    for k in range(4):
        if k < n and seats[k].leader is not None and seats[k].leader.name in _LEADERS:
            out[o + _LEADERS[seats[k].leader.name]] = 1.0
        o += nl
    return out
