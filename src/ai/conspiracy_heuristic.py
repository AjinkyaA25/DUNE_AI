"""Heuristic valuation of Conspiracy moves (src/game/conspiracy) for the
rule-based AI (src/ai/agents.HeuristicAgent). Hand-set, deliberately simple:
it gives the self-play network a sensible opponent to beat and a sensible
starting point, not a strong player.

Units are the heuristic's: 1 VP = 10, a card draw ~1.1, 1 spice ~0.65.
"""
from __future__ import annotations

from typing import Dict

# Rough worth of an ongoing Conspiracy card per remaining round (or flat for
# one-shot / endgame cards), used for the draft and for when to play.
PER_ROUND = {
    "Alia's Golgotha": 0.5, "Back-channel Diplomacy": 0.9, "Bury the Past": 1.0,
    "Circle of Conspirators": 0.4, "Fanatical Following": 1.1, "Fremkites": 0.4,
    "Inner Sanctum": 0.9, "Inspiration": 0.8, "Ixian Ambitions": 0.3,
    "Onslaught": 0.8, "Open Rebellion": 1.4, "Path to Paradise": 1.2,
    "Peace of the Prophet": 0.8, "Peacetime Economy": 1.2, "Personal Shuttle": 0.9,
    "Qizarate Temple": 0.4, "Refitted Harvesters": 0.6, "Serving the Guild": 1.3,
    "Spice Smuggling Operation": 0.8, "Steady Spice Supply": 0.7,
    "The Emperor's Attention": 0.8, "Unlock Memories": 1.0, "Whisper Network": 0.9,
    "Form Coalition": 0.3, "Lucrative Contracts": 0.2, "Terraforming": 0.4,
}
FLAT = {
    "Follow the Trail": 4.0, "Plans Within Plans Within Plans": 7.0,
    "Lucrative Contracts": 4.0, "Terraforming": 5.0, "Form Coalition": 3.0,
    "The Emperor's Attention": 1.3, "Steady Spice Supply": 0.55, "Ixian Ambitions": 0.65,
    "Circle of Conspirators": 2.4,
}


def _rounds_left(gs) -> int:
    return max(1, 10 - gs.round + 1)


def card_worth(gs, pid: int, card) -> float:
    """Expected worth of holding/playing this Conspiracy card now."""
    from src.ai.agents import _effect_with_choices_value, _RES_VALUE
    if not card.ongoing:
        v = _effect_with_choices_value(gs, pid, dict(card.effect)) if card.effect else 0.0
        return v - _RES_VALUE["spice"] * card.cost
    v = PER_ROUND.get(card.name, 0.5) * _rounds_left(gs) + FLAT.get(card.name, 0.0)
    if card.effect:
        v += _effect_with_choices_value(gs, pid, dict(card.effect))
    return v


def draft_value(gs, pid: int, card) -> float:
    """Draft: worth over a whole game, discounted for chip cost (about 6 chips
    a game are guaranteed)."""
    if card.ongoing:
        return PER_ROUND.get(card.name, 0.5) * 7 + FLAT.get(card.name, 0.0) - 0.8 * card.cost
    return 2.0 - 0.3 * card.cost


def _chips_needed(gs, pid: int) -> int:
    p = gs.players[pid]
    need = [c.cost for c in p.cs_hand if c.ongoing]
    return max(need) if need else 0


def score_cs_action(gs, pid: int, choice: str) -> float:
    from src.ai.agents import _RES_VALUE
    cs, p = gs.cs, gs.players[pid]
    kind, _, arg = choice.partition(":")
    if kind == "play":
        card = next((c for c in p.cs_hand if c.name == arg), None)
        if card is None:
            return -1.0
        w = card_worth(gs, pid, card)
        return w if w > 0.2 else w - 0.5
    if kind == "flip":
        chip = p.cs_chips[int(arg)]
        k = chip["kind"]
        need = _chips_needed(gs, pid) - cs.flipped(p)
        gain = 1.2 if need > 0 else 0.15
        if k.startswith("start_"):
            gain += 1.4
        cost = {"water": _RES_VALUE["water"], "spice": _RES_VALUE["spice"],
                "solari": 2 * _RES_VALUE["solari"], "swords": 1.4, "start_sword": 0.7,
                "persuasion": 1.6, "acquire": 0.0, "start_acquire": 0.0,
                "troops": 1.6}.get(k, 1.0)
        if k in ("swords", "start_sword"):
            # swords that would not change the Conflict outcome are free
            cost *= 0.5 if gs.troops_in_conflict.get(pid, 0) == 0 else 1.0
        return gain - cost
    if kind == "stoneburner":
        if not cs.in_reveal(pid):
            return -1.0
        P = gs.persuasion_pool.get(pid, 0)
        buyable = [c for c in gs.imperium_row if gs.row_cost(pid, c) <= P]
        return 0.3 if P >= 4 and not buyable else -0.6
    if kind == "qizara":
        return _RES_VALUE["troops"] - _RES_VALUE["solari"] + 0.1
    if kind == "bury":
        from src.ai.agents import _trash_value
        return _trash_value(gs, pid, arg) + 0.9
    if kind == "fremkites":
        return 0.2 if arg == "deploy" else -0.4
    if kind == "mission":
        return 9.0
    if kind == "edict13":
        return -0.5
    return 0.0


def cs_effect_value(gs, pid: int, eff: Dict) -> float:
    """Extra value of the cs_* keys of an effect (choice options)."""
    v = 0.0
    p = gs.players[pid]
    if "cs_draft_pick" in eff or "cs_keep_pick" in eff:
        name = eff.get("cs_draft_pick") or eff.get("cs_keep_pick")
        pool = list(getattr(p, "cs_looking", []))
        if gs.cs.draft:
            pool += gs.cs.draft["packs"].get(pid, [])
        card = next((c for c in pool if c.name == name), None)
        if card is not None:
            v += draft_value(gs, pid, card)
    if "cs_flip_free" in eff:
        i = int(eff["cs_flip_free"])
        k = p.cs_chips[i]["kind"] if i < len(p.cs_chips) else ""
        v += 1.1 + (2.0 if k.startswith("start_") else 0.0)
    if "cs_keep_use" in eff:
        v += 3.0
    if "cs_saint_alia" in eff:
        v += 0.25 * _rounds_left(gs)
    if "cs_give_influence" in eff:
        v -= 1.2
    if "cs_ghola" in eff:
        from src.ai.agents import _card_effect_value
        card = next((c for c in gs.imperium_row if c.name == eff["cs_ghola"]), None)
        if card is not None:
            v += sum(_card_effect_value(gs, pid, e) for e in card.agent_effects or [])
    if "cs_recall_at" in eff:
        v += 2.5
    if "cs_lose_troops" in eff:
        v -= 0.8 * eff["cs_lose_troops"]
    if "cs_spend_swords" in eff:
        v -= 0.6 * eff["cs_spend_swords"]
    return v
