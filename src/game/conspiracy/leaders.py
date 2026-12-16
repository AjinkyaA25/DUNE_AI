"""
The six Dune: Imperium - Conspiracy Leaders (read from the card images on
dunecardshub.com; rulebook clarifications p.14).

Alia Atreides (House Atreides)
  Cult Leader: start with two fewer troops in your garrison.
               Round Start: gain a troop and add it to the Conflict.
  Signet - Saint Alia, choose one:
     * lose one of your troops -> 1 water
     * pay 1 spice -> for the rest of the game all your cards are Bene
       Gesserit cards (Alia token flipped)
     * with 2+ Conspiracy cards in play: pay 1 Solari -> 1 Intrigue
Count Gorlu Synoche (House Synoche)
  Fierce Warriors: Reveal Turn: +1 sword.          (rules.Conspiracy.on_reveal)
  Signet - Honorable Reputation: +1 influence with a Faction where you have none.
Edric
  Strange Form: start with no water and without Signet Ring in your deck.
  Hungry for Spice: whenever you gain 3+ spice in a single turn: Conspiracy
                    icon + draw a card.
  Extensive Plans: before the draft, look at the top 3 Conspiracy cards, keep
                   one, the others to the bottom. (rules.start_draft)
Hayt
  Remembering the Past: reach 2 Emperor influence -> draw; reach 2 Spacing
                        Guild influence -> draw.
  Mentat: whenever you reveal your Signet Ring: 1 Solari.
  Signet - Ghola: as you play it, you may copy the Agent box of an Imperium
                  Row card costing 2 or less, OR pay 2 Solari to copy one
                  costing 5 or less. (A copied ongoing box lasts while the
                  Ring is in front of you. FAQ: copying a Graft card means
                  the Ring is grafted to another card from your hand.)
Sand Spider
  Unpredictable: Reveal Turn: retreat two of your troops -> Conspiracy icon.
  Signet - Sand Torpedo: put your Sand Torpedo in the Conflict (a unit worth
           1 strength); any Conflict reward you earn while it is there gets
           +1 spice.
Scytale
  Tleilaxu Servant: the first time each round you send an Agent using grafted
                    cards: 1 Solari.                (rules.on_agent_placed)
  Means to an End: (Reveal turn) spend 2 swords -> 1 spice and trash a card.
  Signet - Face Dance: as you play it you may give it Graft; if grafted:
           place a Spy.            (GameState.can_graft lets the Ring graft)
"""
from __future__ import annotations

from typing import List

from src.game.effects import EffectResolver
from src.game.leader.leader import Leader

FACTIONS = ("emperor", "spacing_guild", "bene_gesserit", "fremen")
FNAME = {"emperor": "Emperor", "spacing_guild": "Spacing Guild",
         "bene_gesserit": "Bene Gesserit", "fremen": "Fremen"}


def _fx(p, gs, eff) -> None:
    EffectResolver.resolve_single_effect(dict(eff), p, gs)


def _choose(p, gs, prompt: str, opts: List, may: bool = False, kind: str = "leader") -> None:
    from src.game.choices import affordable
    opts = [o for o in opts if affordable(gs, p, o[2])]
    if may:
        opts.append(("decline", "Decline", {}))
    real = [o for o in opts if o[0] != "decline"]
    if not real:
        return
    if len(opts) == 1:
        _fx(p, gs, opts[0][2])
        return
    gs.add_pending_choice(p.id, kind, prompt, opts)


# --- Alia Atreides -----------------------------------------------------------
def alia_setup(p, gs):
    n = min(2, p.troops_garrison)
    p.troops_garrison -= n
    p.troops_supply += n


def alia_round_start(p, gs):
    _fx(p, gs, {"cs_troop_to_conflict": 1})


def alia_signet(p, gs):
    opts = []
    if p.troops_garrison + gs.troops_in_conflict.get(p.id, 0) >= 1:
        opts.append(("water", "Lose one of your troops -> 1 water",
                     {"cs_lose_troops": 1, "water": 1}))
    if not p.cs_all_bene:
        opts.append(("saint", "Pay 1 spice: for the rest of the game all your cards are "
                              "Bene Gesserit cards", {"_pay": {"spice": 1}, "cs_saint_alia": 1}))
    if gs.cs is not None and gs.cs.cards_in_play(p) >= 2:
        opts.append(("intrigue", "Pay 1 Solari -> 1 Intrigue",
                     {"_pay": {"solari": 1}, "intrigue": 1}))
    _choose(p, gs, "Saint Alia: choose one", opts)


# --- Count Gorlu Synoche -----------------------------------------------------
def gorlu_signet(p, gs):
    opts = [(f, f"+1 {FNAME[f]} influence", {f"influence_{f}": 1})
            for f in FACTIONS if p.influence[f] == 0]
    _choose(p, gs, "Honorable Reputation: gain 1 influence where you have none", opts)


# --- Edric -------------------------------------------------------------------
def edric_deck_setup(p, gs):
    card = next((c for c in p.deck + p.hand if c.name == "Signet Ring"), None)
    if card is not None:
        (p.deck if card in p.deck else p.hand).remove(card)


def edric_setup(p, gs):
    p.water = 0


def edric_after_step(p, gs):
    """Hungry for Spice: 3+ spice gained in one of his turns."""
    st = p.leader.state
    serial = getattr(p, "turn_serial", 0)
    got = getattr(p, "spice_gained_this_turn", 0)
    if st.get("hungry_serial") != serial:
        st.update(hungry_serial=serial, hungry_acc=0, hungry_done=False, hungry_seen=0)
    delta = got - st.get("hungry_seen", 0)
    st["hungry_seen"] = got
    if delta > 0 and gs.in_own_turn(p.id):
        st["hungry_acc"] = st.get("hungry_acc", 0) + delta
    if st["hungry_acc"] >= 3 and not st.get("hungry_done"):
        st["hungry_done"] = True
        log = getattr(gs, "leader_log", None)
        if log is not None:
            log.append((p.id, p.leader.name, "hungry_for_spice"))
        _fx(p, gs, {"cs_conspiracy": 1, "draw": 1})


# --- Hayt --------------------------------------------------------------------
def hayt_influence_2(p, gs, faction):
    if faction in ("emperor", "spacing_guild"):
        _fx(p, gs, {"draw": 1})


def hayt_reveal(p, gs):
    if any(c.name == "Signet Ring" for c in p.hand):     # Mentat
        _fx(p, gs, {"solari": 1})


def hayt_ghola_options(p, gs, graft_only: bool = False, no_graft: bool = False):
    """Imperium Row cards Hayt's Ghola can copy: cost 2 or less free, 5 or less
    for 2 Solari. Costs are what the row costs this player (FAQ: Unlock
    Memories lowers them)."""
    opts, seen = [], set()
    for c in gs.imperium_row:
        if c.name in seen or not c.agent_effects and not getattr(c, "cs_ongoing", None):
            continue
        g = bool(getattr(c, "cs_graft", False))
        if graft_only and not g or no_graft and g:
            continue
        seen.add(c.name)
        cost = gs.row_cost(p.id, c)
        if cost <= 2:
            opts.append((f"copy:{c.name}", f"Copy the Agent box of {c.name}",
                         {"cs_ghola": c.name}))
        elif cost <= 5 and p.solari >= 2:
            opts.append((f"copy:{c.name}", f"Pay 2 Solari: copy the Agent box of {c.name}",
                         {"_pay": {"solari": 2}, "cs_ghola": c.name}))
    return opts


def hayt_signet(p, gs):
    """Ghola. FAQ: copying a card with Graft means the Ring must be grafted to
    another card from your hand - so a Graft card can only be copied when the
    Ring was played grafted, and a Ring grafted to a card without Graft must
    copy a Graft card (that is what let it be grafted)."""
    cards = list(getattr(p, "cs_played_now", None) or [])
    grafted = bool(getattr(p, "cs_grafted_this_turn", False)) and len(cards) == 2
    partner = next((c for c in cards if c.name != "Signet Ring"), None) if grafted else None
    if not grafted:
        opts = hayt_ghola_options(p, gs, no_graft=True)
        _choose(p, gs, "Ghola: copy the Agent box of an Imperium Row card", opts, may=True)
    elif getattr(partner, "cs_graft", False) or gs.cs.graft_any(p.id):
        opts = hayt_ghola_options(p, gs)
        _choose(p, gs, "Ghola: copy the Agent box of an Imperium Row card", opts, may=True)
    else:
        opts = hayt_ghola_options(p, gs, graft_only=True)
        _choose(p, gs, "Ghola: copy the Agent box of a Graft card (your Ring is grafted)", opts)


# --- Sand Spider -------------------------------------------------------------
def spider_reveal_done(p, gs):
    if gs.troops_in_conflict.get(p.id, 0) >= 2:
        _fx(p, gs, {"retreat_for": {"min": 2, "max": 2, "reward": {"cs_conspiracy": 1}}})


def spider_signet(p, gs):
    if gs.current_conflict is None or p.cs_torpedo_round == gs.round:
        return
    p.cs_torpedo_round = gs.round
    gs.duncan_in_conflict = dict(getattr(gs, "duncan_in_conflict", {}))
    gs.duncan_in_conflict[p.id] = 1          # a unit worth 1 strength (like Duncan)
    gs.update_combat_strength(p.id)


# --- Scytale -----------------------------------------------------------------
def scytale_reveal_done(p, gs):
    if gs.swords_this_reveal.get(p.id, 0) >= 2:
        _choose(p, gs, "Means to an End: spend 2 swords -> 1 spice and trash a card",
                [("spend", "Spend 2 swords -> 1 spice + trash a card",
                  {"cs_spend_swords": 2, "spice": 1, "trash": 1})], may=True)


def scytale_signet(p, gs):
    if getattr(p, "cs_grafted_this_turn", False):
        _fx(p, gs, {"spy": 1})


def create_conspiracy_leaders() -> List[Leader]:
    L = Leader
    out = [
        L("Alia Atreides", 2, on_setup=alia_setup, on_round_start=alia_round_start,
          signet=alia_signet),
        L("Count Gorlu Synoche", 1, signet=gorlu_signet),
        L("Edric", 2, on_deck_setup=edric_deck_setup, on_setup=edric_setup,
          on_after_step=edric_after_step),
        L("Hayt", 3, on_influence_2=hayt_influence_2, on_reveal=hayt_reveal,
          signet=hayt_signet),
        L("Sand Spider", 2, on_reveal_done=spider_reveal_done, signet=spider_signet),
        L("Scytale", 3, on_reveal_done=scytale_reveal_done, signet=scytale_signet),
    ]
    for ld in out:
        ld.notes = "Conspiracy"
    return out


CONSPIRACY_LEADER_NAMES = [ld.name for ld in create_conspiracy_leaders()]
