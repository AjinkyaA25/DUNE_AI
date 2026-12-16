"""
Card and conflict definitions for Dune Imperium: Uprising.

STARTER + IMPERIUM cards use the REAL Uprising names, costs, access icons, tags,
persuasion and swords (verified against the card images / rulebook).  Conditional
"card text" effects are modelled approximately — each such card carries a `notes`
string describing what was simplified.  See src/data/uprising_cards.json for the
source extraction.

Conflicts, contracts and intrigue are still placeholder data (a later pass).
"""
from __future__ import annotations
from typing import Dict, List

from src.game.cards.card import Card, CardType, AccessSymbol, CardTag
from src.game.combat.conflict import Conflict, BattleIcon
from src.game.intrigue.intrigue import IntrigueCard, IntrigueTiming
from src.game.gameState import GameState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _c(name: str, card_type: CardType = CardType.IMPERIUM, cost: int = 0) -> Card:
    return Card(name, card_type, cost)


_ACCESS = {
    "city": AccessSymbol.CITY, "desert": AccessSymbol.DESERT,
    "landsraad": AccessSymbol.LANDSRAAD, "emperor": AccessSymbol.EMPEROR,
    "spacing_guild": AccessSymbol.SPACING, "bene_gesserit": AccessSymbol.BENE,
    "fremen": AccessSymbol.FREMEN, "spy": AccessSymbol.SPY,
}
_TAG = {
    "emperor": CardTag.EMPEROR, "spacing_guild": CardTag.SPACING_GUILD,
    "bene_gesserit": CardTag.BENE_GESSERIT, "fremen": CardTag.FREMEN,
}


def _make(name, cost, ctype, access=(), tags=(), agent=None, reveal=None,
          persuasion=0, swords=0, acquire=None, trash=None, notes="") -> Card:
    c = _c(name, ctype, cost)
    for a in access:
        c.add_access_symbol(_ACCESS[a])
    for t in tags:
        c.add_tag(_TAG[t])
    if agent:
        c.agent_effects = [dict(agent)]
    reveal = dict(reveal or {})
    res = {k: reveal.pop(k) for k in ("solari", "spice", "water") if k in reveal}
    if res:
        c.reveal_resources = res
    if reveal:
        c.reveal_effects = [reveal]
    c.persuasion = persuasion
    c.swords = swords
    if acquire:
        c.acquire_effects = [dict(acquire)]
    if trash:
        c.trash_effects = [dict(trash)]
    if notes:
        c.notes = notes
    return c


# ---------------------------------------------------------------------------
# Starter deck  (10 cards — each player receives an identical copy)
# ---------------------------------------------------------------------------

def create_starter_cards() -> List[Card]:
    """The real 10-card Uprising starting deck (rulebook component list)."""
    S = CardType.STARTER
    cards: List[Card] = []
    cards += [_make("Convincing Argument", 0, S, persuasion=2) for _ in range(2)]
    cards += [_make("Dagger", 0, S, access=["landsraad"], swords=1) for _ in range(2)]
    cards += [_make("Dune, the Desert Planet", 0, S, access=["desert"], persuasion=1)
              for _ in range(2)]
    cards.append(_make("Diplomacy", 0, S,
                       access=["emperor", "spacing_guild", "bene_gesserit", "fremen"],
                       persuasion=1))
    cards.append(_make("Reconnaissance", 0, S, access=["city"], persuasion=1))
    cards.append(_make("Seek Allies", 0, S,
                       access=["emperor", "spacing_guild", "bene_gesserit", "fremen"],
                       agent={"trash_self": 1},
                       notes="Agent: trash this card (deck thinning)."))
    # Signet Ring's agent box triggers the Leader's Signet ability (GameState hook).
    cards.append(_make("Signet Ring", 0, S, access=["landsraad", "city", "desert"],
                       persuasion=1))
    return cards  # 10 cards


# ---------------------------------------------------------------------------
# Imperium deck — the real 58 Uprising Imperium cards.
# Effects use the standard effect-dict vocabulary + approximate condition keys
# (if_fremen_bond, if_spy_recalled, if_agent_to_maker, if_tag_other_<t>,
#  if_influence_<f>_<n>, if_alliance_<f>, if_any_alliance, if_contracts_<n>,
#  if_councilor, if_swordmaster, if_faction_agent, if_spies_<n>).
# `notes` flags anything simplified from the printed text.
# ---------------------------------------------------------------------------

I = CardType.IMPERIUM
R = CardType.RESERVE


def create_imperium_cards() -> List[Card]:
    m = _make
    cards = [
        m("Arrakis Revolt", 6, I, access=["city"], tags=["fremen"],
          agent={"if_hooks": {"pay_spice_spawn_sandworm": 2}}, persuasion=1, swords=3,
          notes="Agent: if you have Maker Hooks, you MAY spend 2 spice to summon a "
                "sandworm and (optionally) detonate the Shield Wall. Auto-taken when "
                "affordable + a Conflict is up; wall broken only if the Conflict is "
                "at a protected location."),
        m("Bene Gesserit Operative", 3, I, access=["bene_gesserit"], tags=["bene_gesserit"],
          agent={"spy": 1}, persuasion=1, reveal={"if_spies_2": {"persuasion": 2}}),
        m("Branching Path", 3, I, access=["bene_gesserit", "city"], tags=["bene_gesserit"],
          agent={"if_alliance_bene_gesserit":
                 {"trash_intrigue_for": {"spice": 2, "intrigue": 1}}}, persuasion=2),
        m("Calculus of Power", 3, I, access=["city", "spy"], tags=["emperor"],
          agent={"trash": 1}, persuasion=2,
          reveal={"if_tag_other_emperor": {"swords": 3}},
          notes="Reveal swords require trashing an Emperor card in play — approximated "
                "as: another Emperor card in play."),
        m("Captured Mentat", 5, I, access=["landsraad", "desert"],
          agent={"discard_then": {"draw": 1, "intrigue": 1}}, persuasion=1,
          reveal={"influence_swap": 1},
          notes="Agent: MAY discard a card to draw a card + gain an Intrigue "
                "(accept/decline choice). Reveal: lose 1 Influence on any Faction, "
                "gain 1 on any Faction (same Faction allowed); auto-chosen to "
                "reallocate a wasted cube, else no-op."),
        m("Cargo Runner", 3, I, access=["landsraad", "city", "desert"], tags=["spacing_guild"],
          agent={"if_contracts_2": {"draw": 1}, "if_contracts_4": {"draw": 1}},
          persuasion=1),
        m("Chani, Clever Tactician", 5, I, access=["fremen", "city", "desert"], tags=["fremen"],
          agent={"if_units_in_conflict_3": {"intrigue": 1}}, persuasion=2,
          reveal={"if_fremen_bond": {"persuasion": 2}, "chani_retreat": 1},
          notes="Reveal: 2 persuasion with a Fremen bond; also MAY retreat 2 "
                "troops from the Conflict for 4 swords, only when you'd still "
                "have a unit left in the Conflict afterward (else the swords "
                "would fizzle, so it's skipped)."),
        m("Corrinth City", 6, I, access=["emperor", "landsraad"], tags=["emperor"],
          agent={"discard_pay_vp": {"discard": 2, "solari": 5, "vp": 1}}, persuasion=0,
          reveal={"hc_seat_or_solari": 5},
          notes="Agent: MAY discard 2 cards + spend 5 solari -> 1 VP (accept/decline). "
                "Reveal: gain 5 solari, OR spend 5 solari to take a High Council seat "
                "(auto: takes the seat if you have none and can pay)."),
        m("Covert Operation", 3, I, access=["spy"],
          agent={"opponents_discard": 1}, reveal={"spy": 2}),
        m("Dangerous Rhetoric", 3, I, access=["landsraad", "spy"],
          agent={"influence_any": 1, "trash_self": 1}, persuasion=1, swords=1,
          notes="Agent: gain 1 Influence with a Faction of your choice, then trash this card."),
        m("Delivery Agreement", 5, I, access=["city"], tags=["spacing_guild"],
          agent={"discard_then": {"contract": 1}}, persuasion=0,
          reveal={"choose_by_contracts": {"n": 4, "yes": {"vp": 1}, "no": {"spice": 1}}},
          notes="No reveal persuasion. Reveal: gain 1 spice, OR — if you have "
                "completed 4+ contracts — 1 VP instead (auto-takes the VP). "
                "Agent: MAY discard a card to take a contract."),
        m("Desert Power", 6, I, access=["desert"], tags=["fremen"],
          agent={"if_agent_to_maker": {"spice": 2}}, persuasion=0,
          reveal={"worm_or_persuasion": {"persuasion": 2, "water": 1, "sandworm": 1}},
          notes="Reveal: gain 2 persuasion, OR — with Maker Hooks — spend 1 water "
                "to summon a sandworm into the Conflict (needs the Shield Wall down "
                "/ Conflict not behind it). Worm auto-taken only when already "
                "committed to that Conflict, else the 2 persuasion."),
        m("Desert Survival", 2, I, access=["desert"], tags=["fremen"],
          agent={"trash": 1}, persuasion=1, swords=1),
        m("Double Agent", 3, I, access=["landsraad", "city", "desert"],
          tags=["emperor", "spacing_guild"],
          agent={"spy_special": 1}, persuasion=1, swords=1,
          notes="'Spy on the space you visited' approximated as a free special Spy placement."),
        m("Ecological Testing Station", 3, I, access=["fremen", "city"], tags=["fremen"],
          agent={"pay_then": {"cost": {"water": 2}, "draw": 2}},
          persuasion=1, reveal={"if_fremen_bond": {"water": 1}},
          notes="Agent: MAY spend 2 water to draw 2 cards (auto-taken when you "
                "have 2+ water). Reveal: 1 persuasion, +1 water if Fremen bond."),
        m("Fedaykin Stilltent", 2, I, access=["desert"], tags=["fremen"],
          agent={"if_agent_to_maker": {"troops": 1}}, reveal={"water": 1}),
        m("Guild Envoy", 3, I,
          access=["emperor", "spacing_guild", "bene_gesserit", "fremen"], tags=["spacing_guild"],
          agent={"discard_then_if_sg": {"draw": 2}}, persuasion=1,
          notes="Agent: mandatory — discard a card; if it was a Spacing Guild "
                "card, draw 2 cards (auto-discards a spare SG card to earn this)."),
        m("Guild Spy", 3, I, access=["spy", "spacing_guild"], tags=["spacing_guild"],
          agent={"discard_then": {"draw": 1}}, persuasion=2, acquire={"spy": 1},
          notes="Acquire: place a Spy. Agent modelled as 'MAY discard a card to "
                "draw a card'; the printed upgrade — if you discarded a Spacing "
                "Guild card this turn, draw a card + gain an Intrigue instead — "
                "needs discard-tracking, not modelled. Reveal: 2 persuasion; the "
                "printed bonus (if you acquired The Spice Must Flow this Reveal "
                "turn, +1 influence with each Faction whose post holds your Spy) "
                "is not modelled."),
        m("Hidden Missive", 2, I, access=["landsraad"], tags=["bene_gesserit"],
          agent={"if_influence_bene_gesserit_2": {"troops": 1, "draw": 1}},
          persuasion=1, swords=1),
        m("Imperial Spymaster", 2, I, access=["emperor", "spy"], tags=["emperor"],
          agent={"if_spy_recalled": {"intrigue": 1}}, persuasion=1, swords=1),
        m("In High Places", 5, I, access=["emperor", "bene_gesserit"],
          tags=["emperor", "bene_gesserit"], acquire={"spy": 1},
          agent={"if_tag_other_bene": {"spy": 1, "draw": 1}},
          persuasion=2,
          reveal={"recall_spies_persuasion": {"count": 2, "persuasion": 3}},
          notes="Acquire: place a Spy. Agent: with another Bene Gesserit card in "
                "play, gain a Spy + draw a card. Reveal: 2 persuasion, plus MAY "
                "recall 2 Spies this turn for +3 persuasion (5 total); auto-taken "
                "when 2+ Spies are on the board."),
        m("Interstellar Trade", 7, I, access=["landsraad", "city", "desert"],
          tags=["spacing_guild"], acquire={"contract": 1},
          agent={"influence_any": 1},
          reveal={"persuasion_per_contract": 1},
          notes="Acquire: take a contract. Agent: gain 1 Influence with a "
                "Faction of your choice (? influence icon). Reveal: 1 persuasion "
                "per completed contract (no other reveal effect)."),
        m("Junction Headquarters", 6, I,
          access=["landsraad", "city", "desert"], tags=["spacing_guild"],
          agent={"if_alliance_spacing_guild":
                 {"trash_intrigue_for": {"pay_then": {"cost": {"spice": 2}, "vp": 1}}}},
          reveal={"persuasion": 1, "water": 1, "troops": 1},
          notes="Agent: with the Spacing Guild Alliance, MAY trash an Intrigue "
                "card and spend 2 spice to gain 1 VP."),
        m("Leadership", 5, I, access=["desert", "fremen"], tags=["fremen"],
          agent={"draw_per_sandworm_in_conflict": 1}, persuasion=2, swords=1,
          reveal={"swords_per_other_revealed_card": 1},
          notes="Agent: draw 1 per sandworm you have in the Conflict. Reveal: "
                "2 persuasion + 1 sword, +1 more sword per other card revealed."),
        m("Long Live the Fighters", 7, I, access=["fremen", "city"], tags=["fremen"],
          agent={"look_top3_draw_discard_trash": 1}, persuasion=2, swords=3,
          notes="Agent: look at top 3 of your deck — draw 1, discard 1, trash 1 "
                "(all mandatory; auto keeps the strongest / trashes the weakest)."),
        m("Maker Keeper", 2, I, access=["city"], tags=["bene_gesserit", "fremen"],
          agent={"if_influence_bene_gesserit_2": {"water": 1},
                 "if_influence_fremen_2": {"spice": 1}},
          persuasion=2),
        m("Maula Pistol", 3, I, access=["city", "desert"], tags=["fremen"],
          agent={"draw": 1}, persuasion=1, swords=1),
        m("Northern Watermaster", 3, I, access=["city"], tags=["fremen"],
          agent={"water": 1}, persuasion=1, reveal={"if_fremen_bond": {"spice": 2}}),
        m("Overthrow", 8, I,
          access=["emperor", "spacing_guild", "bene_gesserit", "fremen"],
          agent={"if_faction_agent": {"influence_faction_visited": 2}},
          persuasion=2, swords=2, reveal={"troops": 1}, acquire={"intrigue": 1},
          notes="Agent: gain 2 influence with the Faction whose space you visited "
                "(the space's normal +1 still applies). Acquire: gain an Intrigue."),
        m("Paracompass", 4, I, access=["city"],
          agent={"solari": 2, "if_influence_bene_gesserit_2": {"draw": 1}},
          reveal={"if_councilor": {"persuasion": 2,
                                   "if_swordmaster": {"persuasion": 1}}},
          notes="Agent: 2 solari, +1 draw if 2+ Bene Gesserit influence. Reveal: "
                "with a High Council seat, 2 persuasion (+1 more if you also have "
                "your Swordmaster)."),
        # Prepare the Way is a RESERVE stack in Uprising, not in the Imperium
        # deck — see create_reserve_prepare_the_way().
        m("Price is No Object", 6, I, access=["emperor", "bene_gesserit"],
          tags=["emperor", "bene_gesserit"],
          agent={"acquire_with_solari": {"max_cost": 9}},
          persuasion=2, reveal={"solari": 2}, acquire={"solari": 2},
          notes="Agent: MAY acquire a card by paying Solari equal to its cost "
                "instead of Persuasion — this includes the reserve stacks (9 "
                "solari for The Spice Must Flow, 2 for Prepare the Way), not "
                "just the Imperium Row. Only auto-buys when a card clearly "
                "clears a quality bar; buying nothing is often correct. "
                "Reveal: 2 persuasion + 2 solari. Acquire: gain 2 solari."),
        m("Priority Contracts", 6, I, access=["landsraad", "desert"], tags=["spacing_guild"],
          agent={"contract": 1}, persuasion=0,
          reveal={"choose_one": {"prompt": "Priority Contracts", "may": False, "options": [
              {"label": "2 spice", "effect": {"spice": 2}},
              {"label": "Trash this card -> 1 VP (4+ completed contracts)",
               "effect": {"_need_contracts": 4, "_trash_in_play": "Priority Contracts", "vp": 1}}]}},
          notes="No reveal persuasion. Reveal: 2 spice, OR with 4+ completed "
                "contracts: trash this card -> 1 VP (the player's choice)."),
        m("Public Spectacle", 4, I, access=["spy"], tags=["emperor"],
          agent={"if_spy_recalled": {"influence_any": 1}}, persuasion=1,
          reveal={"spy": 1}),
        m("Rebel Supplier", 3, I, access=["city"], tags=["fremen"],
          agent={"if_spy_recalled": {"troops": 2}}, persuasion=0, swords=1,
          reveal={"spice": 1}),
        m("Reliable Informant", 2, I, access=["spacing_guild"], tags=["spacing_guild"],
          agent={"spy_posts": {"count": 1, "posts": ["Emperor Post",
                 "Bene Gesserit Post", "Fremen Post"]}},
          persuasion=1, reveal={"solari": 1},
          notes="Agent: place a Spy on the Emperor, Bene Gesserit, or Fremen "
                "observation post only. Reveal: 1 persuasion + 1 solari."),
        m("Sardaukar Coordination", 4, I, access=["emperor", "landsraad"], tags=["emperor"],
          agent={"deploy_recruited": 1}, persuasion=2,
          reveal={"swords_per_emperor_card": 1},
          notes="Agent: MAY deploy any number of troops you recruited this turn "
                "to the Conflict (no cap). Reveal: 2 persuasion, +1 sword per "
                "Emperor card in play if you have another Emperor card besides this one."),
        m("Sardaukar Soldier", 1, I, access=["city"], tags=["emperor"],
          persuasion=1, swords=1, trash={"intrigue": 1},
          notes="When trashed: gain 1 Intrigue card."),
        m("Shishakli", 4, I, access=["city", "desert"], tags=["fremen"],
          agent={"trash_then": {"draw": 1}}, swords=2,
          reveal={"if_fremen_bond": {"influence_fremen": 1}},
          notes="Agent: MAY trash a card; if you do, draw a card."),
        m("Smuggler's Harvester", 1, I, access=["desert"], tags=["spacing_guild"],
          agent={"if_agent_to_maker": {"spice": 1}}, persuasion=1),
        m("Smuggler's Haven", 4, I, access=["spacing_guild", "desert"], tags=["spacing_guild"],
          agent={"pay_then": {"cost": {"spice": 4}, "vp": 1}},
          persuasion=1, reveal={"if_spy_at_maker_post": {"spice": 2}},
          notes="Agent: MAY convert 4 spice into 1 VP (accept/decline choice). "
                "Reveal: 1 persuasion, +2 spice if you have a Spy on a post that "
                "borders a Maker board space."),
        m("Southern Elders", 4, I, access=["bene_gesserit", "fremen"],
          tags=["bene_gesserit", "fremen"],
          agent={"if_tag_other_bene": {"troops": 2}},
          reveal={"water": 1, "if_fremen_bond": {"persuasion": 2}}),
        m("Space-Time Folding", 1, I, access=["spacing_guild"], tags=["spacing_guild"],
          agent={"discard_then_sg": {"base": {"draw": 1}, "sg_bonus": {"draw": 1}}},
          persuasion=1,
          notes="Agent: MAY discard a card to draw a card; if the discarded card "
                "was a Spacing Guild card, draw 1 extra (auto-discards a spare "
                "Guild card when one is in hand)."),
        m("Spacing Guild's Favor", 5, I, access=["spacing_guild", "desert"],
          tags=["spacing_guild"], agent={"draw": 1}, persuasion=2,
          reveal={"pay_then": {"cost": {"spice": 3}, "influence_choice": 1}},
          notes="Reveal: 2 persuasion, plus MAY spend 3 spice for 1 influence "
                "with a Faction of your choice."),
        m("Spy Network", 2, I, tags=["emperor", "spacing_guild"],
          acquire={"spy": 1}, persuasion=1,
          reveal={"if_spies_2": {"recall_spy_then": {"intrigue": 1}}},
          notes="No access icons (reveal-only card). Acquire: place a Spy. "
                "Reveal: 1 persuasion; with 2+ Spies on the board, MAY recall one "
                "for an Intrigue card."),
        m("Steersman", 8, I, access=["spacing_guild", "landsraad", "city", "desert"],
          tags=["spacing_guild"], acquire={"influence_spacing_guild": 1},
          agent={"draw": 1, "uplift": 1}, persuasion=2, reveal={"spice": 2},
          notes="Acquire: 1 Spacing Guild influence. Agent: draw a card and "
                "recall (uplift) one of your other Agents from the board."),
        m("Stilgar, the Devoted", 6, I, access=["city", "desert", "fremen"], tags=["fremen"],
          agent={"troops": 2},
          reveal={"if_tag_fremen": {"persuasion": 2}, "if_tag_fremen_count_2": {"persuasion": 2}},
          notes="Reveal: 2 persuasion per Fremen card in play — approximated as tiers."),
        m("Strike Fleet", 5, I, access=["spy"], acquire={"spy": 1},
          agent={"if_spy_recalled": {"troops": 3}}, persuasion=1, swords=3,
          notes="Acquire: place a Spy."),
        m("Subversive Advisor", 5, I, access=["spy"], acquire={"spy": 1},
          agent={"trash_self": 1,
                 "if_faction_agent": {"influence_faction_visited": 2}}, persuasion=1,
          notes="Acquire: place a Spy. Agent: a one-time Overthrow — trash this "
                "card, and (if you visited a Faction space) gain 2 influence with "
                "that Faction."),
        m("The Beast's Spoils", 3, I, access=["city"], tags=["emperor"],
          agent={"beast_spoils": 1}, swords=3,
          notes="Agent: one reward per distinct face-up battle icon among the "
                "Conflict cards you have won — Desert Mouse -> 1 spice, "
                "Crysknife -> trash a card, Ornithopter -> recruit 1 troop "
                "(Wild counts as all three)."),
        m("Thumper", 3, I, access=["desert"], tags=["fremen"],
          agent={"if_agent_to_maker": {"double_maker_bonus": 1}}, persuasion=1,
          reveal={"spice": 1},
          notes="Agent: doubles the accumulated bonus spice collected at a "
                "Maker space this turn (the board's own bonus is gained "
                "normally; Thumper adds that same amount again)."),
        m("Treacherous Maneuver", 5, I,
          access=["emperor", "spacing_guild", "bene_gesserit", "fremen"], tags=["emperor"],
          agent={"trash_pair_emperor_influence": 1},
          persuasion=1, reveal={"influence_emperor": 1},
          notes="Agent: you MAY trash Treacherous Maneuver and an Emperor card from "
                "your hand (your choice of which) to gain two influence instead of one "
                "with the Faction whose space you visited. Reveal: 1 persuasion + 1 "
                "Emperor influence."),
        m("Tread in Darkness", 4, I, access=["landsraad", "city", "desert"],
          tags=["bene_gesserit"],
          agent={"if_tag_other_bene": {"trash": 1, "draw": 1}}, persuasion=2, swords=1),
        m("Truthtrance", 4, I,
          access=["emperor", "spacing_guild", "bene_gesserit", "fremen"], tags=["bene_gesserit"],
          persuasion=1, notes="Confirmed: same as the Diplomacy starter card "
                              "(all-4-faction access, 1 persuasion), just with "
                              "a Bene Gesserit tag — no Intrigue-prediction text."),
        m("Undercover Asset", 2, I, access=["landsraad", "city", "desert"],
          tags=["emperor", "spacing_guild"],
          agent={"ignore_influence_gates": 1},
          reveal={"spy_or_swords": {"spy": 1, "swords": 2}},
          notes="Agent: ignore board-space Influence requirements this turn. "
                "Reveal: choose 1 Spy OR 2 swords (takes swords when contesting "
                "the Conflict, else the Spy)."),
        m("Unswerving Loyalty", 1, I, tags=["fremen"],
          persuasion=1,
          reveal={"troops": 1, "if_fremen_bond": {"deploy_or_retreat": 1}},
          notes="Reveal: 1 persuasion + 1 troop; with a Fremen bond, choose to "
                "deploy 1 troop OR retreat 1 troop."),
        m("Weirding Woman", 1, I, access=["city", "desert"], tags=["bene_gesserit"],
          agent={"if_tag_other_bene": {"return_self_to_hand": 1}}, persuasion=1, swords=1),
        m("Wheels Within Wheels", 2, I, access=["spy"], tags=["emperor", "spacing_guild"],
          agent={"if_influence_emperor_2": {"solari": 2},
                 "if_influence_spacing_guild_2": {"spice": 1}},
          persuasion=1, reveal={"spy": 1}),
    ]  # 57 imperium cards (Prepare the Way moved to a reserve stack)
    return cards


# ---------------------------------------------------------------------------
# Reserve cards — always available from their own stacks (NOT in the Imperium
# deck).  10 The Spice Must Flow, 8 Prepare the Way.  A trashed reserve card
# returns to its stack (GameState._to_trash), so the supply can recover.
# ---------------------------------------------------------------------------

def create_reserve_prepare_the_way(count: int = 8) -> List[Card]:
    return [_make("Prepare the Way", 2, CardType.RESERVE,
                  access=["landsraad", "city"], tags=["bene_gesserit"],
                  # card: "Bene Gesserit 2 Influence: draw a card" (was 1 solari)
                  agent={"if_influence_bene_gesserit_2": {"draw": 1}},
                  persuasion=2) for _ in range(count)]


def create_reserve_spice_must_flow(count: int = 10) -> List[Card]:
    return [_make("The Spice Must Flow", 9, CardType.RESERVE,
                  tags=["spacing_guild"], acquire={"vp": 1},
                  reveal={"spice": 1}) for _ in range(count)]


# ---------------------------------------------------------------------------
# Conflict deck — the REAL Uprising conflicts (from conflicts/tier 1-3 images).
#
# Names, battle icons and locations are read directly from the card art.
# Reward values are read from the art where legible and otherwise reconstructed
# in the standard Uprising style — treat the exact numbers as ~approximate.
#
# Deck construction (rulebook): shuffle the 4 Level I and take 1; shuffle the
# 10 Level II and take 5; shuffle the 4 Level III and take all 4.  Final deck
# top->bottom: [1 Level I][5 Level II][4 Level III]  -> a 10-round game.
# ---------------------------------------------------------------------------

_CR = BattleIcon.CRYSKNIFE
_DM = BattleIcon.DESERT_MOUSE
_OR = BattleIcon.ORNITHOPTER
_WILD = BattleIcon.WILD


def _cf(name, level, r1, r2, r3=None, icon=None, location=None):
    return Conflict(name=name, conflict_level=level, first_place_reward=r1,
                    second_place_reward=r2, third_place_reward=r3,
                    battle_icon=icon, location=location)


def conflict_level_1_pool() -> List[Conflict]:
    return [
        _cf("Skirmish (Crysknife)", 1,
            {"influence_any": 1}, {"spice": 1, "intrigue": 1}, {"spice": 1}, _CR),
        _cf("Skirmish (Desert Mouse)", 1,
            {"solari": 2}, {"solari": 3}, {"solari": 2}, _DM),
        _cf("Skirmish (Ornithopter)", 1,
            {"intrigue": 1, "solari": 1}, {"intrigue": 1, "solari": 2},
            {"intrigue": 1}, _OR),
        _cf("Skirmish (Wild)", 1,
            {"trash": 1}, {"water": 1, "solari": 1}, {"solari": 2}, _WILD),
    ]


def conflict_level_2_pool() -> List[Conflict]:
    return [
        _cf("Siege of Arrakeen", 2,
            {"control": True, "solari": 2, "troops": 2},
            {"solari": 4, "troops": 1}, {"solari": 3}, _CR, "Arrakeen"),
        _cf("CHOAM Security", 2,
            {"contract": 1, "troops": 1, "influence_spacing_guild": 1},
            {"water": 1, "solari": 2, "troops": 2},
            {"intrigue": 1, "troops": 1}, _CR),
        _cf("Secure Imperial Basin", 2,
            {"control": True, "spice": 2, "troops": 1},
            {"water": 2, "troops": 1}, {"water": 1, "troops": 1}, _DM, "Imperial Basin"),
        _cf("Protect the Sietches", 2,
            {"influence_fremen": 1, "water": 1, "troops": 1},
            {"spice": 3, "troops": 1}, {"spice": 2}, _DM),
        _cf("Shadow Contest", 2,
            {"influence_bene_gesserit": 1, "intrigue": 1},
            {"intrigue": 1, "spice": 1, "troops": 1},
            {"spice": 1, "troops": 1}, _OR),
        _cf("Spice Freighters", 2,
            {"influence_any": 1, "may_pay_spice_for_vp": {"cost": 3, "vp": 1}},
            {"spice": 1, "water": 1, "troops": 1},
            {"spice": 1, "troops": 1}, _CR),
        _cf("Seize Spice Refinery", 2,
            {"control": True, "spy": 1, "spice": 2, "troops": 1},
            {"intrigue": 1, "spice": 1, "troops": 1}, {"spice": 2}, _CR, "Spice Refinery"),
        _cf("Storms in the South", 2,
            {"spice": 2, "spy_special": 1},
            {"intrigue": 2, "solari": 2}, {"intrigue": 1, "solari": 2}, _WILD),
        _cf("Test of Loyalty", 2,
            {"influence_emperor": 1, "spy": 1, "solari": 2},
            {"solari": 4, "troops": 1}, {"solari": 3}, _OR),
        _cf("Trade Dispute", 2,
            {"contract": 1, "trash": 1, "water": 1},
            {"water": 1, "spice": 1, "trash": 1},
            {"water": 1, "troops": 1}, _DM),
    ]


def conflict_level_3_pool() -> List[Conflict]:
    return [
        _cf("Battle for Arrakeen", 3,
            {"vp": 1, "control": True,
             "may_recall_spies_for_vp": {"count": 2, "vp": 1}},
            {"intrigue": 1, "spice": 1, "solari": 3}, {"spice": 2, "solari": 2},
            _CR, "Arrakeen"),
        _cf("Battle for Imperial Basin", 3,
            {"vp": 1, "control": True,
             "may_pay_spice_for_vp": {"cost": 4, "vp": 1}},
            {"spice": 5}, {"spice": 3}, _OR, "Imperial Basin"),
        _cf("Battle for Spice Refinery", 3,
            {"vp": 1, "control": True,
             "may_pay_solari_for_vp": {"cost": 6, "vp": 1}},
            {"intrigue": 1, "spice": 3}, {"spice": 3}, _DM, "Spice Refinery"),
        _cf("Propaganda", 3,
            {"influence_any": 2},
            {"intrigue": 1, "spice": 3}, {"spice": 3}, _WILD),
    ]


def create_conflict_deck(rng=None) -> List[Conflict]:
    import numpy as _np
    r = rng or _np.random.default_rng()
    lvl1 = conflict_level_1_pool()
    lvl2 = conflict_level_2_pool()
    lvl3 = conflict_level_3_pool()
    r.shuffle(lvl1)
    r.shuffle(lvl2)
    r.shuffle(lvl3)
    return lvl1[:1] + lvl2[:5] + lvl3[:4]        # top -> bottom


# ---------------------------------------------------------------------------
# Intrigue deck — the real Uprising Intrigue cards (from intrigue_cards/ images).
# Names + timing read from the art; effects use the standard vocabulary +
# approximate keys (see src/game/effects.py). `notes`-worthy simplifications are
# in comments below. 3 Rise-of-Ix tech cards are excluded (engine has no Tech).
# ---------------------------------------------------------------------------

_PLOT = IntrigueTiming.PLOT
_COMBAT = IntrigueTiming.COMBAT
_END = IntrigueTiming.ENDGAME
_PC = (IntrigueTiming.PLOT, IntrigueTiming.COMBAT)
_PE = (IntrigueTiming.PLOT, IntrigueTiming.ENDGAME)
_CE = (IntrigueTiming.COMBAT, IntrigueTiming.ENDGAME)


_DETONATION = {"choose_one": {"prompt": "Detonation", "options": [
    {"label": "Break the Shield Wall", "effect": {"break_shield_wall": 1}},
    {"label": "Deploy up to 4 troops from your garrison", "effect": {"deploy_up_to": 4}}]}}


def create_intrigue_deck() -> List[IntrigueCard]:
    IC = IntrigueCard
    return [
        # ── Plot ────────────────────────────────────────────────────────────
        IC("Change Allegiances", _PLOT, [{"influence_swap": 1},
            {"pay_then": {"cost": {"spice": 3}, "influence_choice": 1}}]),
        IC("Sietch Ritual", _PLOT, [{"discard_then": {"influence_bene_or_fremen": 1}}]),
        IC("Unexpected Allies", _PLOT,
           [{"pay_then": {"cost": {"water": 2}, "break_shield_wall": 1, "sandworm": 1}}]),
        # Cunning: draw a card; you MAY also spend 1 spice to trash a card
        # (option A's draw == option B's draw, so folding them is exact).
        IC("Cunning", _PLOT, [{"draw": 1},
            {"pay_then": {"cost": {"spice": 1}, "trash": 1}}]),
        IC("Buy Access", _PLOT, [{"pay_then": {"cost": {"solari": 5}, "influence_choice": 2}}]),
        # Call to Arms: +1 troop whenever you acquire a card during your
        # Reveal turn this round (after playing it).
        IC("Call to Arms", _PLOT, [{"call_to_arms": 1}]),
        IC("Councilor's Ambition", _PLOT, [{"if_councilor": {"water": 2}}]),
        IC("Depart for Arrakis", _PLOT, [{"pay_then": {"cost": {"spice": 2}, "troops": 3}},
            {"if_influence_spacing_guild_3": {"draw": 1}}]),
        # Detonation: deploy up to 4 troops; MAY also break the Shield Wall
        # (optional wall-break icon). Two copies in the deck.
        IC("Detonation", _PLOT, [_DETONATION]),
        IC("Detonation", _PLOT, [_DETONATION]),
        # Distraction: "When you deploy three or more units to the Conflict in a
        # single turn: place a Spy (may share another player's post)".
        IC("Distraction", _PLOT, [{"if_units_deployed_3": {"spy_special": 1}}]),
        IC("Imperium Politics", _PLOT,
           [{"pay_then": {"cost": {"solari": 1}, "influence_emperor_or_spacing": 1}}]),
        IC("Inspire Awe", _PLOT,
           [{"acquire_free": {"max_cost": 3, "to_hand_if_sandworm": True}}]),
        IC("Intelligence Report", _PLOT, [{"draw": 1}, {"if_spies_2": {"draw": 1}}]),
        IC("Leverage", _PLOT, [{"solari": 1, "contract": 1}],
           condition={"gained_spice_this_turn": True}),
        IC("Manipulate", _PLOT, [{"manipulate": 1}]),
        IC("Market Opportunity", _PLOT, [{"market_convert": 1}]),
        IC("Mercenaries", _PLOT, [{"pay_then": {"cost": {"solari": 3}, "intrigue": 1, "troops": 2}}]),
        IC("Opportunism", _PLOT, [{"opportunism_vp": 1}]),
        IC("Poison Snooper", _PLOT, [{"peek_top": 1}]),
        # Seize Production references Sardaukar Commanders — a BLOODLINES
        # expansion mechanic, not base Uprising.  Excluded until Bloodlines.
        # IC("Seize Production", _PLOT, [{"solari": 2}]),
        IC("Shaddam's Favor", _PLOT, [{"troops": 1, "if_influence_emperor_3": {"solari": 3}}]),
        # Special Mission: place a Spy on a City post, OR recall a Spy for
        # 2 spice + optional wall-break.  Two copies.
        IC("Special Mission", _PLOT, [{"special_mission": 1}]),
        IC("Special Mission", _PLOT, [{"special_mission": 1}]),
        IC("Strategic Stockpiling", _PLOT,
           [{"pay_then": {"cost": {"spice": 5}, "vp": 1}},
            {"if_influence_fremen_3": {"pay_then": {"cost": {"water": 3}, "vp": 1}}}]),
        IC("Adaptive Tactics", _PLOT,
           [{"pay_then": {"cost": {"spice": 1}, "troops": 1, "grant_deploy": 1}}]),
        IC("Bribery", _PLOT, [{"pay_then": {"cost": {"solari": 2}, "influence_choice": 1}}]),
        # Coercive Negotiation: with 3+ units in the Conflict, look at the top
        # 3 RESERVE contracts and take one (not from the 2 face-up).
        IC("Coercive Negotiation", _PLOT,
           [{"if_units_in_conflict_3": {"take_contract_from_reserve": 3}}]),
        # Emperor's Invitation: draw a card, OR give the card you play this
        # round Emperor access.
        IC("Emperor's Invitation", _PLOT, [{"emperor_access_or_draw": 1}]),
        # False Orders: spy on a post bordering a space you have an Agent on and
        # bounce every OTHER player's Spy there (they re-place it normally).
        IC("False Orders", _PLOT, [{"false_orders": 1}]),
        # Honor Guard references Sardaukar Commanders — Bloodlines expansion.
        # IC("Honor Guard", _PLOT, [{"troops": 1}]),
        # Insider Information: recall a Spy -> draw + trash a card, OR ignore a
        # board space's Influence requirement this turn.
        IC("Insider Information", _PLOT, [{"choose_one": {"prompt": "Insider Information", "options": [
            {"label": "Recall a Spy -> draw a card and trash a card",
             "effect": {"_recall_spy": 1, "draw": 1, "trash": 1}},
            {"label": "Ignore Influence requirements on board spaces this turn",
             "effect": {"ignore_influence_gates": 1}}]}}]),
        # Sleeper Unit: pay 1 solari -> place a Spy, OR recall a Spy -> 2 troops.
        IC("Sleeper Unit", _PLOT, [{"choose_one": {"prompt": "Sleeper Unit", "options": [
            {"label": "Pay 1 solari -> place a Spy", "effect": {"_pay": {"solari": 1}, "spy": 1}},
            {"label": "Recall a Spy -> 2 troops", "effect": {"_recall_spy": 1, "troops": 2}}]}}]),
        # ── Combat ──────────────────────────────────────────────────────────
        IC("Questionable Methods", _COMBAT, [{"swords": 1, "lose_influence_for": {"swords": 4}}]),
        IC("Devour", _COMBAT, [{"swords": 2, "if_sandworm_in_conflict": {"swords": 2, "trash": 1}}]),
        IC("Find Weakness", _COMBAT, [{"swords": 2}, {"recall_spy_then": {"swords": 3}}]),
        IC("Go to Ground", _COMBAT,
           [{"retreat_for": {"min": 1, "max": 2, "reward": {"spy": 1}}}]),
        IC("Impress", _COMBAT, [{"swords": 2, "acquire_free": {"max_cost": 3}}]),
        IC("Reach Agreement", _COMBAT,
           [{"retreat_for": {"min": 1, "max": 2, "reward": {"contract": 1}}}]),
        IC("Return the Favor", _COMBAT, [{"swords": 1, "swords_per_friendship": 1}]),
        IC("Ripples in the Sand", _COMBAT, [{"swords": 3, "if_sandworm_in_conflict": {"intrigue": 1}}]),
        # Spice is Power: retreat 3 troops -> 3 spice (only if losing), OR spend
        # 3 spice -> 6 swords.
        IC("Spice is Power", _COMBAT, [{"choose_one": {"prompt": "Spice is Power", "options": [
            {"label": "Retreat 3 troops -> 3 spice", "effect": {"_retreat_n": 3, "spice": 3}},
            {"label": "Pay 3 spice -> 6 swords", "effect": {"_pay": {"spice": 3}, "swords": 6}}]}}]),
        IC("Spring the Trap", _COMBAT, [{"recall_spies_swords": {"count": 2, "swords": 7}}]),
        IC("Tactical Option", _COMBAT, [{"tactical_option": 1}]),
        IC("Desert Support", _COMBAT, [{"pay_then": {"cost": {"water": 1}, "swords": 5}}]),
        # ── Dual timing ─────────────────────────────────────────────────────
        # Plot / Combat cards are "one OR the other": the half that applies
        # follows when it is played.
        IC("Counterattack", _PC, [{"choose_by_combat": {
            "combat": {"if_opp_combat_intrigue": {"swords": 4}}, "else": {"deploy_up_to": 2}}}]),
        IC("Backed by CHOAM", _PC, [{"choose_by_combat": {
            "combat": {"if_contracts_2": {"swords": 4}},
            "else": {"lose_influence_for": {"solari": 4}}}}]),
        # Contingency Plan: Plot -> 2 solari; Combat -> 3 swords.  Three copies.
        IC("Contingency Plan", _PC, [{"choose_by_combat": {"combat": {"swords": 3},
                                                           "else": {"solari": 2}}}]),
        IC("Contingency Plan", _PC, [{"choose_by_combat": {"combat": {"swords": 3},
                                                           "else": {"solari": 2}}}]),
        IC("Contingency Plan", _PC, [{"choose_by_combat": {"combat": {"swords": 3},
                                                           "else": {"solari": 2}}}]),
        # Tenuous Bond: Plot -> influence swap; Combat -> 4 swords if you trashed
        # a 1+ persuasion card this round.
        IC("Tenuous Bond", _PC, [{"choose_by_combat": {
            "combat": {"trash_discard_for": {"min_cost": 1, "reward": {"swords": 4}}},
            "else": {"influence_swap": 1}}}]),
        # Grasp Arrakis: Combat -> 3 swords; Endgame -> 1 VP if you hold 2+
        # unmatched battle icons.
        IC("Grasp Arrakis", _CE, [{"choose_by_combat": {"combat": {"swords": 3}, "else": {}}},
            {"grasp_arrakis_endgame": 1}]),
        IC("Crysknife", _PE, [{"spice_or_match_icon": {"icon": "crysknife", "spice": 1}}]),
        IC("Desert Mouse", _PE, [{"spice_or_match_icon": {"icon": "desert_mouse", "spice": 1}}]),
        IC("Ornithopter", _PE, [{"spice_or_match_icon": {"icon": "ornithopter", "spice": 1}}]),
        # ── Endgame ─────────────────────────────────────────────────────────
        IC("CHOAM Profits", _END, [{"if_contracts_4": {"vp": 1}}]),
        IC("Secure Spice Trade", _END, [{"if_tsmf_2": {"vp": 1, "spice": 2}}]),
        IC("Shadow Alliance", _END, [{"if_shadow_alliance": {"vp": 1}}]),
    ]


# ---------------------------------------------------------------------------
# Full game setup
# ---------------------------------------------------------------------------

# Imperium cards printed twice (dunecardshub.com "(x2)"): Uprising 54 names /
# 69 cards, Bloodlines 26 / 32. The factories return one of each (feature
# indices are built from them); setup_game deals the second copy.
IMPERIUM_COPIES: Dict[str, int] = {n: 2 for n in (
    # Uprising
    "Bene Gesserit Operative", "Calculus of Power", "Desert Survival",
    "Double Agent", "Maker Keeper", "Maula Pistol", "Public Spectacle",
    "Rebel Supplier", "Sardaukar Coordination", "Smuggler's Harvester",
    "Spacing Guild's Favor", "Tread in Darkness", "Truthtrance",
    "Unswerving Loyalty", "Weirding Woman",
    # Bloodlines
    "Delivery Logistics", "Intelligence Training", "Ixian Ambassador",
    "Quash Rebellion", "Sandwalk", "Urgent Shigawire",
    # Uprising Intrigue (Contingency Plan x3, Detonation / Special Mission x2
    # are already dealt as separate cards)
    "Distraction",
)}

# Cards from other expansions (Rise of Ix, Immortality, base game) that the
# TTS mod's community pool added; out of the default deck (user, 2026-10-14:
# Uprising + Bloodlines + promo cards only). Dealt with community_pool=True.
NOT_UPRISING = frozenset((
    # Imperium (community pool)
    "Gene Manipulation", "High Priority Travel", "Imperial Bashar",
    "Imperial Shock Trooper", "Imperium Ceremony", "Keys to Power",
    "Local Fence", "Piter de Vries", "Satellite Ban", "Sietch Reverend Mother",
    "Smuggler's Thopter", "Spice Trader", "Stillsuit Manufacturer", "Truthsayer",
    # Intrigue
    "Bribery", "Poison Snooper", "Counterattack", "Ixian Probe", "War Chest",
    "Recruitment Mission", "Dispatch an Envoy",
))


def with_imperium_copies(cards: List) -> List:
    """`cards` plus the extra printed copies (distinct objects)."""
    import copy
    out = list(cards)
    for c in cards:
        out += [copy.deepcopy(c) for _ in range(IMPERIUM_COPIES.get(c.name, 1) - 1)]
    return out


def setup_game(
    num_players: int = 2,
    seed: int = None,
    use_choam: bool = True,
    leaders=None,
    neutral_leaders: bool = False,
    use_bloodlines: bool = False,
    ix_techs: bool = False,
    community_pool: bool = False,
    use_conspiracy: bool = False,
    cs_stoneburners: bool = True,
    cs_edicts: bool = False,
) -> GameState:
    """
    Return a fully initialized GameState with round 1 started and hands dealt.

    use_choam=True enables the CHOAM contract module (Accept Contract /
    Dutiful Service take contracts; harvest / board-space contracts resolve).
    `leaders` is an optional list of leader names (see src/game/leader);
    None -> deal distinct random leaders.
    `neutral_leaders=True` gives every player a no-op Leader instead (ignores
    `leaders`) — Leader ability text is still unverified, so self-play/eval
    tooling defaults to this; pass real leader names to opt back in.
    Bloodlines games use only the 18 Bloodlines tech tiles; `ix_techs=True`
    adds the Rise of Ix tiles too (replaying the user's recorded TTS games).
    Card pool = Uprising + Bloodlines + their promo cards, with printed copy
    counts; `community_pool=True` restores the TTS mod's community-pool cards
    from other expansions (replays of the user's recorded games).
    """
    if not (2 <= num_players <= 4):
        raise ValueError("num_players must be 2–4")

    gs = GameState(num_players=num_players, seed=seed, use_choam=use_choam,
                   use_bloodlines=use_bloodlines, ix_techs=ix_techs,
                   use_conspiracy=use_conspiracy, cs_stoneburners=cs_stoneburners,
                   cs_edicts=cs_edicts)
    pool_ok = (lambda c: True) if community_pool else (lambda c: c.name not in NOT_UPRISING)

    imperium, intrigues = create_imperium_cards(), create_intrigue_deck()
    if use_bloodlines:
        from src.game.bloodlines.cards import (
            create_bloodlines_imperium_cards, create_bloodlines_intrigues,
            create_community_imperium_cards, create_community_intrigues)
        imperium += create_bloodlines_imperium_cards() + create_community_imperium_cards()
        intrigues += create_bloodlines_intrigues() + create_community_intrigues()
    imperium = with_imperium_copies([c for c in imperium if pool_ok(c)])
    intrigues = with_imperium_copies([c for c in intrigues if pool_ok(c)])
    if use_conspiracy:
        from src.game.conspiracy.cards import (
            create_conspiracy_imperium_cards, create_conspiracy_intrigues,
            create_conspirator_reserve, with_copies)
        imperium += with_copies(create_conspiracy_imperium_cards())
        intrigues += create_conspiracy_intrigues()
        gs.reserve_conspirator = create_conspirator_reserve()
    gs.setup_conflict_deck(create_conflict_deck(gs.rng))
    gs.setup_imperium_deck(
        imperium,
        create_reserve_prepare_the_way(),
        create_reserve_spice_must_flow(),
    )
    gs.setup_intrigue_deck(intrigues)
    if use_choam:
        from src.game.contract.contract_definitions import create_uprising_contracts
        gs.setup_choam_contracts(create_uprising_contracts())
    gs.setup_player_starting_decks(create_starter_cards())

    # Leaders
    from src.game.leader.leader_definitions import assign_leaders
    assign_leaders(gs, leaders, neutral=neutral_leaders)

    # All leaders start with 1 water, 0 solari, 0 spice; then leader setup
    # (before round 1, so round-start abilities - Piter's Twisted Intrigue - see it)
    for player in gs.players:
        player.water  = 1
        player.solari = 0
        player.spice  = 0
    for player in gs.players:
        if getattr(player, "leader", None) is not None:
            player.leader.apply_setup(player, gs)
    if gs.cs is not None:
        gs.cs.start_draft()                 # Conspiracy Draft (before round 1)

    # Leader setup choices (Steersman's Navigation cards, Kota's Tech) come
    # after every Leader is picked and BEFORE round 1: the Conflict isn't
    # revealed and no cards are dealt until they're all made (step() starts it)
    from src.game.gameState import Phase
    if any(gs._has_mandatory_pending_for(q) for q in range(num_players)):
        gs.phase = Phase.SETUP
    else:
        # Begin round 1 (deals 5 cards to each player, flips first conflict)
        gs.start_new_round()

    return gs
