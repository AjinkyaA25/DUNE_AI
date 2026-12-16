"""
Dune: Imperium - Conspiracy card data (Uprising-compatible content only).

Source: card text from dunecardshub.com (Conspiracy expansion, 128 entries,
scraped 2026-12-15), cross-checked against the card images for every card
whose text the site did not transcribe (leaders, Imperial Edicts,
Conspirator, Eliminate and Impersonate, Fremkites, Inner Sanctum) and the
Conspiracy rulebook (DUNE_IMPERIUM_CONSPIRACY_Rulebook.pdf).

Icon key used when reading the images (confirmed against cards whose text
the site gives):
  dark inverted triangle        = Conspiracy icon (gain a chip OR flip one free)
  dark triangle with a number   = cost in flipped Conspiracy chips
  green card                    = draw a card
  yellow card with an eye glyph = Intrigue card
  grey cylinder                 = Spy
  grey cube                     = troop
  orange hexagon N              = N spice;  grey coin N = N Solari
  card with a down arrow        = discard a card;  card with an X = trash

Raids are NOT modelled (the user: "the only thing unavailable for right now
is the raids, which you can ignore"). "Complete a raid" does nothing, raid
counts are always 0, and Conspiracy cards whose only effect needs raids are
left out of the deck (RAID_ONLY).

Effect vocabulary: the normal engine keys (effects.py, choices.py,
bloodlines) plus `cs_*` keys / `if_cs_*` conditions handled by
src/game/conspiracy/rules.py.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.data.card_definitions import _make
from src.game.cards.card import CardType
from src.game.intrigue.intrigue import IntrigueCard, IntrigueTiming

I = CardType.IMPERIUM
R = CardType.RESERVE
ALL_ICONS = ["emperor", "spacing_guild", "bene_gesserit", "fremen",
             "landsraad", "city", "desert"]

CONSPIRACY = {"cs_conspiracy": 1}          # the Conspiracy icon


def _graft(c, *, no_icons: bool = False):
    c.cs_graft = True
    if no_icons:
        c.access_symbols = set()
    return c


def _on_discard(c, eff: Dict):
    """'When this card is discarded' (Bloodlines' hook, drained in bl.sync /
    Conspiracy.sync)."""
    c.bl_on_discard = dict(eff)
    return c


def _ongoing(c, key: str):
    """An Agent-box ongoing effect, active while the card (played as an
    Agent) stays in front of the player (rules.py: Conspiracy.active)."""
    c.cs_ongoing = key
    return c


# ---------------------------------------------------------------------------
# Imperium cards (46 in the box; the site lists 38 names, 5 of them x2)
# ---------------------------------------------------------------------------

IMPERIUM_COPIES = {"Combined Forces": 2, "Dealmaking": 2, "Enhanced Face Dancer": 2,
                   "Fedaykin Commander": 2, "In The Name of Muad'Dib": 2}


def create_conspiracy_imperium_cards() -> List:
    m = _make
    cards = [
        m("Alia's Fane", 5, I, access=["city", "desert"], tags=["emperor", "fremen"],
          agent={"discard_then": {"draw": 2}}, reveal={**CONSPIRACY,
                                                         "if_cs_cards_2": {"persuasion": 2}},
          notes="Agent: MAY discard a card -> draw 2. Reveal: Conspiracy; with 2+ "
                "Conspiracy cards in play, +2 persuasion."),
        _on_discard(_graft(m(
            "Arrakis Listener", 1, I, access=["city"], tags=["bene_gesserit"],
            agent={"if_tag_other_bene": {"intrigue": 1}}, reveal={"spy": 1},
            notes="Graft. Agent: another Bene Gesserit card in play -> Intrigue. "
                  "When discarded: Conspiracy. Reveal: place a Spy.")), CONSPIRACY),
        m("Atreides Warship", 7, I, access=["emperor", "fremen"], tags=["emperor", "fremen"],
          agent={"discard_then": {"draw": 1, "cs_raid": 1}}, acquire={"troops": 2},
          persuasion=2,
          notes="Agent: MAY discard -> draw + complete a raid (raids not modelled). "
                "Reveal: 2 persuasion OR (4+ raids) trash it for 1 VP - raids are "
                "never 4+, so always 2 persuasion."),
        m("Bene Gesserit Spy", 5, I, access=["emperor", "spacing_guild", "bene_gesserit", "fremen"],
          tags=["bene_gesserit"], agent={"if_tag_other_bene": CONSPIRACY},
          acquire={"spy": 1}, persuasion=1, swords=1),
        m("Co-Conspirator", 2, I, access=["landsraad"], tags=["bene_gesserit"],
          agent={"draw": 1, "if_cs_grafted": CONSPIRACY}, persuasion=1),
        _graft(m("Combined Forces", 1, I, access=["landsraad", "city", "desert"],
                 agent={"troops": 1}, persuasion=1, swords=1)),
        _on_discard(m("Contemplation", 3, I, access=["city", "desert"], tags=["emperor"],
                      agent={"influence_swap": 1}, persuasion=1, swords=1,
                      notes="Agent: MAY lose 1 influence -> gain 1 influence. "
                            "When discarded: draw a card."), {"draw": 1}),
        m("Dealmaking", 5, I, access=["landsraad"], tags=["emperor"],
          agent={"discard_then": {"influence_any": 1, "troops": 1}},
          reveal={"cs_choose": {"prompt": "Dealmaking: 3 Solari OR 2 persuasion per Alliance",
                                "may": False,
                                "options": [{"solari": 3}, {"cs_persuasion_per_alliance": 2}]}}),
        _graft(m("Deep Connections", 4, I, tags=["bene_gesserit"],
                 agent={"if_tag_other_bene": {"solari": 2, "intrigue": 1}},
                 persuasion=1, swords=1), no_icons=True),
        m("Dune Tarot", 2, I, access=["landsraad"], tags=["bene_gesserit"],
          agent={"cs_choose": {"prompt": "Dune Tarot: trash a card OR draw a card",
                               "both_if": "tag_other_bene",
                               "options": [{"trash": 1}, {"draw": 1}]}},
          reveal=dict(CONSPIRACY)),
        m("Emperor's Council", 4, I, access=["emperor", "bene_gesserit"],
          tags=["emperor", "bene_gesserit"],
          agent={**CONSPIRACY, "if_influence_emperor_3": {"draw": 1}},
          persuasion=2, swords=1),
        _graft(m("Enhanced Face Dancer", 6, I, access=["emperor", "spacing_guild", "fremen"],
                 tags=["emperor", "spacing_guild", "fremen"],
                 agent={"draw": 1, "spy": 1}, persuasion=2, swords=2)),
        _graft(m("Escort", 1, I, tags=["bene_gesserit"], agent={"discard_then": {"draw": 1}},
                 persuasion=1, reveal={"if_influence_bene_gesserit_3": {"persuasion": 1}}),
               no_icons=True),
        _graft(m("Farok's Falcon", 3, I, access=["city", "desert"], tags=["fremen"],
                 agent={"if_cs_grafted_fremen": {**CONSPIRACY, "intrigue": 1}},
                 persuasion=1, swords=2)),
        m("Fedaykin Commander", 3, I, access=["city", "desert"], tags=["fremen"],
          persuasion=1,
          reveal={"cs_fedaykin": 1, "retreat_for": {"min": 2, "max": 2,
                                                    "reward": {"intrigue": 1}}},
          notes="Reveal: +1 sword per revealed card that provides swords; MAY "
                "retreat two troops -> Intrigue."),
        m("Free Trader", 3, I, access=["emperor", "spacing_guild"],
          tags=["emperor", "spacing_guild"], agent={"discard_then": {"solari": 2}},
          persuasion=1, swords=1),
        m("Golden Elixir of Life", 4, I, access=["fremen"], tags=["fremen"],
          agent={"cs_elixir": 1}, persuasion=1, reveal={"if_fremen_bond": {"troops": 1}},
          notes="Agent: draw a card for each Fremen card used to send the Agent."),
        _on_discard(m("Guild Attendant", 2, I, access=["spacing_guild"], tags=["spacing_guild"],
                      agent={"if_cs_cards_2": {"draw": 1, "solari": 2}},
                      reveal={"spice": 1}), CONSPIRACY),
        _ongoing(m("Guild Negotiator", 5, I, access=["desert"], tags=["spacing_guild"],
                   acquire={"influence_spacing_guild": 1}, persuasion=1,
                   notes="Agent (ongoing): with 3 Spacing Guild influence, your "
                         "board space costs are 1 less (water, spice, Solari)."),
                 "guild_negotiator"),
        _graft(m("In The Name of Muad'Dib", 4, I, access=["desert"],
                 tags=["emperor", "fremen"], agent={"cs_raid": 1}, persuasion=1, swords=1,
                 notes="Agent: complete a raid (not modelled).")),
        _graft(m("Lasgun", 3, I, access=["city"],
                 agent={"discard_then": {"troops": 1, "trash": 1}}, swords=3)),
        _ongoing(_graft(m("Master Researcher", 4, I, access=["city"], acquire={"spy": 1},
                          persuasion=1, swords=1,
                          notes="Agent (ongoing): each time you send an Agent using "
                                "grafted cards, 1 spice.")), "master_researcher"),
        _ongoing(m("Master Scheme", 6, I, access=["spacing_guild", "bene_gesserit"],
                   tags=["spacing_guild", "bene_gesserit"], persuasion=1, swords=1,
                   reveal={"water": 1},
                   notes="Agent (ongoing): for each influence you gain, MAY discard "
                         "a card -> draw a card."), "master_scheme"),
        _graft(m("Otheym", 3, I, access=["fremen", "desert"], tags=["fremen"],
                 agent={"water": 1, "if_influence_fremen_3": {"draw": 1}},
                 persuasion=1, swords=1)),
        m("Pull Strings", 6, I, access=["bene_gesserit", "landsraad", "city"],
          tags=["bene_gesserit"],
          agent={"cs_choose": {"prompt": "Pull Strings: Conspiracy OR move 1 influence",
                               "both_if": "tag_other_bene",
                               "options": [dict(CONSPIRACY), {"influence_swap": 1}]}},
          persuasion=2, swords=1),
        _ongoing(m("Qizara Tafwid", 1, I, access=["landsraad", "city"],
                   tags=["emperor", "fremen"], persuasion=1, reveal={"solari": 1},
                   notes="Agent (ongoing): once per turn, MAY pay 1 Solari -> 1 troop "
                         "(this turn and your later turns this round)."), "qizara"),
        _graft(m("Remove Obstacles", 4, I,
                 agent={"trash_then": {**CONSPIRACY, "draw": 1}}, swords=3), no_icons=True),
        _ongoing(m("Second Sight", 8, I, access=ALL_ICONS, tags=["emperor", "fremen"],
                   acquire={"influence_any": 1}, persuasion=3,
                   notes="Agent (ongoing): all your cards have all Agent icons."),
                 "second_sight"),
        m("Shadow Council", 5, I, agent={"if_cs_cards_2": {"draw": 2}},
          reveal=dict(CONSPIRACY),
          notes="With a High Council seat this card has all Agent icons."),
        m("Shapeshifting", 5, I, access=["landsraad", "city"], agent={"spy": 2},
          reveal={"cs_choose": {"prompt": "Shapeshifting: 2 persuasion OR 2 swords",
                                "may": False,
                                "options": [{"persuasion": 2}, {"swords": 2}]}}),
        _graft(m("Spice Merchant", 2, I, access=["desert"], tags=["spacing_guild", "fremen"],
                 agent={"spice": 1, "if_cs_grafted": {"draw": 1}},
                 persuasion=1, reveal={"solari": 1})),
        _ongoing(m("Sway of the Guild", 2, I, access=["landsraad", "city"],
                   tags=["spacing_guild"], persuasion=1,
                   reveal={"pay_then": {"cost": {"spice": 3}, "intrigue": 2}},
                   notes="Agent (ongoing): 1 spice for each influence you gain. "
                         "Reveal: MAY pay 3 spice -> 2 Intrigue cards."), "sway"),
        m("The Voice Unleashed", 4, I, access=["bene_gesserit", "landsraad"],
          tags=["bene_gesserit"], agent={"cs_opponents_lose_troop": 1},
          persuasion=1, swords=1,
          notes="Agent: each opponent loses a troop. (Raids cost 1 less: not modelled.)"),
        _ongoing(_graft(m("Tleilaxu Geneticist", 2, I, persuasion=1,
                          notes="Agent (ongoing): each time you send an Agent using "
                                "grafted cards, draw a card."), no_icons=True),
                 "geneticist"),
        m("Unseen Hand", 3, I, access=["desert"], tags=["bene_gesserit"],
          agent={"discard_then": {"spice": 3}, "cs_unseen_hand": 1}, persuasion=2,
          notes="Agent: MAY discard -> 3 spice; MAY give an opponent 1 influence "
                "-> trash this card."),
        _ongoing(_graft(m("Unstoppable Crusade", 6, I, access=["city"],
                          tags=["emperor", "fremen"],
                          notes="Agent (ongoing): each card you reveal this round gets "
                                "+1 sword. Reveal: 1 persuasion per completed raid (0).")),
                 "crusade"),
        m("Victory Plaza", 1, I, tags=["fremen"], agent={"draw": 1}, swords=2,
          notes="All Agent icons only with 2+ completed raids (never: no raids)."),
        _on_discard(m("War Veteran", 2, I, tags=["fremen"], swords=2,
                      notes="When discarded: 2 spice (+ draw 2 with 2+ raids: never)."),
                    {"spice": 2}),
    ]
    return cards


def create_conspirator_reserve(count: int = 8) -> List:
    out = []
    for _ in range(count):
        c = _make("Conspirator", 3, R, access=["desert"], tags=["spacing_guild"],
                  agent=dict(CONSPIRACY), persuasion=1, swords=2,
                  notes="Reserve. When discarded: place a Spy.")
        _on_discard(c, {"spy": 1})
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Intrigue cards (16 in the box; the site lists 12 names)
# ---------------------------------------------------------------------------

def create_conspiracy_intrigues() -> List[IntrigueCard]:
    IC = IntrigueCard
    P, C, E = IntrigueTiming.PLOT, IntrigueTiming.COMBAT, IntrigueTiming.ENDGAME
    PC, CE = (P, C), (C, E)
    return [
        IC("Betrayal", P, [{"cs_choose": {"prompt": "Betrayal", "may": False, "options": [
            {"cs_swap_spy": 1}, {"discard_then": {"spice": 1}}]}}]),
        IC("Dangerous Conspirator", PC, [{"choose_by_combat": {
            "combat": {"if_cs_cards_3": {"swords": 4}},
            "else": {"discard_then": {"spy": 1}}}}]),
        IC("Envoy Team", P, [{"cs_envoy_team": 1}]),
        IC("Galvanize Support", P, [{"pay_then": {"cost": {"spice": 2}, "influence_any": 1}}]),
        IC("Grand Conspirator", P, [{"pay_then": {"cost": {"solari": 1}, "cs_choose": {
            "prompt": "Grand Conspirator", "may": False,
            "options": [{"cs_chip": 1}, {"cs_look": 2}]}}}]),
        IC("Machinate", P, [{"cs_choose": {"prompt": "Machinate", "may": False, "options": [
            dict(CONSPIRACY), {"if_cs_cards_2": {"spice": 2}}]}}]),
        IC("Raiding Party", PC, [{"choose_by_combat": {
            "combat": {"swords": 3}, "else": {"cs_reveal_swords": 2}}}]),
        IC("Save Your Strength", C, [{"retreat_for": {"min": 2, "max": 2,
                                                      "reward": {"intrigue": 1, "troops": 1}}}]),
        IC("Spoils of War", P, [{"acquire_free": {"max_cost": 3}}]),
        IC("Spycraft", P, [{"cs_choose": {"prompt": "Spycraft", "may": False, "options": [
            {"solari": 2}, {"_pay": {"solari": 2}, "spy": 2}]}}]),
        IC("Undermine", P, [{"discard_then": {"cs_influence_shadow": 1}}]),
        IC("Warlord", CE, [{"choose_by_combat": {"combat": {"swords": 2}, "else": {}}}]),
    ]


# ---------------------------------------------------------------------------
# Conspiracy cards (43 in the box)
# ---------------------------------------------------------------------------

@dataclass
class ConspiracyCard:
    name: str
    cost: int                          # spice (immediate) or flipped chips (ongoing)
    ongoing: bool                      # paid with chips, stays face up
    effect: Dict = field(default_factory=dict)     # immediate part
    hooks: Dict[str, Dict] = field(default_factory=dict)   # trigger -> effect
    endgame: bool = False              # may be played during Endgame
    reveal_only: bool = False          # "play during your Reveal turn"
    needs: str = ""                    # module needed: "tech", "choam", "immortality", "raids"
    text: str = ""

    def __repr__(self) -> str:
        return f"Conspiracy({self.name})"


def create_conspiracy_cards() -> List[ConspiracyCard]:
    C = ConspiracyCard
    return [
        C("Accumulate Technology", 0, False, {"cs_choose": {
            "prompt": "Accumulate Technology", "may": False,
            "options": [{"bl_tech_offer": 99},
                        {"if_bl_techs_3": {"pay_then": {"cost": {"spice": 2}, "vp": 1}}}]}},
          needs="tech", text="Gain a Tech tile OR, with 3+ Tech tiles, pay 2 spice -> 1 VP."),
        C("Alia's Golgotha", 1, True, hooks={"reveal": {"cs_trash_intrigue_for": {"intrigue": 1}}},
          text="Reveal Turn: trash an Intrigue -> 1 Intrigue."),
        C("Apply Pressure", 1, False, {"persuasion": 1, "cs_apply_pressure": 1}, reveal_only=True,
          text="Reveal turn: 1 persuasion, and 1 Solari per card you acquire this turn."),
        C("Assistance from a House Minor", 1, False, {"spy": 1, "cs_minor_troops": 2},
          text="Place a Spy and gain 2 troops (not deployable this turn without a "
               "High Council seat)."),
        C("Back-channel Diplomacy", 2, True, hooks={"reveal": {"if_cs_no_faction_agents": {
            "pay_then": {"cost": {"solari": 1}, "influence_any": 1}}}},
          text="Reveal Turn: no Agents on Faction spaces -> MAY pay 1 Solari -> 1 influence."),
        C("Bold Acquisition", 2, False, {"cs_acquire_to_hand": 4},
          text="Acquire a card costing 4 or less into your hand."),
        C("Bury the Past", 4, True, text="During your first turn each round: MAY trash a "
                                         "card from your hand -> draw a card."),
        C("Circle of Conspirators", 2, True, {"spy": 2},
          text="Place 2 Spies. With a High Council seat you may acquire cards to the "
               "top of your deck."),
        C("Eliminate and Impersonate", 1, False, {"trash": 1, "spy": 1},
          text="Trash a card and place a Spy."),
        C("Fanatical Following", 2, True, hooks={"round_start": {"cs_troop_to_conflict": 1}},
          text="Round Start: gain a troop and put it in the Conflict."),
        C("Follow the Trail", 1, True, hooks={"endgame": {"cs_follow_trail": 1}}, endgame=True,
          text="Endgame: 4+ influence on a track where an opponent has the Alliance -> 1 VP."),
        C("Foretell the Future", 1, False, {"cs_trash_intrigue_for": {"intrigue": 2}},
          text="Trash an Intrigue -> 2 Intrigues."),
        C("Form Coalition", 3, True, {"if_cs_two_factions_2": {"troops": 2, "draw": 2}},
          hooks={"acquire_tsmf": {"spice": 1}},
          text="If 2+ influence with 2+ Factions: 2 troops + draw 2. Whenever you "
               "acquire The Spice Must Flow: 1 spice."),
        C("Fremkites", 1, True, text="Combat turn, 2 Fremen influence: deploy or retreat "
                                     "one troop (once per Combat phase)."),
        C("Guild Transport", 2, False, {"draw": 1, "if_influence_spacing_guild_2": {
            "cs_recall_agent": 1}}, text="Draw a card. With 2 Spacing Guild influence, "
                                         "recall one of your Agents."),
        C("Inner Sanctum", 3, True, hooks={"reveal": {"persuasion": 1},
                                           "acquire_tsmf": {"intrigue": 1}},
          text="Reveal Turn: 1 persuasion. Acquire The Spice Must Flow: 1 Intrigue."),
        C("Inspiration", 2, True, hooks={"reveal_end": {"cs_if_persuasion_6": {"swords": 2}}},
          text="Reveal Turn: if you generated 6+ persuasion, 2 swords."),
        C("Ixian Ambitions", 2, True, {"spice": 1}, hooks={"tech": {"cs_choose": {
            "prompt": "Ixian Ambitions", "may": False,
            "options": [{"solari": 2}, {"intrigue": 1}]}}}, needs="tech",
          text="1 spice. Whenever you acquire a Tech tile: 2 Solari OR 1 Intrigue."),
        C("Lucrative Contracts", 3, True, {"contract": 1},
          hooks={"endgame": {"if_contracts_4": {"vp": 1}}}, needs="choam",
          text="Take a contract. Endgame: 4+ completed contracts -> 1 VP."),
        C("Military Domination", 2, False, {}, needs="raids",
          text="4+ raids -> 1 VP."),
        C("Onslaught", 3, True, hooks={"reveal": {"swords": 1}},
          text="Reveal Turn: 1 sword. Endgame: raids totalling 10+ swords -> 1 VP (no raids)."),
        C("Open Rebellion", 2, True, hooks={"win": {"cs_open_rebellion": 1}},
          text="Whenever you win a Conflict, MAY pay spice (2 / 3 / 4 by player count) -> 1 VP."),
        C("Path to Paradise", 2, True, hooks={"reveal": {"pay_then": {"cost": {"water": 3},
                                                                      "vp": 1}}},
          text="Reveal Turn: MAY pay 3 water -> 1 VP."),
        C("Peace of the Prophet", 3, True, hooks={"reveal": {"swords": 1}},
          text="No raid penalties (no raids). Reveal Turn: 1 sword."),
        C("Peacetime Economy", 2, True, hooks={"reveal": {"cs_if_no_swordmaster": {"solari": 3}}},
          text="Reveal Turn: without a Swordmaster, 3 Solari."),
        C("Personal Shuttle", 1, True, text="All your cards have the Landsraad, City and "
                                            "Spice Trade Agent icons."),
        C("Plans Within Plans Within Plans", 2, True, hooks={"endgame": {"cs_plans": 1}},
          endgame=True, text="Endgame: 4 Conspiracy cards in play -> 1 VP; 5+ -> 2 VP."),
        C("Political Ally", 3, False, {"intrigue": 1, "influence_any": 1},
          text="1 Intrigue and 1 influence."),
        C("Political Domination", 0, False, {"if_any_alliance": {"intrigue": 1},
                                             "if_cs_alliances_2": {"pay_then": {
                                                 "cost": {"spice": 3}, "vp": 1}}},
          text="1+ Alliances: Intrigue. 2+ Alliances: MAY pay 3 spice -> 1 VP."),
        C("Qizarate Temple", 2, True, hooks={"reveal": {"if_councilor": {"water": 1}}},
          text="Reveal Turn: with a High Council seat, 1 water."),
        C("Refitted Harvesters", 2, True, hooks={"agent_maker": {"spice": 1},
                                                 "acquire_tsmf": {"water": 1}},
          text="Agent to a Maker space: 1 spice. Acquire The Spice Must Flow: 1 water."),
        C("Seize Directorship", 7, False, {"influence_emperor": 1, "influence_spacing_guild": 1,
                                           "influence_bene_gesserit": 1, "influence_fremen": 1},
          text="+1 influence with each Faction."),
        C("Semuta Music", 2, False, {"cs_semuta": 1},
          text="Choose two: trash a card, Conspiracy, 1 Intrigue."),
        C("Serving the Guild", 2, True, hooks={"agent_guild": {"pay_then": {
            "cost": {"spice": 4}, "vp": 1}}},
          text="Agent to a Spacing Guild space: MAY pay 4 spice -> 1 VP."),
        C("Spice Raider", 0, False, {}, needs="raids", text="2+ raids -> 2 spice."),
        C("Spice Smuggling Operation", 1, True, hooks={"agent_city": {"cs_choose": {
            "prompt": "Spice Smuggling Operation", "may": False,
            "options": [{"solari": 1}, {"_pay": {"spice": 1}, "solari": 3}]}}},
          text="Agent to a City space: 1 Solari OR pay 1 spice -> 3 Solari."),
        C("Steady Spice Supply", 2, True, {"water": 1},
          text="1 water. Any turn in which you gained 3+ spice: draw a card."),
        C("Terraforming", 2, True, {"cs_terraform": 1},
          hooks={"agent_maker": {"cs_terraform_take": 1}, "endgame": {"cs_terraform_vp": 1}},
          text="2 Solari on each Maker space; take them with Agents; all taken -> 1 VP."),
        C("The Emperor's Attention", 4, True, {"spice": 2},
          hooks={"round_start": {"if_influence_emperor_2": {"draw": 1}}},
          text="2 spice. Round Start: with 2 Emperor influence, draw a card."),
        C("Treachery", 1, False, {"cs_treachery": 1},
          text="Lose 1 influence -> gain 1 influence (different Factions)."),
        C("Unfettered Progress", 1, True, needs="immortality", endgame=True,
          text="Tleilaxu specimens (Immortality only)."),
        C("Unlock Memories", 2, True, hooks={"reveal_end": {"cs_if_acquired_2": {"solari": 1}}},
          text="Imperium Row cards cost you 1 less. Reveal Turn: acquired 2+ cards -> 1 Solari."),
        C("Whisper Network", 3, True, hooks={"reveal": {"if_influence_bene_gesserit_2": {
            "cs_choose": {"prompt": "Whisper Network", "may": False,
                          "options": [{"intrigue": 1}, {"spy": 1}]}}}},
          text="Reveal Turn: with 2 Bene Gesserit influence, Intrigue OR Spy."),
    ]


RAID_ONLY = frozenset({"Military Domination", "Spice Raider"})


def conspiracy_deck(use_choam: bool = True, use_techs: bool = True,
                    raids: bool = False) -> List[ConspiracyCard]:
    out = []
    for c in create_conspiracy_cards():
        if c.needs == "immortality":
            continue
        if c.needs == "choam" and not use_choam:
            continue
        if c.needs == "tech" and not use_techs:
            continue
        if c.needs == "raids" and not raids:
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Conspiracy chips. 36 in the bank + 2 starting chips per player. The
# rulebook lists the kinds but not how many of each; assumed split below.
# ---------------------------------------------------------------------------

CHIP_KINDS = {
    "water":      "pay 1 water",
    "spice":      "pay 1 spice",
    "solari":     "pay 2 Solari",
    "swords":     "Reveal turn: spend 2 swords",
    "persuasion": "Reveal turn: spend 2 persuasion",
    "acquire":    "acquire two cards this turn",
    "troops":     "lose two troops",
    # starting chips (flip -> gain two new chips)
    "start_sword":   "Reveal turn: spend 1 sword (gain 2 chips)",
    "start_acquire": "acquire two cards this turn (gain 2 chips)",
}
CHIP_BANK = (["water"] * 5 + ["spice"] * 5 + ["solari"] * 5 + ["swords"] * 5
             + ["persuasion"] * 5 + ["acquire"] * 6 + ["troops"] * 5)      # 36


# ---------------------------------------------------------------------------
# Imperial Edicts (25: I = 1-9, II = 10-25 by the site's numbering)
# ---------------------------------------------------------------------------

EDICTS: Dict[int, Dict] = {
    1:  {"type": "immediate", "each": {"troops": 1}, "text": "Each player: 1 troop."},
    2:  {"type": "immediate", "each": {"solari": 1}, "text": "Each player: 1 Solari."},
    3:  {"type": "ongoing", "key": "low_troops_spice",
         "text": "Combat starts: each player with 0-1 troops in the Conflict: 1 spice."},
    4:  {"type": "mission", "cost": {"solari": 10}, "vp": 1,
         "text": "On your turn: pay 10 Solari -> take this card (Endgame: 1 VP)."},
    5:  {"type": "immediate", "choice": {"discard_then": {"draw": 1}},
         "text": "Each player: MAY discard a card -> draw a card."},
    6:  {"type": "immediate", "choice": {"discard_then": {"spice": 1}},
         "text": "Each player: MAY discard a card -> 1 spice."},
    7:  {"type": "mission", "combat_troops": 5, "vp": 1,
         "text": "On your Combat turn: lose five troops from the Conflict -> take "
                 "this card (Endgame: 1 VP)."},
    8:  {"type": "immediate", "choice": {"cs_choose": {"prompt": "Edict: lose a troop -> Intrigue",
                                                       "options": [{"cs_lose_troops": 1, "intrigue": 1}]}},
         "text": "Each player: MAY lose a troop -> Intrigue."},
    9:  {"type": "ongoing", "key": "reveal_sword", "text": "Each player, Reveal turn: 1 sword."},
    10: {"type": "immediate", "choice": {"cs_choose": {
        "prompt": "Edict: 2 spice and trash two troops OR discard a card", "may": False,
        "options": [{"spice": 2, "cs_trash_troops": 2}, {"cs_discard": 1}]}},
         "text": "Each player chooses: 2 spice and trash two troops from supply/garrison "
                 "OR discard a card."},
    11: {"type": "immediate", "choice": {"pay_then": {"cost": {"solari": 1}, "spice": 1}},
         "text": "Each player: MAY pay 1 Solari -> 1 spice."},
    12: {"type": "immediate", "choice": {"cs_treachery": {"bonus": {"spice": 1}, "may": True}},
         "text": "Each player: MAY lose 1 influence -> gain 1 influence (different) + 1 spice."},
    13: {"type": "ongoing", "key": "faction_icons",
         "text": "On your turn: MAY pay 2 Solari -> a card you play this turn has the four "
                 "Faction icons."},
    14: {"type": "immediate", "choice": {"pay_then": {"cost": {"spice": 1}, "intrigue": 1}},
         "text": "Each player: MAY pay 1 spice -> Intrigue."},
    15: {"type": "mission", "cost": {"solari": 7}, "seat": True, "vp": 0,
         "text": "On your turn: pay 7 Solari -> High Council seat if you have none; "
                 "trash this card."},
    16: {"type": "ongoing", "key": "first_intrigue",
         "text": "Add an Intrigue card to the 1st place Conflict reward."},
    17: {"type": "ongoing", "key": "big_army_trash",
         "text": "Combat starts: each player with 2+ troops in the Conflict trashes a card."},
    18: {"type": "immediate", "choice": {"cs_trash_intrigue_for": {"intrigue": 1}},
         "text": "Each player: MAY trash an Intrigue -> Intrigue."},
    19: {"type": "immediate", "choice": {"cs_trash_starter_for": {"draw": 1}},
         "text": "Each player: MAY trash a starting card in hand -> draw a card."},
    20: {"type": "immediate", "choice": {"pay_then": {"cost": {"water": 1}, "draw": 1}},
         "text": "Each player: MAY pay 1 water -> draw a card."},
    21: {"type": "immediate", "each": {"cs_lose_influence": 1},
         "text": "Each player loses 1 influence."},
    22: {"type": "immediate", "choice": {"cs_choose": {
        "prompt": "Edict: 1 troop OR lose two troops -> Intrigue", "may": False,
        "options": [{"troops": 1}, {"cs_lose_troops": 2, "intrigue": 1}]}},
         "text": "Each player chooses: 1 troop OR lose two troops -> Intrigue."},
    23: {"type": "immediate", "each": dict(CONSPIRACY), "text": "Each player: Conspiracy."},
    24: {"type": "immediate", "choice": {"cs_choose": {
        "prompt": "Edict: lose 1 influence, or pay to avoid it", "may": False,
        "options": [{"cs_lose_influence": 1}, {"_pay": {"spice": 2}},
                    {"_pay": {"solari": 3}}]}},
         "text": "Each player loses 1 influence; MAY spend 2 spice or 3 Solari to avoid it."},
    25: {"type": "immediate", "choice": {"cs_choose": {
        "prompt": "Edict: trash an Intrigue -> 2 spice OR 2 spice -> Intrigue",
        "options": [{"cs_trash_intrigue_for": {"spice": 2}},
                    {"_pay": {"spice": 2}, "intrigue": 1}]}},
         "text": "Each player MAY: trash an Intrigue -> 2 spice OR pay 2 spice -> Intrigue."},
}
EDICT_I = tuple(range(1, 10))
EDICT_II = tuple(range(10, 26))


def all_conspiracy_card_names() -> List[str]:
    return [c.name for c in create_conspiracy_cards()]


def with_copies(cards: List) -> List:
    out = list(cards)
    for c in cards:
        out += [copy.deepcopy(c) for _ in range(IMPERIUM_COPIES.get(c.name, 1) - 1)]
    return out
