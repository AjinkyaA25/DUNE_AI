"""
Dune: Imperium - Conspiracy rules, attached to a GameState as `gs.cs` when
the game is created with use_conspiracy=True (src/data/card_definitions.
setup_game(..., use_conspiracy=True)). Like Bloodlines (gs.bl), GameState
calls the hooks below at the matching points of the game; every hook is a
no-op for rules not in play.

Rulebook (DUNE_IMPERIUM_CONSPIRACY_Rulebook.pdf) - what is modelled:

  Victory goal   3 or fewer players: start at 1 VP, goal 11.
                 4 players: start at 0 VP, goal 10.
  Draft          5 cards each; keep 1 and pass the rest left (2 players: keep 2,
                 pass 3, keep 2) until 4 are kept; the rest go back. Edric looks
                 at the top 3 first and keeps 1 (Extensive Plans).
  Conspiracy     kept face down. Immediate cards (blue box only) cost spice
  cards          and go to the Conspiracy discard; cards with ongoing effects
                 cost FLIPPED Conspiracy chips (returned to the box) and stay
                 face up ("in play"). Played on any of your turns (Agent or
                 Reveal; reveal-only / endgame cards as printed).
  Chips          2 starting chips (1 sword -> +2 chips; acquire 2 cards -> +2
                 chips) + random chips from a bank of 36. Flip one by paying
                 its cost on your turn (or at Endgame). The Conspiracy icon =
                 gain a new chip OR flip one of yours free.
  Imperial Keep  once per game, on a turn you sent an Agent to Arrakeen: draw
                 3 Conspiracy cards, keep 1, the rest to the bottom.
  Graft          (GameState): a Graft card is played together with one other
                 card; either card's Agent icons may send the Agent; both
                 cards' Agent boxes resolve.
  Ongoing Agent  boxes on a special background stay active while the card,
  boxes          played as an Agent, stays in front of you (until your Reveal
                 turn ends).
  Stoneburner    (module) once per game on your turn: clear the Imperium Row
                 and deal a new one (raid part not modelled).
  Imperial Edict (module, off by default) one Edict revealed each round.
  Raids          NOT modelled (user: ignore raids).

Simplifications are listed in CONSPIRACY.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

from src.game.conspiracy.cards import (
    CHIP_BANK, CHIP_KINDS, EDICT_I, EDICT_II, EDICTS, ConspiracyCard,
    conspiracy_deck)
from src.game.effects import EffectResolver

if TYPE_CHECKING:
    from src.game.gameState import GameState
    from src.game.player.player import Player

FACTIONS = ("emperor", "spacing_guild", "bene_gesserit", "fremen")
FNAME = {"emperor": "Emperor", "spacing_guild": "Spacing Guild",
         "bene_gesserit": "Bene Gesserit", "fremen": "Fremen"}
MAKER_SPACES = ("Hagga Basin", "Deep Desert", "Imperial Basin")
ARRAKEEN = "Arrakeen"
CS_KEYS_PREFIX = "cs_"


def chip_label(kind: str) -> str:
    return CHIP_KINDS.get(kind, kind)


class Conspiracy:
    def __init__(self, gs: "GameState", stoneburners: bool = True, edicts: bool = False,
                 raids: bool = False):
        self.gs = gs
        self.stoneburners = stoneburners
        self.use_edicts = edicts
        self.raids = raids
        deck = conspiracy_deck(use_choam=gs.use_choam,
                               use_techs=getattr(gs, "use_bloodlines", False), raids=raids)
        order = list(range(len(deck)))
        gs.rng.shuffle(order)
        self.deck: List[ConspiracyCard] = [deck[i] for i in order]
        self.discard: List[ConspiracyCard] = []
        bank = list(CHIP_BANK)
        gs.rng.shuffle(bank)
        self.chip_bank: List[str] = bank
        self.turn_no = 0                       # bumped at every turn change
        self.draft: Optional[Dict] = None
        self.round_start_wait = False          # Edict choices before the first turn
        self.terraform_solari: Dict[str, int] = {}
        self.terraform_owner: Optional[int] = None
        self.edict_deck: List[int] = []
        self.edict_current: Optional[int] = None
        self.missions: List[int] = []
        self.removed_row: List = []            # Stoneburner: cards set aside
        if edicts:
            first = list(EDICT_I)
            gs.rng.shuffle(first)
            second = list(EDICT_II)
            gs.rng.shuffle(second)
            self.edict_deck = first[:3] + second
        n = gs.num_players
        for p in gs.players:
            p.cs_hand: List[ConspiracyCard] = []
            p.cs_played: List[ConspiracyCard] = []
            p.cs_chips: List[Dict] = [{"kind": "start_sword", "flipped": False},
                                      {"kind": "start_acquire", "flipped": False}]
            p.cs_keep = True
            p.cs_stoneburners = 1 if stoneburners else 0
            p.cs_agent_cards: List = []        # cards whose ongoing Agent box is active
            p.cs_grafted_this_turn = False
            p.cs_played_now: List = []         # cards sending the current Agent
            p.cs_acq = {"turn": -1, "n": 0, "used": 0}
            p.cs_qizara_turn = -1
            p.cs_bury_round = -1
            p.cs_turn_ended_round = -1
            p.cs_fremkites_round = -1
            p.cs_steady_turn = -1
            p.cs_persuasion_turn = (-1, 0)
            p.cs_apply_pressure_turn = -1
            p.cs_raiding_party_round = (-1, 0)
            p.cs_graft_any_turn = False
            p.cs_all_bene = False
            p.cs_missions: List[int] = []
            p.cs_edict13_turn = -1
            p.cs_servant_round = -1
            p.cs_torpedo_round = -1
            if not hasattr(p, "bl_discarded"):
                p.bl_discarded = []
        # Victory Point goal
        self.vp_goal = 10 if n >= 4 else 11
        start_vp = 0 if n >= 4 else 1
        for p in gs.players:
            p.victory_points = start_vp
        gs._prev_vp = {p.id: start_vp for p in gs.players}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _p(self, pid: int) -> "Player":
        return self.gs.players[pid]

    def fx(self, p: "Player", eff: Dict) -> None:
        if eff:
            EffectResolver.resolve_single_effect(dict(eff), p, self.gs)

    def cards_in_play(self, p) -> int:
        return len(p.cs_played)

    def has_played(self, p, name: str) -> bool:
        return any(c.name == name for c in p.cs_played)

    def own_turn(self, pid: int) -> bool:
        gs = self.gs
        from src.game.gameState import Phase
        if gs.phase != Phase.PLAYER_TURNS or self.round_start_wait:
            return False
        if gs.player_in_reveal_buy is not None:
            return gs.player_in_reveal_buy == pid
        return gs.get_current_player_id() == pid

    def in_reveal(self, pid: int) -> bool:
        return self.gs.player_in_reveal_buy == pid

    def active(self, p, key: str) -> bool:
        """Is an ongoing Agent box `key` active for p (card played as an
        Agent and still in front of the player)?"""
        for c in p.cs_agent_cards:
            if getattr(c, "cs_ongoing", None) == key and any(x is c for x in p.in_play):
                return True
        if getattr(p, "cs_ghola_ongoing", None) == key and any(
                c.name == "Signet Ring" for c in p.in_play):
            return True                               # Hayt copied an ongoing box
        return False

    def flipped(self, p) -> int:
        return sum(1 for c in p.cs_chips if c["flipped"])

    def unflipped(self, p) -> List[int]:
        return [i for i, c in enumerate(p.cs_chips) if not c["flipped"]]

    def _note(self, text: str) -> None:
        self.gs.note(text)

    # ------------------------------------------------------------------
    # draft (Phase.SETUP)
    # ------------------------------------------------------------------
    def start_draft(self) -> None:
        gs = self.gs
        n = gs.num_players
        per = 2 if n == 2 else 1
        for p in gs.players:                         # Edric: Extensive Plans
            if p.leader is not None and p.leader.name == "Edric" and len(self.deck) >= 3:
                top = [self.deck.pop(0) for _ in range(3)]
                self._offer_keep(p, top, "Extensive Plans: keep one of the top three "
                                         "Conspiracy cards (the others go to the bottom)",
                                 kind="cs_edric")
        packs = {p.id: [self.deck.pop(0) for _ in range(min(5, len(self.deck)))]
                 for p in gs.players}
        self.draft = {"packs": packs, "per": per, "picked": {p.id: 0 for p in gs.players},
                      "kept": {p.id: 0 for p in gs.players}}
        for p in gs.players:
            self._draft_offer(p.id)

    def _draft_offer(self, pid: int) -> None:
        d = self.draft
        pack = d["packs"][pid]
        if not pack:
            return
        opts = [(f"draft:{c.name}", f"Keep {c.name} ({self._cost_text(c)}): {c.text}",
                 {"cs_draft_pick": c.name}) for c in pack]
        self.gs.add_pending_choice(pid, "cs_draft",
                                   f"Conspiracy draft: keep a card "
                                   f"({d['kept'][pid] + 1} of 4)", opts)

    @staticmethod
    def _cost_text(c: ConspiracyCard) -> str:
        return f"{c.cost} flipped chips" if c.ongoing else f"{c.cost} spice"

    def _draft_pick(self, p, name: str) -> None:
        d = self.draft
        if d is None:
            return
        pack = d["packs"][p.id]
        card = next((c for c in pack if c.name == name), None)
        if card is None:
            return
        pack.remove(card)
        p.cs_hand.append(card)
        d["kept"][p.id] += 1
        d["picked"][p.id] += 1
        if d["picked"][p.id] < d["per"] and d["kept"][p.id] < 4:
            self._draft_offer(p.id)
            return
        if any(d["picked"][q] < d["per"] and d["kept"][q] < 4 and d["packs"][q]
               for q in d["packs"]):
            return                                 # others still choosing this pass
        if all(d["kept"][q] >= 4 or not d["packs"][q] for q in d["packs"]):
            for q, rest in d["packs"].items():     # the unselected cards go back
                self.deck += rest
            order = list(range(len(self.deck)))
            self.gs.rng.shuffle(order)
            self.deck = [self.deck[i] for i in order]
            self.draft = None
            return
        n = self.gs.num_players                    # pass to the left
        d["packs"] = {(q + 1) % n: pk for q, pk in d["packs"].items()}
        d["picked"] = {q: 0 for q in d["packs"]}
        for q in sorted(d["packs"]):
            self._draft_offer(q)

    def _offer_keep(self, p, cards: List[ConspiracyCard], prompt: str, kind: str = "cs_keep") -> None:
        """Keep one of `cards`, the others go to the bottom of the deck."""
        if not cards:
            return
        p.cs_looking = list(cards)
        opts = [(f"keep:{c.name}", f"Keep {c.name} ({self._cost_text(c)}): {c.text}",
                 {"cs_keep_pick": c.name}) for c in cards]
        self.gs.add_pending_choice(p.id, kind, prompt, opts)

    def _keep_pick(self, p, name: str) -> None:
        cards = getattr(p, "cs_looking", [])
        card = next((c for c in cards if c.name == name), None)
        if card is None:
            return
        p.cs_hand.append(card)
        self.deck += [c for c in cards if c is not card]
        p.cs_looking = []

    # ------------------------------------------------------------------
    # chips
    # ------------------------------------------------------------------
    def gain_chips(self, p, n: int = 1) -> int:
        got = 0
        for _ in range(int(n)):
            if not self.chip_bank:
                break
            p.cs_chips.append({"kind": self.chip_bank.pop(), "flipped": False})
            got += 1
        return got

    def _acq_avail(self, p) -> int:
        a = p.cs_acq
        if a["turn"] != self.turn_no:
            return 0
        return a["n"] - a["used"]

    def note_acquired(self, pid: int) -> None:
        p = self._p(pid)
        if p.cs_acq["turn"] != self.turn_no:
            p.cs_acq = {"turn": self.turn_no, "n": 0, "used": 0}
        p.cs_acq["n"] += 1
        if p.cs_apply_pressure_turn == self.turn_no:
            p.solari += 1                               # Apply Pressure

    def chip_flippable(self, pid: int, idx: int, endgame: bool = False) -> bool:
        gs, p = self.gs, self._p(pid)
        if idx >= len(p.cs_chips) or p.cs_chips[idx]["flipped"]:
            return False
        if not endgame and not self.own_turn(pid):
            return False
        k = p.cs_chips[idx]["kind"]
        if k == "water":
            return p.water >= 1
        if k == "spice":
            return p.spice >= 1
        if k == "solari":
            return p.solari >= 2
        if k in ("swords", "start_sword"):
            need = 2 if k == "swords" else 1
            return (not endgame and self.in_reveal(pid)
                    and gs.swords_this_reveal.get(pid, 0) >= need)
        if k == "persuasion":
            return not endgame and self.in_reveal(pid) and gs.persuasion_pool.get(pid, 0) >= 2
        if k in ("acquire", "start_acquire"):
            return not endgame and self._acq_avail(p) >= 2
        if k == "troops":
            return p.troops_garrison + gs.troops_in_conflict.get(pid, 0) >= 2
        return False

    def flip_chip(self, pid: int, idx: int, free: bool = False) -> None:
        gs, p = self.gs, self._p(pid)
        chip = p.cs_chips[idx]
        if chip["flipped"]:
            return
        k = chip["kind"]
        if not free:
            if k == "water":
                p.water -= 1
            elif k == "spice":
                p.spice -= 1
            elif k == "solari":
                p.solari -= 2
            elif k in ("swords", "start_sword"):
                gs.swords_this_reveal[pid] -= 2 if k == "swords" else 1
                gs.update_combat_strength(pid)
            elif k == "persuasion":
                gs.persuasion_pool[pid] -= 2
            elif k in ("acquire", "start_acquire"):
                p.cs_acq["used"] += 2
            elif k == "troops":
                self._lose_troops(p, 2)
        chip["flipped"] = True
        if k.startswith("start_"):
            self.gain_chips(p, 2)

    def _lose_troops(self, p, n: int) -> int:
        """Lose n troops: from the garrison first, then the Conflict."""
        gs = self.gs
        lost = 0
        while lost < n and p.troops_garrison > getattr(p, "commanders_garrison", 0):
            p.troops_garrison -= 1
            p.troops_supply += 1
            lost += 1
        while lost < n and gs.troops_in_conflict.get(p.id, 0) > 0:
            gs.troops_in_conflict[p.id] -= 1
            p.troops_supply += 1
            lost += 1
        if lost:
            gs.update_combat_strength(p.id)
        return lost

    def conspiracy_icon(self, p, n: int = 1) -> None:
        """The Conspiracy icon: gain a new chip OR flip one of yours free."""
        for _ in range(int(n)):
            opts = []
            if self.chip_bank:
                opts.append(("chip", "Gain a new Conspiracy chip", {"cs_chip": 1}))
            seen = set()
            for i in self.unflipped(p):
                k = p.cs_chips[i]["kind"]
                if k in seen:
                    continue
                seen.add(k)
                opts.append((f"flipfree:{i}", f"Flip your '{chip_label(k)}' chip for free",
                             {"cs_flip_free": i}))
            if not opts:
                continue
            if len(opts) == 1:
                self.fx(p, opts[0][2])
                continue
            self.gs.add_pending_choice(p.id, "cs_conspiracy",
                                       "Conspiracy: gain a chip OR flip one free", opts)

    # ------------------------------------------------------------------
    # playing Conspiracy cards
    # ------------------------------------------------------------------
    def can_play(self, pid: int, card: ConspiracyCard, endgame: bool = False) -> bool:
        p = self._p(pid)
        if not endgame:
            if not self.own_turn(pid):
                return False
            if card.reveal_only and not self.in_reveal(pid):
                return False
        elif not card.endgame:
            return False
        if card.ongoing:
            if self.flipped(p) < card.cost:
                return False
        elif p.spice < card.cost:
            return False
        if not card.ongoing and card.effect:
            from src.game.choices import effect_possible
            return effect_possible(self.gs, p, card.effect)
        if not card.ongoing and not card.effect:
            return False
        return True

    def play(self, pid: int, name: str, endgame: bool = False) -> None:
        p = self._p(pid)
        card = next((c for c in p.cs_hand if c.name == name), None)
        if card is None or not self.can_play(pid, card, endgame=endgame):
            raise ValueError(f"Can't play Conspiracy card {name}")
        p.cs_hand.remove(card)
        if card.ongoing:
            left = card.cost
            for c in p.cs_chips:                   # paid chips return to the box
                if left and c["flipped"]:
                    c["removed"] = True
                    left -= 1
            p.cs_chips = [c for c in p.cs_chips if not c.get("removed")]
            p.cs_played.append(card)
        else:
            p.spice -= card.cost
            self.discard.append(card)
        self._note(f"P{pid} plays Conspiracy card {card.name}")
        log = getattr(self.gs, "cs_log", None)
        if log is not None:
            log.append((pid, "play", card.name, self.gs.round))
        self.fx(p, card.effect)

    # ------------------------------------------------------------------
    # voluntary actions (ActionType.CS_ACTION)
    # ------------------------------------------------------------------
    def actions(self, pid: int, combat: bool = False) -> List[str]:
        """Legal CS_ACTION choices for pid right now."""
        gs, p = self.gs, self._p(pid)
        out: List[str] = []
        if combat:
            if (self.has_played(p, "Fremkites") and p.influence["fremen"] >= 2
                    and p.cs_fremkites_round != gs.round):
                if p.troops_garrison > 0 and gs.current_conflict is not None:
                    out.append("fremkites:deploy")
                if gs.troops_in_conflict.get(pid, 0) > 0:
                    out.append("fremkites:retreat")
            if 7 in self.missions and gs.troops_in_conflict.get(pid, 0) >= 5:
                out.append("mission:7")
            return out
        if not self.own_turn(pid) or gs.is_in_atomic_block():
            return out
        seen = set()
        for c in p.cs_hand:
            if c.name not in seen and self.can_play(pid, c):
                seen.add(c.name)
                out.append(f"play:{c.name}")
        kinds = set()
        for i in self.unflipped(p):
            k = p.cs_chips[i]["kind"]
            if k not in kinds and self.chip_flippable(pid, i):
                kinds.add(k)
                out.append(f"flip:{i}")
        if p.cs_stoneburners > 0 and gs.imperium_row:
            out.append("stoneburner")
        if (self.active(p, "qizara") and p.solari >= 1 and p.cs_qizara_turn != self.turn_no
                and p.troops_supply > 0):
            out.append("qizara")
        if (self.has_played(p, "Bury the Past") and p.cs_bury_round != gs.round
                and p.cs_turn_ended_round != gs.round):
            names = set()
            for c in p.hand:
                if c.name not in names:
                    names.add(c.name)
                    out.append(f"bury:{c.name}")
        if self.edict_current == 13 and p.solari >= 2 and p.cs_edict13_turn != self.turn_no \
                and not self.in_reveal(pid) and p.agents_available > 0 \
                and gs._post_agent_window != pid and gs._agent_turn_open != pid:
            out.append("edict13")
        for m in self.missions:
            spec = EDICTS[m]
            if "cost" in spec and all(getattr(p, r) >= v for r, v in spec["cost"].items()):
                if spec.get("seat") and p.has_councilor:
                    continue
                out.append(f"mission:{m}")
        return out

    def do_action(self, pid: int, choice: str) -> None:
        gs, p = self.gs, self._p(pid)
        kind, _, arg = choice.partition(":")
        if kind == "play":
            self.play(pid, arg)
        elif kind == "flip":
            i = int(arg)
            if not self.chip_flippable(pid, i):
                raise ValueError("chip can't be flipped now")
            self.flip_chip(pid, i)
        elif kind == "stoneburner":
            if p.cs_stoneburners <= 0:
                raise ValueError("no Stoneburner")
            p.cs_stoneburners -= 1
            self.removed_row += gs.imperium_row
            gs.imperium_row = []
            gs.refill_imperium_row()
            self._note(f"P{pid} uses a Stoneburner: new Imperium Row")
        elif kind == "qizara":
            p.cs_qizara_turn = self.turn_no
            p.solari -= 1
            self.fx(p, {"troops": 1})
        elif kind == "bury":
            card = next((c for c in p.hand if c.name == arg), None)
            if card is None:
                raise ValueError("card not in hand")
            p.cs_bury_round = gs.round
            p.hand.remove(card)
            gs._to_trash(p, card)
            for eff in getattr(card, "trash_effects", []):
                self.fx(p, eff)
            gs.draw_cards_for_player(pid, 1)
        elif kind == "fremkites":
            p.cs_fremkites_round = gs.round
            if arg == "deploy":
                gs.deploy_units(pid, 1)
            else:
                gs.retreat_units(pid, 1)
            gs.update_combat_strength(pid)
        elif kind == "edict13":
            p.cs_edict13_turn = self.turn_no
            p.solari -= 2
            p.extra_icons_this_turn = list(set(getattr(p, "extra_icons_this_turn", None) or [])
                                           | set(FACTIONS))
        elif kind == "mission":
            m = int(arg)
            spec = EDICTS[m]
            if m == 7:
                gs.troops_in_conflict[pid] -= 5
                p.troops_supply += 5
                gs.update_combat_strength(pid)
            else:
                for r, v in spec["cost"].items():
                    setattr(p, r, getattr(p, r) - v)
            self.missions.remove(m)
            if spec.get("seat"):
                if not p.has_councilor:
                    p.has_councilor = True
                    if hasattr(p, "gain_councilor"):
                        pass
            else:
                p.cs_missions.append(m)
            self._note(f"P{pid} completes Imperial Edict mission {m}")
        else:
            raise ValueError(f"unknown Conspiracy action {choice}")

    # ------------------------------------------------------------------
    # effects (cs_* keys, if_cs_* conditions)
    # ------------------------------------------------------------------
    def cond(self, name: str, p) -> bool:
        gs = self.gs
        if name.startswith("cards_"):
            return self.cards_in_play(p) >= int(name[6:])
        if name == "grafted":
            return bool(p.cs_grafted_this_turn)
        if name == "grafted_fremen":
            from src.game.cards.card import CardTag
            cards = p.cs_played_now
            return (p.cs_grafted_this_turn and len(cards) == 2
                    and all(c.has_tag(CardTag.FREMEN) for c in cards))
        if name == "no_faction_agents":
            return not any(gs._faction_for_space(s) is not None
                           for s, o in gs.agent_on_space.items() if o == p.id)
        if name == "two_factions_2":
            return sum(1 for f in FACTIONS if p.influence[f] >= 2) >= 2
        if name.startswith("alliances_"):
            return sum(1 for v in p.alliances.values() if v) >= int(name[10:])
        return False

    def effect_possible(self, p, k: str, v) -> bool:
        gs = self.gs
        if k.startswith("if_cs_"):
            if not self.cond(k[6:], p):
                return False
            from src.game.choices import effect_possible
            return not isinstance(v, dict) or effect_possible(gs, p, v)
        if k in ("cs_trash_intrigue_for", "cs_trash_intrigue_named"):
            return bool(p.intrigue_cards)
        if k == "cs_acquire_to_hand":
            return any(c.cost <= int(v) for c in gs.imperium_row)
        if k == "cs_treachery":
            return sum(1 for f in FACTIONS if p.influence[f] > 0) >= 1
        if k == "cs_swap_spy":
            return bool(self._swap_options(p))
        if k == "cs_recall_agent":
            return any(o == p.id for o in gs.agent_on_space.values())
        if k == "cs_raid":
            return False
        if k == "cs_choose":
            from src.game.choices import effect_possible
            return any(effect_possible(gs, p, o) for o in v.get("options", []) if o)
        if k == "cs_influence_shadow":
            return any(h is not None and h != p.id for h in gs.alliance_holder.values())
        return True

    def resolve_effect(self, effect: Dict, p) -> None:
        gs = self.gs
        for k, v in effect.items():
            if k.startswith("if_cs_"):
                if self.cond(k[6:], p):
                    self.fx(p, v)
            elif k == "cs_conspiracy":
                self.conspiracy_icon(p, int(v))
            elif k == "cs_chip":
                self.gain_chips(p, int(v))
            elif k == "cs_flip_free":
                i = int(v)
                if i < len(p.cs_chips):
                    self.flip_chip(p.id, i, free=True)
            elif k == "cs_draft_pick":
                self._draft_pick(p, v)
            elif k == "cs_keep_pick":
                self._keep_pick(p, v)
            elif k == "cs_keep_use":
                p.cs_keep = False
                top = [self.deck.pop(0) for _ in range(min(3, len(self.deck)))]
                self._offer_keep(p, top, "Imperial Keep: keep one Conspiracy card "
                                         "(the others go to the bottom)")
            elif k == "cs_look":
                top = [self.deck.pop(0) for _ in range(min(int(v), len(self.deck)))]
                self._offer_keep(p, top, "Keep one Conspiracy card (the other goes "
                                         "to the bottom)")
            elif k == "cs_raid":
                pass                                        # raids not modelled
            elif k == "cs_choose":
                self._choose(p, v)
            elif k == "cs_persuasion_per_alliance":
                n = sum(1 for a in p.alliances.values() if a)
                if n:
                    gs.gain_persuasion(p.id, int(v) * n)
            elif k == "cs_fedaykin":
                pass                                        # counted in on_reveal
            elif k == "cs_elixir":
                from src.game.cards.card import CardTag
                cards = p.cs_played_now or []
                n = sum(1 for c in cards if c.has_tag(CardTag.FREMEN))
                if n:
                    self.fx(p, {"draw": n})
            elif k == "cs_opponents_lose_troop":
                for q in gs.players:
                    if q.id != p.id:
                        self._lose_troops(q, int(v))
            elif k == "cs_unseen_hand":
                opts = []
                for q in gs.players:
                    if q.id == p.id:
                        continue
                    for f in FACTIONS:
                        opts.append((f"give:{q.id}:{f}",
                                     f"P{q.id} gains 1 {FNAME[f]} influence -> trash Unseen Hand",
                                     {"cs_give_influence": [q.id, f],
                                      "bl_trash_card": "Unseen Hand"}))
                opts.append(("decline", "Don't", {}))
                gs.add_pending_choice(p.id, "cs_unseen_hand",
                                      "Unseen Hand: MAY give an opponent 1 influence to "
                                      "trash this card", opts)
            elif k == "cs_give_influence":
                q, f = v
                gs.gain_influence_with_check(int(q), f, 1)
            elif k == "cs_swap_spy":
                opts = [(f"swap:{a}|{b}", f"Swap your Spy at {a} with P{q}'s Spy at {b}",
                         {"cs_swap": [a, q, b]}) for a, q, b in self._swap_options(p)]
                if opts:
                    gs.add_pending_choice(p.id, "cs_swap", "Betrayal: swap two Spies", opts)
            elif k == "cs_swap":
                a, q, b = v
                qq = gs.players[int(q)]
                p.spies_on_board[a] = p.spies_on_board.get(a, 0) - 1
                p.spies_on_board[b] = p.spies_on_board.get(b, 0) + 1
                qq.spies_on_board[b] = qq.spies_on_board.get(b, 0) - 1
                qq.spies_on_board[a] = qq.spies_on_board.get(a, 0) + 1
                for pl in (p, qq):
                    pl.spies_on_board = {x: n for x, n in pl.spies_on_board.items() if n > 0}
            elif k == "cs_envoy_team":
                p.extra_icons_this_turn = list(set(getattr(p, "extra_icons_this_turn", None) or [])
                                               | set(FACTIONS))
                if p.solari >= 1:
                    gs.add_pending_choice(p.id, "cs_envoy", "Envoy Team: pay 1 Solari to also "
                                                            "give it Graft?",
                                          [("graft", "Pay 1 Solari: Graft",
                                            {"_pay": {"solari": 1}, "cs_graft_any": 1}),
                                           ("decline", "No", {})])
            elif k == "cs_graft_any":
                p.cs_graft_any_turn = True
            elif k == "cs_reveal_swords":
                r, n = p.cs_raiding_party_round
                p.cs_raiding_party_round = (gs.round, (n if r == gs.round else 0) + int(v))
                if self.in_reveal(p.id):                 # already revealing: now
                    gs.swords_this_reveal[p.id] = gs.swords_this_reveal.get(p.id, 0) + int(v)
                    p.cs_raiding_party_round = (gs.round, 0)
                    gs.update_combat_strength(p.id)
            elif k == "cs_influence_shadow":
                facs = [f for f, h in gs.alliance_holder.items() if h is not None and h != p.id]
                opts = [(f, f"+1 {FNAME[f]} influence", {f"influence_{f}": 1}) for f in facs]
                if len(opts) == 1:
                    self.fx(p, opts[0][2])
                elif opts:
                    gs.add_pending_choice(p.id, "cs_influence", "Gain 1 influence", opts)
            elif k == "cs_apply_pressure":
                p.cs_apply_pressure_turn = self.turn_no
                p.solari += max(0, self._acq_avail(p) + p.cs_acq["used"]
                                if p.cs_acq["turn"] == self.turn_no else 0)
            elif k == "cs_minor_troops":
                before = p.troops_garrison
                self.fx(p, {"troops": int(v)})
                got = p.troops_garrison - before
                if not p.has_councilor and got:
                    p.undeployable_this_turn = getattr(p, "undeployable_this_turn", 0) + got
                    p.troops_recruited_this_turn = max(
                        0, getattr(p, "troops_recruited_this_turn", 0) - got)
            elif k == "cs_acquire_to_hand":
                seen, opts = set(), []
                for c in gs.imperium_row:
                    if c.cost <= int(v) and c.name not in seen:
                        seen.add(c.name)
                        opts.append((c.name, f"Acquire {c.name} ({c.cost}) to your hand",
                                     {"cs_acquire_named_hand": c.name}))
                if opts:
                    gs.add_pending_choice(p.id, "cs_acquire", "Acquire a card to your hand", opts)
            elif k == "cs_acquire_named_hand":
                card = next((c for c in gs.imperium_row if c.name == v), None)
                if card is not None:
                    gs.imperium_row.remove(card)
                    p.hand.append(card)
                    p.cards_acquired_this_turn = getattr(p, "cards_acquired_this_turn", 0) + 1
                    self.note_acquired(p.id)
                    gs.refill_imperium_row()
                    gs._trigger_acquire_effects(p.id, card)
                    if gs.use_choam:
                        gs.check_acquire_contracts(p.id, card.name)
            elif k == "cs_trash_intrigue_for":
                seen, opts = set(), []
                for ic in p.intrigue_cards:
                    if ic.name not in seen:
                        seen.add(ic.name)
                        opts.append((f"trashint:{ic.name}", f"Trash {ic.name}",
                                     {"cs_trash_intrigue_named": ic.name, **v}))
                if opts:
                    opts.append(("decline", "Don't", {}))
                    gs.add_pending_choice(p.id, "cs_trash_intrigue",
                                          "Trash an Intrigue card for a reward", opts)
            elif k == "cs_trash_intrigue_named":
                ic = next((c for c in p.intrigue_cards if c.name == v), None)
                if ic is not None:
                    p.intrigue_cards.remove(ic)
            elif k == "cs_trash_starter_for":
                from src.game.cards.card import CardType
                seen, opts = set(), []
                for c in p.hand:
                    if c.card_type == CardType.STARTER and c.name not in seen:
                        seen.add(c.name)
                        opts.append((f"trash:{c.name}", f"Trash {c.name}",
                                     {"cs_trash_hand_named": c.name, **v}))
                if opts:
                    opts.append(("decline", "Don't", {}))
                    gs.add_pending_choice(p.id, "cs_trash_starter",
                                          "Trash a starting card from your hand", opts)
            elif k == "cs_trash_hand_named":
                card = next((c for c in p.hand if c.name == v), None)
                if card is not None:
                    p.hand.remove(card)
                    gs._to_trash(p, card)
            elif k == "cs_lose_influence":
                self.fx(p, {"lose_influence_any": {}})
            elif k == "cs_lose_troops":
                self._lose_troops(p, int(v))
            elif k == "cs_trash_troops":
                n = int(v)
                take = min(n, p.troops_supply)
                p.troops_supply -= take
                n -= take
                take = min(n, p.troops_garrison - getattr(p, "commanders_garrison", 0))
                p.troops_garrison -= max(0, take)
            elif k == "cs_discard":
                EffectResolver._discard_worst(p)
            elif k == "cs_treachery":
                spec = v if isinstance(v, dict) else {}
                bonus = spec.get("bonus", {})
                opts = []
                for give in FACTIONS:
                    if p.influence[give] <= 0:
                        continue
                    for gain in FACTIONS:
                        if gain != give:
                            opts.append((f"{give}>{gain}",
                                         f"-1 {FNAME[give]}, +1 {FNAME[gain]}",
                                         {"_lose_influence": give, "_gain_influences": [gain],
                                          **bonus}))
                if opts:
                    if spec.get("may"):
                        opts.append(("decline", "Don't", {}))
                    gs.add_pending_choice(p.id, "cs_treachery",
                                          "Lose 1 influence -> gain 1 influence (different "
                                          "Factions)", opts)
            elif k == "cs_semuta":
                parts = {"trash": ({"trash": 1}, "trash a card"),
                         "consp": ({"cs_conspiracy": 1}, "Conspiracy"),
                         "intr": ({"intrigue": 1}, "1 Intrigue")}
                opts = []
                for a, b in (("trash", "consp"), ("trash", "intr"), ("consp", "intr")):
                    opts.append((f"{a}+{b}", f"{parts[a][1]} and {parts[b][1]}",
                                 {**parts[a][0], **parts[b][0]}))
                gs.add_pending_choice(p.id, "cs_semuta", "Semuta Music: choose two", opts)
            elif k == "cs_recall_agent":
                spaces = sorted(s for s, o in gs.agent_on_space.items() if o == p.id)
                opts = [(f"recall:{s}", f"Recall your Agent from {s}", {"cs_recall_at": s})
                        for s in spaces]
                if len(opts) == 1:
                    self.fx(p, opts[0][2])
                elif opts:
                    gs.add_pending_choice(p.id, "cs_recall", "Recall one of your Agents", opts)
            elif k == "cs_recall_at":
                if gs.agent_on_space.get(v) == p.id:
                    gs.agent_on_space[v] = None
                    p.agents_available += 1
            elif k == "cs_troop_to_conflict":
                if gs.current_conflict is not None and p.troops_supply > 0:
                    p.troops_supply -= 1
                    gs.troops_in_conflict[p.id] = gs.troops_in_conflict.get(p.id, 0) + 1
                    gs.update_combat_strength(p.id)
            elif k == "cs_if_no_swordmaster":
                if not p.has_swordmaster:
                    self.fx(p, v)
            elif k == "cs_if_persuasion_6":
                t, n = p.cs_persuasion_turn
                if t == self.turn_no and n >= 6:
                    self.fx(p, v)
            elif k == "cs_if_acquired_2":
                if p.cs_acq["turn"] == self.turn_no and p.cs_acq["n"] >= 2:
                    self.fx(p, v)
            elif k == "cs_open_rebellion":
                n = gs.num_players
                cost = 2 if n >= 4 else (3 if n == 3 else 4)
                gs.add_pending_optional_payment(p.id, {"spice": cost}, {"vp": 1},
                                                label="open_rebellion")
            elif k == "cs_terraform":
                self.terraform_owner = p.id
                for s in MAKER_SPACES:
                    self.terraform_solari[s] = 2
            elif k == "cs_terraform_take":
                s = getattr(gs, "_current_agent_space", None)
                if self.terraform_owner == p.id and self.terraform_solari.get(s):
                    p.solari += self.terraform_solari[s]
                    self.terraform_solari[s] = 0
            elif k == "cs_terraform_vp":
                if self.terraform_owner == p.id and not any(self.terraform_solari.values()):
                    p.gain_vp(1)
            elif k == "cs_follow_trail":
                if any(p.influence[f] >= 4 and gs.alliance_holder.get(f) not in (None, p.id)
                       for f in FACTIONS):
                    p.gain_vp(1)
            elif k == "cs_saint_alia":
                p.cs_all_bene = True
            elif k == "cs_spend_swords":
                gs.swords_this_reveal[p.id] = max(0, gs.swords_this_reveal.get(p.id, 0) - int(v))
                gs.update_combat_strength(p.id)
            elif k == "cs_ghola":
                card = next((c for c in gs.imperium_row if c.name == v), None)
                if card is not None:
                    if getattr(card, "cs_ongoing", None):
                        p.cs_ghola_ongoing = card.cs_ongoing
                    EffectResolver.resolve_agent_effects(card, p, gs)
            elif k == "cs_plans":
                n = self.cards_in_play(p)
                if n >= 5:
                    p.gain_vp(2)
                elif n == 4:
                    p.gain_vp(1)

    def _swap_options(self, p) -> List:
        gs = self.gs
        out = []
        mine = sorted(a for a, n in p.spies_on_board.items() if n > 0)
        for q in gs.players:
            if q.id == p.id:
                continue
            for b in sorted(x for x, n in q.spies_on_board.items() if n > 0):
                if p.spies_on_board.get(b):
                    continue
                for a in mine:
                    if not q.spies_on_board.get(a):
                        out.append((a, q.id, b))
        return out

    def _choose(self, p, spec: Dict) -> None:
        """Pick one option (or all, when `both_if` holds)."""
        from src.game.choices import affordable, effect_possible
        options = spec.get("options", [])
        both = spec.get("both_if")
        if both and EffectResolver.cond_holds(both, p, self.gs):
            for o in options:
                self.fx(p, o)
            return
        opts = []
        for i, o in enumerate(options):
            if not affordable(self.gs, p, o):
                continue
            plain = {kk: vv for kk, vv in o.items() if not kk.startswith("_")}
            if plain and not effect_possible(self.gs, p, plain):
                continue
            if not self._option_ok(p, o):
                continue
            from src.game.choices import _fx
            opts.append((f"o{i}", o.get("label", _fx(o) or "Pay"), o))
        if spec.get("may", True):
            opts.append(("decline", "Neither", {}))
        if not [o for o in opts if o[0] != "decline"]:
            return
        if len(opts) == 1:
            self.fx(p, opts[0][2])
            return
        self.gs.add_pending_choice(p.id, "cs_choose", spec.get("prompt", "Choose one"), opts)

    def _option_ok(self, p, o: Dict) -> bool:
        gs = self.gs
        if "cs_lose_troops" in o:
            return p.troops_garrison + gs.troops_in_conflict.get(p.id, 0) >= int(o["cs_lose_troops"])
        if "cs_trash_troops" in o:
            return p.troops_supply + p.troops_garrison >= int(o["cs_trash_troops"])
        if "cs_discard" in o:
            return bool(p.hand)
        return True

    # ------------------------------------------------------------------
    # engine hooks
    # ------------------------------------------------------------------
    def extra_icons(self, pid: int, card) -> set:
        p = self._p(pid)
        icons = set()
        if self.active(p, "second_sight"):
            icons |= {"emperor", "spacing_guild", "bene_gesserit", "fremen",
                      "landsraad", "city", "desert"}
        if self.has_played(p, "Personal Shuttle"):
            icons |= {"landsraad", "city", "desert"}
        if card.name == "Shadow Council" and p.has_councilor:
            icons |= {"emperor", "spacing_guild", "bene_gesserit", "fremen",
                      "landsraad", "city", "desert"}
        return icons

    def graft_any(self, pid: int) -> bool:
        return bool(self._p(pid).cs_graft_any_turn)

    def space_cost(self, pid: int, cost: Dict, playing=()) -> Dict:
        """Guild Negotiator: 3 Spacing Guild influence -> board space costs 1 less."""
        p = self._p(pid)
        if p.influence["spacing_guild"] < 3:
            return cost
        on = self.active(p, "guild_negotiator") or any(
            getattr(c, "cs_ongoing", None) == "guild_negotiator" for c in playing)
        if not on:
            return cost
        return {k: max(0, v - 1) if k in ("water", "spice", "solari") else v
                for k, v in cost.items()}

    def row_cost(self, pid: int, card) -> int:
        p = self._p(pid)
        if self.has_played(p, "Unlock Memories"):
            return max(0, card.cost - 1)
        return card.cost

    def on_turn_change(self, ended_pid: Optional[int] = None) -> None:
        self.turn_no += 1
        if ended_pid is not None:
            p = self._p(ended_pid)
            p.cs_turn_ended_round = self.gs.round
            p.cs_graft_any_turn = False
            p.cs_grafted_this_turn = False
            p.extra_icons_this_turn = None        # Envoy Team / Edict: "this turn" only

    def on_agent_turn_start(self, pid: int, cards: List) -> None:
        p = self._p(pid)
        p.cs_played_now = list(cards)
        p.cs_grafted_this_turn = len(cards) == 2
        for c in cards:
            if getattr(c, "cs_ongoing", None):
                p.cs_agent_cards.append(c)

    def on_agent_placed(self, pid: int, space: str, cards: List) -> None:
        """After the space and card effects (before contracts / techs)."""
        gs, p = self.gs, self._p(pid)
        if len(cards) == 2:                           # sent using grafted cards
            if self.active(p, "master_researcher"):
                for c in p.cs_agent_cards:
                    if getattr(c, "cs_ongoing", None) == "master_researcher" and \
                            any(x is c for x in p.in_play):
                        self.fx(p, {"spice": 1})
            if self.active(p, "geneticist"):
                for c in p.cs_agent_cards:
                    if getattr(c, "cs_ongoing", None) == "geneticist" and \
                            any(x is c for x in p.in_play):
                        self.fx(p, {"draw": 1})
            if p.leader is not None and p.leader.name == "Scytale" \
                    and p.cs_servant_round != gs.round:
                p.cs_servant_round = gs.round          # Tleilaxu Servant
                self.fx(p, {"solari": 1})
        from src.game.board.board import SPACE_ICONS
        icon = SPACE_ICONS.get(space)
        for c in list(p.cs_played):
            h = c.hooks
            if space in MAKER_SPACES and "agent_maker" in h:
                self.fx(p, h["agent_maker"])
            if icon == "spacing_guild" and "agent_guild" in h:
                self.fx(p, h["agent_guild"])
            if icon == "city" and "agent_city" in h:
                self.fx(p, h["agent_city"])
        if space == ARRAKEEN and p.cs_keep and self.deck:
            gs.add_pending_choice(pid, "cs_keep_token",
                                  "Imperial Keep (once per game): draw 3 Conspiracy cards "
                                  "and keep one?",
                                  [("keep", "Use the Imperial Keep", {"cs_keep_use": 1}),
                                   ("decline", "Not now", {})])

    def on_influence_gained(self, pid: int, faction: str, amount: int) -> None:
        p = self._p(pid)
        for _ in range(max(0, int(amount))):
            for c in p.cs_agent_cards:
                if not any(x is c for x in p.in_play):
                    continue
                if getattr(c, "cs_ongoing", None) == "sway":
                    self.fx(p, {"spice": 1})
                elif getattr(c, "cs_ongoing", None) == "master_scheme" and p.hand:
                    self.fx(p, {"discard_then": {"draw": 1}})

    def on_persuasion(self, pid: int, amount: int) -> None:
        p = self._p(pid)
        if amount <= 0 or not self.in_reveal(pid) and getattr(self.gs, "_revealing_pid", None) != pid:
            return
        t, n = p.cs_persuasion_turn
        p.cs_persuasion_turn = (self.turn_no, (n if t == self.turn_no else 0) + amount)

    def on_reveal(self, pid: int, revealed: List) -> None:
        """Inside apply_reveal_turn, after the cards' reveal effects."""
        gs, p = self.gs, self._p(pid)
        p.cs_persuasion_turn = (self.turn_no, p.cs_persuasion_turn[1]
                                if p.cs_persuasion_turn[0] == self.turn_no else 0)
        swords = 0
        n_fed = sum(1 for c in revealed if c.name == "Fedaykin Commander")
        if n_fed:
            with_swords = sum(1 for c in revealed if c.swords > 0
                              or any("swords" in e for e in c.reveal_effects))
            swords += n_fed * with_swords
        if self.active(p, "crusade"):
            n_cr = sum(1 for c in p.cs_agent_cards if getattr(c, "cs_ongoing", None) == "crusade"
                       and any(x is c for x in p.in_play))
            swords += n_cr * len(revealed)
        r, n = p.cs_raiding_party_round
        if r == gs.round and n:
            swords += n
            p.cs_raiding_party_round = (r, 0)
        if self.edict_current == 9:
            swords += 1
        if p.leader is not None and p.leader.name == "Count Gorlu Synoche":
            swords += 1                                 # Fierce Warriors
        if swords:
            gs.swords_this_reveal[pid] = gs.swords_this_reveal.get(pid, 0) + swords
        for c in list(p.cs_played):
            if "reveal" in c.hooks:
                self.fx(p, c.hooks["reveal"])

    def on_reveal_end(self, pid: int) -> None:
        """END_REVEAL, before the cards are cleaned up."""
        p = self._p(pid)
        for c in list(p.cs_played):
            if "reveal_end" in c.hooks:
                self.fx(p, c.hooks["reveal_end"])
        p.cs_agent_cards = []
        p.cs_played_now = []
        p.cs_ghola_ongoing = None

    def on_round_start(self) -> None:
        gs = self.gs
        for p in gs.players:
            p.cs_agent_cards = []
            for c in list(p.cs_played):
                if "round_start" in c.hooks:
                    self.fx(p, c.hooks["round_start"])
        if self.use_edicts:
            self._reveal_edict()

    def on_acquire(self, pid: int, card) -> None:
        p = self._p(pid)
        self.note_acquired(pid)
        if card.name == "The Spice Must Flow":
            for c in list(p.cs_played):
                if "acquire_tsmf" in c.hooks:
                    self.fx(p, c.hooks["acquire_tsmf"])

    def topdeck(self, pid: int) -> bool:
        p = self._p(pid)
        return self.has_played(p, "Circle of Conspirators") and p.has_councilor

    def on_tech_acquired(self, pid: int) -> None:
        p = self._p(pid)
        for c in list(p.cs_played):
            if "tech" in c.hooks:
                self.fx(p, c.hooks["tech"])

    def on_win_conflict(self, pid: int) -> None:
        p = self._p(pid)
        for c in list(p.cs_played):
            if "win" in c.hooks:
                self.fx(p, c.hooks["win"])
        if self.edict_current == 16:
            self.fx(p, {"intrigue": 1})

    def combat_reward_bonus(self, pid: int) -> Dict:
        """Sand Spider's Sand Torpedo: +1 spice to any Conflict reward earned."""
        p = self._p(pid)
        if p.cs_torpedo_round == self.gs.round:
            return {"spice": 1}
        return {}

    def on_combat_start(self) -> None:
        gs = self.gs
        if self.edict_current == 3:
            for p in gs.players:
                if gs.troops_in_conflict.get(p.id, 0) <= 1:
                    self.fx(p, {"spice": 1})
        if self.edict_current == 17:
            for p in gs.players:
                if gs.troops_in_conflict.get(p.id, 0) >= 2:
                    gs.add_pending_trash(p.id, 1)

    def after_step(self) -> None:
        """After every engine step: 'when discarded' triggers (without
        Bloodlines), Steady Spice Supply."""
        gs = self.gs
        if gs.bl is None:
            for p in gs.players:
                done, p.bl_discarded = p.bl_discarded, []
                for card in done:
                    eff = getattr(card, "bl_on_discard", None)
                    if eff:
                        self.fx(p, eff)
        for p in gs.players:
            if (self.has_played(p, "Steady Spice Supply") and gs.in_own_turn(p.id)
                    and getattr(p, "spice_gained_this_turn", 0) >= 3
                    and p.cs_steady_turn != getattr(p, "turn_serial", 0)):
                p.cs_steady_turn = getattr(p, "turn_serial", 0)
                gs.draw_cards_for_player(p.id, 1)

    def current_wait_player(self) -> Optional[int]:
        """Round-start Edict choices: who must decide before the first turn."""
        if not self.round_start_wait:
            return None
        gs = self.gs
        for pid in gs.turn_order:
            if gs._has_mandatory_pending_for(pid):
                return pid
        self.round_start_wait = False
        return None

    # ------------------------------------------------------------------
    # Imperial Edicts
    # ------------------------------------------------------------------
    def _reveal_edict(self) -> None:
        gs = self.gs
        self.edict_current = None
        while self.edict_deck:
            e = self.edict_deck.pop(0)
            spec = EDICTS[e]
            self._note(f"Imperial Edict {e}: {spec['text']}")
            if spec["type"] == "mission":
                self.missions.append(e)
                continue
            self.edict_current = e
            if spec["type"] == "immediate":
                for pid in gs.turn_order:
                    p = self._p(pid)
                    if "each" in spec:
                        self.fx(p, spec["each"])
                    if "choice" in spec:
                        self.fx(p, spec["choice"])
                if any(gs._has_mandatory_pending_for(q) for q in range(gs.num_players)):
                    self.round_start_wait = True
            break

    # ------------------------------------------------------------------
    # Endgame
    # ------------------------------------------------------------------
    def endgame(self) -> None:
        gs = self.gs
        for p in gs.players:
            # Endgame-playable cards still in hand: flip what is needed and
            # play them if they score.
            for card in list(p.cs_hand):
                if not card.endgame or card.needs:
                    continue
                if not self._would_score(p, card, extra=1):
                    continue
                while self.flipped(p) < card.cost:
                    idx = next((i for i in self.unflipped(p)
                                if self.chip_flippable(p.id, i, endgame=True)), None)
                    if idx is None:
                        break
                    self.flip_chip(p.id, idx)
                if self.can_play(p.id, card, endgame=True):
                    self.play(p.id, card.name, endgame=True)
            for c in list(p.cs_played):
                if "endgame" in c.hooks:
                    self.fx(p, c.hooks["endgame"])
            for m in p.cs_missions:
                p.gain_vp(EDICTS[m].get("vp", 1))

    def _would_score(self, p, card: ConspiracyCard, extra: int = 0) -> bool:
        gs = self.gs
        if card.name == "Follow the Trail":
            return any(p.influence[f] >= 4 and gs.alliance_holder.get(f) not in (None, p.id)
                       for f in FACTIONS)
        if card.name == "Plans Within Plans Within Plans":
            return self.cards_in_play(p) + extra >= 4
        return False

    # ------------------------------------------------------------------
    # observation helpers (UI / AI)
    # ------------------------------------------------------------------
    def public_state(self, viewer: Optional[int] = None) -> Dict:
        gs = self.gs
        out = {"vp_goal": self.vp_goal, "deck": len(self.deck), "discard":
               [c.name for c in self.discard], "chip_bank": len(self.chip_bank),
               "edict": self.edict_current,
               "edict_text": EDICTS[self.edict_current]["text"] if self.edict_current else None,
               "missions": [{"id": m, "text": EDICTS[m]["text"]} for m in self.missions],
               "terraform": dict(self.terraform_solari), "players": []}
        for p in gs.players:
            d = {"id": p.id, "hand_count": len(p.cs_hand),
                 "played": [{"name": c.name, "text": c.text} for c in p.cs_played],
                 "chips": [{"kind": c["kind"], "label": chip_label(c["kind"]),
                            "flipped": c["flipped"]} for c in p.cs_chips],
                 "keep": p.cs_keep, "stoneburners": p.cs_stoneburners,
                 "missions": list(p.cs_missions), "all_bene": p.cs_all_bene}
            if viewer is None or viewer == p.id:
                d["hand"] = [{"name": c.name, "cost": c.cost, "ongoing": c.ongoing,
                              "text": c.text} for c in p.cs_hand]
            out["players"].append(d)
        return out
