"""Dune: Imperium - Conspiracy rules (src/game/conspiracy)."""
import pytest

from src.data.card_definitions import setup_game
from src.game.gameState import ActionType, GameAction, Phase
from src.game.conspiracy.cards import (
    create_conspiracy_cards, create_conspiracy_imperium_cards, conspiracy_deck)


def new_game(n=4, seed=1, leaders=None, edicts=False, finish_draft=True):
    gs = setup_game(num_players=n, seed=seed, use_bloodlines=True, use_conspiracy=True,
                    leaders=leaders, cs_edicts=edicts)
    if finish_draft:
        draft(gs)
    return gs


def draft(gs):
    """Resolve every setup choice with its first option."""
    guard = 0
    while gs.phase == Phase.SETUP and guard < 200:
        pid = gs.get_current_player_id()
        acts = gs.get_valid_actions(pid)
        gs.step(acts[0])
        guard += 1
    assert gs.phase == Phase.PLAYER_TURNS


def card(name):
    return next(c for c in create_conspiracy_imperium_cards() if c.name == name)


def ccard(name):
    return next(c for c in create_conspiracy_cards() if c.name == name)


def resolve_all(gs, pid, prefer=None):
    """Resolve pending choices for pid, picking `prefer` keys when offered."""
    for _ in range(30):
        if not gs._has_mandatory_pending_for(pid):
            return
        acts = gs.get_valid_actions(pid)
        pick = acts[0]
        if prefer:
            for a in acts:
                if a.choice in prefer or (a.action_type == ActionType.RESOLVE_OPTIONAL
                                          and a.accept_optional and "accept" in prefer):
                    pick = a
                    break
        gs.step(pick)


# ---------------------------------------------------------------- setup

def test_vp_goal_by_player_count():
    g4 = new_game(4)
    assert g4.vp_goal == 10 and all(p.victory_points == 0 for p in g4.players)
    g3 = new_game(3)
    assert g3.vp_goal == 11 and all(p.victory_points == 1 for p in g3.players)
    g2 = new_game(2)
    assert g2.vp_goal == 11


def test_draft_gives_four_cards_each():
    for n in (2, 3, 4):
        gs = new_game(n, seed=3)
        for p in gs.players:
            assert len(p.cs_hand) == 4, (n, p.id, p.cs_hand)
        names = [c.name for p in gs.players for c in p.cs_hand] + [c.name for c in gs.cs.deck]
        assert len(names) == len(set(names)) == len(conspiracy_deck())


def test_edric_extensive_plans_keeps_an_extra_card():
    gs = new_game(4, leaders=["Edric", "Muad'Dib", "Chani", "Hayt"])
    ed = gs.players[0]
    assert len(ed.cs_hand) == 5
    assert not any(c.name == "Signet Ring" for c in ed.deck + ed.hand + ed.discard)
    assert ed.water == 0


def test_starting_chips_and_conspirator_reserve():
    gs = new_game()
    for p in gs.players:
        assert [c["kind"] for c in p.cs_chips] == ["start_sword", "start_acquire"]
        assert p.cs_keep and p.cs_stoneburners == 1
    assert len(gs.reserve_conspirator) == 8


def test_deck_contains_conspiracy_imperium_and_intrigues():
    gs = setup_game(num_players=4, seed=0, use_bloodlines=True, use_conspiracy=True)
    names = {c.name for c in gs.imperium_deck + gs.imperium_row}
    assert {"Alia's Fane", "Second Sight", "Tleilaxu Geneticist"} <= names
    intr = {c.name for c in gs.intrigue_deck}
    assert {"Betrayal", "Spycraft", "Warlord"} <= intr


def test_raid_only_cards_left_out():
    names = {c.name for c in conspiracy_deck()}
    assert "Military Domination" not in names and "Spice Raider" not in names
    assert "Unfettered Progress" not in names


# ---------------------------------------------------------------- chips / cards

def test_flip_resource_chip_and_play_ongoing_card():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    p.cs_chips += [{"kind": "spice", "flipped": False}, {"kind": "water", "flipped": False}]
    p.spice, p.water = 3, 2
    acts = {a.choice for a in gs.get_valid_actions(pid) if a.action_type == ActionType.CS_ACTION}
    assert "flip:2" in acts and "flip:3" in acts
    gs.step(GameAction(ActionType.CS_ACTION, pid, choice="flip:2"))
    gs.step(GameAction(ActionType.CS_ACTION, pid, choice="flip:3"))
    assert p.spice == 2 and p.water == 1 and gs.cs.flipped(p) == 2
    p.cs_hand.append(ccard("Path to Paradise"))       # 2 chips, ongoing
    gs.step(GameAction(ActionType.CS_ACTION, pid, choice="play:Path to Paradise"))
    assert any(c.name == "Path to Paradise" for c in p.cs_played)
    assert gs.cs.flipped(p) == 0 and len(p.cs_chips) == 2      # paid chips left the game


def test_immediate_card_costs_spice():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    p.cs_hand.append(ccard("Political Ally"))
    p.spice = 3
    i0 = len(p.intrigue_cards)
    gs.step(GameAction(ActionType.CS_ACTION, pid, choice="play:Political Ally"))
    resolve_all(gs, pid)
    assert p.spice == 0 and len(p.intrigue_cards) == i0 + 1
    assert sum(p.influence.values()) == 1
    assert gs.cs.discard[-1].name == "Political Ally"


def test_starting_sword_chip_gives_two_chips_on_reveal():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    gs.step(GameAction(ActionType.REVEAL_TURN, pid))
    resolve_all(gs, pid)
    gs.swords_this_reveal[pid] = 3
    n0 = len(p.cs_chips)
    gs.step(GameAction(ActionType.CS_ACTION, pid, choice="flip:0"))
    assert p.cs_chips[0]["flipped"] and len(p.cs_chips) == n0 + 2
    assert gs.swords_this_reveal[pid] == 2


def test_conspiracy_icon_choice():
    gs = new_game()
    p = gs.players[0]
    gs.cs.conspiracy_icon(p)
    pc = gs.pending_choice_for(0)
    keys = [o[0] for o in pc.options]
    assert "chip" in keys and any(k.startswith("flipfree:") for k in keys)
    gs.pending_choices.remove(pc)
    gs.cs.resolve_effect({"cs_flip_free": 1}, p)          # starting acquire chip, free
    assert p.cs_chips[1]["flipped"] and len(p.cs_chips) == 4


# ---------------------------------------------------------------- graft

def _hand(gs, pid, names):
    p = gs.players[pid]
    p.deck += p.hand
    p.hand = [card(n) if n not in ("Dagger", "Signet Ring", "Diplomacy") else
              next(c for c in p.deck if c.name == n) for n in names]
    for c in p.hand:
        if c in p.deck:
            p.deck.remove(c)


def test_graft_card_cannot_be_played_alone_but_with_a_partner():
    gs = new_game()
    pid = gs.get_current_player_id()
    _hand(gs, pid, ["Combined Forces", "Dagger"])
    agent = [a for a in gs.get_valid_actions(pid) if a.action_type == ActionType.AGENT_TURN]
    assert not any(a.card_name == "Combined Forces" and not a.graft_card_name for a in agent)
    pair = [a for a in agent if a.graft_card_name]
    assert pair, "a grafted play is offered"
    # Dagger has only Landsraad; Combined Forces gives City / Spice Trade too
    spaces = {a.space_name for a in pair}
    assert "Arrakeen" in spaces or "Spice Refinery" in spaces


def test_graft_resolves_both_cards_and_master_researcher():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    _hand(gs, pid, ["Master Researcher", "Spice Merchant", "Dagger"])
    a = next(a for a in gs.get_valid_actions(pid)
             if a.action_type == ActionType.AGENT_TURN and a.graft_card_name
             and {a.card_name, a.graft_card_name} == {"Master Researcher", "Spice Merchant"}
             and a.space_name == "Imperial Basin")
    spice0, hand0 = p.spice, len(p.hand)
    gs.step(a)
    resolve_all(gs, pid)
    for x in list(gs.get_valid_actions(pid)):
        if x.action_type == ActionType.RESOLVE_CHOICE and x.choice.startswith("claim"):
            gs.step(x)
    assert {c.name for c in p.in_play} >= {"Master Researcher", "Spice Merchant"}
    # Imperial Basin 1 spice + Spice Merchant 1 + Master Researcher 1 (grafted)
    assert p.spice >= spice0 + 3
    assert p.cs_grafted_this_turn or gs.get_current_player_id() != pid


def test_graft_card_without_icons_takes_partner_icons():
    gs = new_game()
    pid = gs.get_current_player_id()
    _hand(gs, pid, ["Tleilaxu Geneticist", "Diplomacy"])
    agent = [a for a in gs.get_valid_actions(pid) if a.action_type == ActionType.AGENT_TURN]
    assert all(a.graft_card_name for a in agent if "Tleilaxu Geneticist" in
               (a.card_name, a.graft_card_name))
    assert any(a.graft_card_name for a in agent)


# ---------------------------------------------------------------- ongoing boxes

def test_guild_negotiator_reduces_space_costs():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    p.influence["spacing_guild"] = 3
    gn = card("Guild Negotiator")
    assert gs._space_cost(pid, "Hagga Basin", (gn,)).get("water", 0) == 0
    assert gs._space_cost(pid, "Hagga Basin").get("water", 0) == 1


def test_sway_of_the_guild_spice_per_influence():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    sw = card("Sway of the Guild")
    p.in_play.append(sw)
    p.cs_agent_cards.append(sw)
    s0 = p.spice
    gs.gain_influence_with_check(pid, "fremen", 1)
    assert p.spice == s0 + 1


def test_second_sight_and_personal_shuttle_icons():
    gs = new_game()
    pid = 0
    p = gs.players[pid]
    ss = card("Second Sight")
    p.in_play.append(ss)
    p.cs_agent_cards.append(ss)
    conv = next(c for c in p.deck + p.hand if c.name == "Convincing Argument")
    assert "fremen" in gs.card_agent_icons(pid, conv)
    p.cs_agent_cards = []
    p.cs_played.append(ccard("Personal Shuttle"))
    icons = gs.card_agent_icons(pid, conv)
    assert {"landsraad", "city", "desert"} <= icons and "fremen" not in icons


def test_unlock_memories_row_cost():
    gs = new_game()
    p = gs.players[0]
    c = gs.imperium_row[0]
    p.cs_played.append(ccard("Unlock Memories"))
    assert gs.row_cost(0, c) == max(0, c.cost - 1)


# ---------------------------------------------------------------- Imperial Keep

def test_imperial_keep_at_arrakeen():
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    _hand(gs, pid, ["Signet Ring", "Dagger"])
    a = next(a for a in gs.get_valid_actions(pid) if a.action_type == ActionType.AGENT_TURN
             and a.space_name == "Arrakeen" and not a.use_infiltrate)
    n0 = len(p.cs_hand)
    gs.step(a)
    resolve_all(gs, pid, prefer=["keep"] + [f"keep:{c.name}" for c in gs.cs.deck[:3]])
    assert not p.cs_keep
    assert len(p.cs_hand) == n0 + 1


# ---------------------------------------------------------------- endgame / hooks

def test_plans_within_plans_endgame():
    gs = new_game()
    p = gs.players[1]
    for n in ("Plans Within Plans Within Plans", "Inspiration", "Onslaught", "Qizarate Temple"):
        p.cs_played.append(ccard(n))
    v0 = p.victory_points
    gs.cs.endgame()
    assert p.victory_points == v0 + 1


def test_follow_the_trail_played_at_endgame_from_hand():
    gs = new_game()
    p, q = gs.players[0], gs.players[1]
    p.cs_hand.append(ccard("Follow the Trail"))
    p.cs_chips.append({"kind": "solari", "flipped": False})
    p.solari = 2
    p.influence["fremen"] = 4
    q.influence["fremen"] = 5
    gs.alliance_holder["fremen"] = 1
    v0 = p.victory_points
    gs.cs.endgame()
    assert p.victory_points == v0 + 1


def test_fanatical_following_round_start():
    gs = new_game()
    p = gs.players[2]
    p.cs_played.append(ccard("Fanatical Following"))
    t0 = gs.troops_in_conflict.get(2, 0)
    gs.cs.on_round_start()
    assert gs.troops_in_conflict[2] == t0 + 1


def test_tsmf_acquire_hooks():
    gs = new_game()
    p = gs.players[0]
    for n in ("Refitted Harvesters", "Inner Sanctum", "Form Coalition"):
        p.cs_played.append(ccard(n))
    w, s, i = p.water, p.spice, len(p.intrigue_cards)
    gs.acquire_reserve_card(0, "spice_must_flow")
    assert p.water == w + 1 and p.spice == s + 1 and len(p.intrigue_cards) == i + 1


# ---------------------------------------------------------------- leaders

def test_alia_setup_and_round_start():
    gs = new_game(leaders=["Alia Atreides", "Muad'Dib", "Chani", "Hayt"])
    p = gs.players[0]
    assert p.troops_garrison == 1
    assert gs.troops_in_conflict.get(0, 0) == 1     # round 1 start


def test_gorlu_fierce_warriors():
    gs = new_game(leaders=["Count Gorlu Synoche", "Muad'Dib", "Chani", "Hayt"])
    pid = gs.get_current_player_id()
    if pid != 0:
        pytest.skip("first player not Gorlu")
    p = gs.players[0]
    p.hand = [c for c in p.hand if c.swords == 0]
    gs.step(GameAction(ActionType.REVEAL_TURN, 0))
    assert gs.swords_this_reveal[0] >= 1


def test_sand_spider_torpedo_is_a_unit():
    gs = new_game(leaders=["Sand Spider", "Muad'Dib", "Chani", "Hayt"])
    p = gs.players[0]
    from src.game.conspiracy.leaders import spider_signet
    spider_signet(p, gs)
    assert 0 in gs.get_combat_participants()
    gs.update_combat_strength(0)
    assert gs.combat_strength[0] >= 1
    assert gs.cs.combat_reward_bonus(0) == {"spice": 1}


def test_scytale_signet_may_graft():
    gs = new_game(leaders=["Scytale", "Muad'Dib", "Chani", "Hayt"])
    p = gs.players[0]
    ring = next(c for c in p.deck + p.hand + p.discard if c.name == "Signet Ring")
    dag = next(c for c in p.deck + p.hand + p.discard if c.name == "Dagger")
    assert gs.can_graft(0, ring, dag)
    assert not gs.can_graft(1, ring, dag)


def test_hayt_ghola_copies_row_card():
    gs = new_game(leaders=["Hayt", "Muad'Dib", "Chani", "Edric"])
    p = gs.players[0]
    from src.game.conspiracy.leaders import hayt_signet
    gs.imperium_row[0] = card("Victory Plaza")        # cost 1, Agent: draw a card
    gs.imperium_row[1] = card("Spice Merchant")       # cost 2, Graft
    p.solari = 0
    p.cs_played_now, p.cs_grafted_this_turn = [], False
    hayt_signet(p, gs)
    pc = gs.pending_choice_for(0)
    assert pc is not None and any(o[0] == "copy:Victory Plaza" for o in pc.options)
    assert not any(o[0] == "copy:Spice Merchant" for o in pc.options)   # FAQ: Graft needs a graft
    h0 = len(p.hand)
    gs.step(GameAction(ActionType.RESOLVE_CHOICE, 0, choice="copy:Victory Plaza"))
    assert len(p.hand) == h0 + 1


def test_hayt_grafted_ring_must_copy_a_graft_card():
    gs = new_game(leaders=["Hayt", "Muad'Dib", "Chani", "Edric"])
    p = gs.players[0]
    from src.game.conspiracy.leaders import hayt_signet
    gs.imperium_row[0] = card("Victory Plaza")
    gs.imperium_row[1] = card("Spice Merchant")       # Agent: 1 spice
    ring = next(c for c in p.deck + p.hand if c.name == "Signet Ring")
    dag = next(c for c in p.deck + p.hand if c.name == "Dagger")
    p.cs_played_now, p.cs_grafted_this_turn = [ring, dag], True
    s0 = p.spice
    hayt_signet(p, gs)                                # only one option: forced
    pc = gs.pending_choice_for(0)
    assert pc is None or {o[0] for o in pc.options} == {"copy:Spice Merchant"}
    if pc is not None:
        gs.step(GameAction(ActionType.RESOLVE_CHOICE, 0, choice="copy:Spice Merchant"))
    assert p.spice >= s0 + 1


# ---------------------------------------------------------------- edicts / full games

def test_edicts_reveal_each_round():
    gs = new_game(edicts=True, seed=5)
    assert gs.cs.edict_current is not None or gs.cs.missions


@pytest.mark.parametrize("n", [2, 3, 4])
def test_random_games_finish(n):
    import numpy as np
    from src.az.mcts import active, legal
    for seed in range(3):
        gs = setup_game(num_players=n, seed=100 + seed, use_bloodlines=True,
                        use_conspiracy=True, cs_edicts=bool(seed % 2))
        rng = np.random.default_rng(seed)
        steps = 0
        while not gs.game_over and steps < 6000:
            pid = active(gs)
            acts = legal(gs, pid)
            _, _, _, info = gs.step(acts[rng.integers(len(acts))])
            assert not info.get("error"), info
            steps += 1
        assert gs.game_over


def test_envoy_team_before_first_agent_turn():
    """Regression: Envoy Team played at the very start of the game."""
    gs = new_game()
    pid = gs.get_current_player_id()
    p = gs.players[pid]
    p.__dict__.pop("extra_icons_this_turn", None)
    p.solari = 1
    gs.cs.resolve_effect({"cs_envoy_team": 1}, p)
    assert {"emperor", "fremen"} <= set(p.extra_icons_this_turn)
    conv = next(c for c in p.deck + p.hand if c.name == "Convincing Argument")
    assert "fremen" in gs.card_agent_icons(pid, conv)


# ---------------------------------------------------------------- FAQ rulings (leaders)

def _hayt_game():
    gs = new_game(leaders=["Hayt", "Edric", "Scytale", "Sand Spider"])
    pid = next(p.id for p in gs.players if p.leader.name == "Hayt")
    while gs.get_current_player_id() != pid:           # Hayt takes a turn first
        gs.current_player_index = (gs.current_player_index + 1) % gs.num_players
    return gs, pid


def test_hayt_ghola_graft_card_needs_a_grafted_ring():
    gs, pid = _hayt_game()
    p = gs.players[pid]
    gs.imperium_row[0] = card("Combined Forces")        # Graft, cost 1
    gs.imperium_row[1] = card("Escort")                  # Graft, cost 1
    _hand(gs, pid, ["Signet Ring", "Dagger"])
    agent = [a for a in gs.get_valid_actions(pid) if a.action_type == ActionType.AGENT_TURN]
    # the Ring may be grafted to Dagger only because a Graft card can be copied
    assert any(a.graft_card_name and {a.card_name, a.graft_card_name} == {"Signet Ring", "Dagger"}
               for a in agent)
    # played alone, the Ring can't copy a Graft card
    from src.game.conspiracy.leaders import hayt_ghola_options
    p.cs_played_now, p.cs_grafted_this_turn = [p.hand[0]], False
    assert not hayt_ghola_options(p, gs, no_graft=True) or all(
        "Combined Forces" not in o[0] and "Escort" not in o[0]
        for o in hayt_ghola_options(p, gs, no_graft=True))
    assert {o[0] for o in hayt_ghola_options(p, gs, graft_only=True)} == \
        {"copy:Combined Forces", "copy:Escort"}


def test_hayt_ghola_costs_follow_unlock_memories():
    gs, pid = _hayt_game()
    p = gs.players[pid]
    from src.game.conspiracy.leaders import hayt_ghola_options
    gs.imperium_row[0] = card("Spice Merchant")         # cost 2
    names = lambda: {o[0]: o[1] for o in hayt_ghola_options(p, gs, no_graft=False)}
    p.solari = 0
    gs.imperium_row[0] = next(c for c in create_conspiracy_imperium_cards() if c.cost == 3
                              and c.agent_effects and not getattr(c, "cs_graft", False))
    nm = gs.imperium_row[0].name
    assert f"copy:{nm}" not in names()                   # cost 3 needs 2 Solari
    gs.row_cost = lambda pid_, c: c.cost - 1             # Unlock Memories: 1 less
    assert names().get(f"copy:{nm}", "").startswith("Copy")


def test_duncan_in_the_conflict_can_be_recalled():
    from src.game.gameState import DUNCAN_CONFLICT
    gs = new_game(leaders=["Duncan Idaho", "Edric", "Scytale", "Sand Spider"])
    pid = next(p.id for p in gs.players if p.leader.name == "Duncan Idaho")
    gs.duncan_in_conflict = {pid: 2}
    gs._duncan_fray_space = {pid: "Arrakeen"}
    gs._current_agent_space = "Imperial Privilege"
    assert DUNCAN_CONFLICT in gs._uplift_targets(pid)
    p = gs.players[pid]
    p.agents_placed = getattr(p, "agents_placed", 0)
    assert gs.uplift_agent(pid, DUNCAN_CONFLICT)
    assert not gs.duncan_in_conflict.get(pid)
    gs._current_agent_space = "Arrakeen"                  # not on the turn he went in
    gs.duncan_in_conflict = {pid: 2}
    assert DUNCAN_CONFLICT not in gs._uplift_targets(pid)
