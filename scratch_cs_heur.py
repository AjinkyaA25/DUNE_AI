"""Heuristic AIs play Conspiracy games: python scratch_cs_heur.py N [spec...]"""
import sys, time, collections
import numpy as np
from src.data.card_definitions import setup_game
from src.ai.agents import make_agent
from src.az.mcts import active, legal
from src.game.gameState import ActionType

def run(seed, specs, n=4, edicts=False):
    gs = setup_game(num_players=n, seed=seed, use_bloodlines=True, use_conspiracy=True, cs_edicts=edicts)
    gs.cs_log = []
    ag = [make_agent(specs[i % len(specs)], seed=seed * 10 + i) for i in range(n)]
    steps = 0
    while not gs.game_over and steps < 8000:
        pid = active(gs)
        acts = legal(gs, pid)
        a = ag[pid].select_action(gs, pid, acts) if len(acts) > 1 else acts[0]
        _, _, _, info = gs.step(a)
        if info.get("error"):
            raise RuntimeError(f"{info['error']} {a}")
        steps += 1
    return gs

if __name__ == "__main__":
    N = int(sys.argv[1]); specs = sys.argv[2:] or ["heuristic"]
    wins = collections.Counter(); vps = []; rounds = []; played = collections.Counter()
    t = time.time()
    for s in range(N):
        gs = run(s, specs, edicts=bool(s % 2))
        wins[specs[gs.winner % len(specs)] + f"@{gs.winner}"] += 1
        vps.append([p.victory_points for p in gs.players]); rounds.append(gs.round)
        for e in gs.cs_log: played[e[2]] += 1
    print("time/game", round((time.time() - t) / N, 2), "s")
    print("wins", dict(wins)); print("mean VP", np.mean(vps, 0).round(2), "rounds", np.mean(rounds))
    print("top played", played.most_common(12))
