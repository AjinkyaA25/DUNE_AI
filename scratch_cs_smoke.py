"""Random-play smoke test for Conspiracy games: python scratch_cs_smoke.py N [players]"""
import sys, traceback, collections
import numpy as np
from src.data.card_definitions import setup_game
from src.game.gameState import ActionType
from src.az.mcts import active, legal

def play(seed, n=4, edicts=False, leaders=None, verbose=False):
    gs = setup_game(num_players=n, seed=seed, use_bloodlines=True, use_conspiracy=True,
                    cs_edicts=edicts, leaders=leaders)
    rng = np.random.default_rng(seed)
    steps = 0
    kinds = collections.Counter()
    while not gs.game_over and steps < 6000:
        pid = active(gs)
        acts = legal(gs, pid)
        a = acts[rng.integers(len(acts))]
        _, _, _, info = gs.step(a)
        if info.get("error"):
            raise RuntimeError(f"step error {info['error']} on {a}")
        kinds[a.action_type.value] += 1
        if a.action_type == ActionType.CS_ACTION:
            kinds["cs:" + a.choice.split(":")[0]] += 1
        if a.graft_card_name:
            kinds["graft"] += 1
        steps += 1
    return gs, steps, kinds

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tot = collections.Counter(); fails = 0; unfinished = 0
    for s in range(N):
        try:
            gs, steps, k = play(s, n, edicts=(s % 2 == 1))
            tot += k
            if not gs.game_over:
                unfinished += 1
                print("unfinished seed", s, gs.round, gs.phase)
        except Exception:
            fails += 1
            print("seed", s); traceback.print_exc()
            if fails > 3: break
    print("fails", fails, "unfinished", unfinished)
    print({k: v for k, v in tot.items() if k.startswith(("cs", "graft"))})
