"""Real-time latency and throughput benchmark for LLM-TFT Master+ modules."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import statistics
import sys
import time
from typing import Callable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.config import DATA_DIR
from coach.data_store import HotJSON
from coach.decision_engine import build_engine_advice, pool_report
from coach.game_tracker import GameTracker
from coach.matchmaking import MatchmakingTracker
from coach.meta_scorer import score_comps
from coach.parser import GameState, ShopSlot
from coach.positioning import Threat, UnitSpec, solve_cells
from coach.rl_store import CONTEXT_DIM, LinUCB, build_context
from coach.winprob import WinProbModel, board_features
from finetune.macro_sim import EnginePolicy, simulate_game


def _bench(fn: Callable[[], object], iters: int = 1000) -> Tuple[float, float]:
    times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    med = statistics.median(times_ms)
    p95 = times_ms[int(0.95 * len(times_ms))]
    return med, p95


def main() -> None:
    hj = HotJSON(DATA_DIR / "meta_comps.json", default=[])
    hj.get()

    state = GameState(
        stage="4-2",
        level=7,
        xp="24/48",
        gold=42,
        hp=65,
        shop=[
            ShopSlot(slot=1, name="Jhin", cost=4),
            ShopSlot(slot=2, name="Thresh", cost=4),
            ShopSlot(slot=3, name="Neeko", cost=1),
            ShopSlot(slot=4, name="Lucian", cost=2),
            ShopSlot(slot=5, name="Galio", cost=3),
        ],
        traits={"Classical": 3, "Arcanist": 2},
        board=["Thresh 2★", "Galio 2★", "Jhin 1★", "Lucian 2★"],
        items=["B.F. Sword", "Sparring Gloves"],
        screen_mode="planning_or_combat",
    )
    comp = {
        "name": "Classical Thresh",
        "playstyle": "Fast 8",
        "fit_level": "strong",
        "units": ["Thresh", "Jhin", "Lucian", "Galio", "Vladimir", "Mel", "Smeech", "K'Sante"],
        "carry": "Jhin",
        "three_star": [],
        "front": ["Thresh", "Galio", "K'Sante"],
    }
    tracker = GameTracker()
    tracker.owned = Counter({"Thresh": 3, "Jhin": 1, "Galio": 3, "Lucian": 3})
    scouted = Counter({"Jhin": 2, "Thresh": 1})
    rivals = Counter({"Jhin": 1, "Thresh": 1})

    bandit = LinUCB(d=CONTEXT_DIM)
    ctx = build_context(item_fit=10.0, hp=65, gold=42, stage="4-2")
    for i in range(40):
        bandit.update(f"Comp_{i}", ctx, 0.25)

    mt = MatchmakingTracker()
    mt.observe_sidebar("4-2", [f"p{i}" for i in range(1, 8)])
    for r, p in zip(("2-1", "2-2", "2-3", "2-5"), ("p1", "p2", "p3", "p4")):
        mt.record_fight(r, p)

    top_comps = score_comps(state.board, state.bench, [s.name for s in state.shop], state.traits, state.items, stage=state.stage)

    units_spec = [
        UnitSpec("Thresh", "front", range=1, is_main_tank=True),
        UnitSpec("Galio", "front", range=1),
        UnitSpec("Jhin", "back", range=4, is_carry=True),
        UnitSpec("Lucian", "back", range=4),
    ]
    threats = [(0.5, [Threat(1, 5, "cc", 2.0)]), (0.5, [Threat(4, 7, "assassin", 1.5)])]

    wp = WinProbModel()
    fa = board_features({"gold_value": 45, "n_2star": 3, "completed_items": 4, "level": 7})
    fb = board_features({"gold_value": 30, "n_2star": 1, "completed_items": 2, "level": 6})

    rows = [
        ("HotJSON.get", *_bench(hj.get, 1000), "< 0.05 ms (50 us)"),
        ("pool_report", *_bench(lambda: pool_report(state, comp, tracker.owned, scouted, rivals, tracker.cost_of), 1000), "< 1.0 ms"),
        ("LinUCB (40 arms)", *_bench(lambda: [bandit.score(f"Comp_{i}", ctx) for i in range(40)], 1000), "< 1.0 ms"),
        ("Matchmaking.next_pool", *_bench(lambda: mt.next_pool(3), 1000), "< 0.1 ms"),
        ("score_comps", *_bench(lambda: score_comps(state.board, state.bench, [s.name for s in state.shop], state.traits, state.items, stage=state.stage), 200), "< 5.0 ms"),
        ("build_engine_advice", *_bench(lambda: build_engine_advice(state, top_comps, tracker, scout_counts=(scouted, rivals)), 500), "< 50.0 ms"),
        ("positioning.solve_cells", *_bench(lambda: solve_cells(units_spec, "corner_left", threats, time_budget_ms=10.0), 100), "< 30.0 ms"),
        ("winprob.predict", *_bench(lambda: wp.predict(fa, fb), 1000), "< 0.2 ms"),
    ]

    print(f"{'Module / Function':<26} {'Median (ms)':>12} {'P95 (ms)':>12} {'Target':>20}")
    print("-" * 74)
    for name, med, p95, target in rows:
        print(f"{name:<26} {med:>12.4f} {p95:>12.4f} {target:>20}")

    policies = [EnginePolicy() for _ in range(8)]
    t0 = time.perf_counter()
    n_games = 100
    for i in range(n_games):
        simulate_game(policies, seed=i)
    elapsed = time.perf_counter() - t0
    gpm = (n_games / elapsed) * 60.0
    print("-" * 74)
    print(f"macro_sim (EnginePolicy): {gpm:.1f} games/min ({elapsed * 1000 / n_games:.2f} ms/game, target >= 1000 games/min)")


if __name__ == "__main__":
    main()
