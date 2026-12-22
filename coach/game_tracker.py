"""Shop tracking, auto-purchase detection, and champion pool flow estimator."""

from collections import Counter, deque
from pathlib import Path
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from coach.config import CHAMPION_COSTS_PATH, load_json, save_json
from coach.decision_engine import CHAMPS_PER_COST, SHOP_ODDS
from coach.parser import GameState, ShopSlot


def _stage_tuple(stage: Optional[str]) -> Optional[Tuple[int, int]]:
    if not stage:
        return None
    m = re.search(r"([1-8])-(\d+)", stage.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


class GameTracker:
    """Thread-safe tracker of shop observations, unit purchases, and pool flow."""

    def __init__(self, costs_path: Path = CHAMPION_COSTS_PATH) -> None:
        self._lock = threading.Lock()
        self._costs_path = Path(costs_path)
        raw_costs = load_json(self._costs_path, {}) or {}
        self.learned_costs: Dict[str, int] = {
            str(k): int(v) for k, v in raw_costs.items() if isinstance(v, (int, float))
        }
        self.owned: Counter = Counter()
        self.seen: Counter = Counter()
        self.level_hist: Counter = Counter()
        self.shops_counted: int = 0
        self.prev_shop: Dict[int, ShopSlot] = {}
        self.prev_stage: Optional[str] = None
        self.prev_gold: Optional[int] = None
        self.prev_mode: Optional[str] = None
        self.manual_recent: Dict[str, float] = {}
        self.events: Deque[str] = deque(maxlen=15)

    def reset(self) -> None:
        with self._lock:
            self._reset_unlocked()

    def _reset_unlocked(self) -> None:
        self.owned.clear()
        self.seen.clear()
        self.level_hist.clear()
        self.shops_counted = 0
        self.prev_shop.clear()
        self.prev_stage = None
        self.prev_gold = None
        self.prev_mode = None
        self.manual_recent.clear()
        self.events.clear()

    def cost_of(self, name: str) -> Optional[int]:
        with self._lock:
            return self.learned_costs.get(name)

    def add_owned(self, name: str, n: int = 1, manual: bool = False) -> None:
        if not name or n <= 0:
            return
        with self._lock:
            self.owned[name] += n
            if manual:
                self.manual_recent[name] = time.time()

    def remove_owned(self, name: str) -> None:
        if not name:
            return
        with self._lock:
            if name in self.owned:
                self.owned[name] -= 1
                if self.owned[name] <= 0:
                    del self.owned[name]

    def clear_owned(self) -> None:
        with self._lock:
            self.owned.clear()

    def owned_entries(self) -> List[str]:
        with self._lock:
            entries: List[str] = []
            for name, copies in self.owned.items():
                if copies <= 0:
                    continue
                stars = 3 if copies >= 9 else (2 if copies >= 3 else 1)
                entries.append(f"{name} {stars}★")
            return entries

    def _count_shop_unlocked(self, cur: Dict[int, ShopSlot], level: int) -> None:
        if not cur:
            return
        for slot in cur.values():
            self.seen[slot.name] += 1
        lvl = max(1, min(10, int(level or 1)))
        self.level_hist[lvl] += 1
        self.shops_counted += 1

    def flow_signals(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return self._flow_signals_unlocked()

    def _flow_signals_unlocked(self) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}
        for name, seen_cnt in self.seen.items():
            cost = self.learned_costs.get(name, 3)
            cost = max(1, min(5, int(cost)))
            pool_sz = CHAMPS_PER_COST.get(cost, 13)
            expected = 0.0
            for lvl, n_shops in self.level_hist.items():
                odds = SHOP_ODDS.get(lvl, SHOP_ODDS[5])[cost - 1]
                expected += n_shops * 5.0 * (odds / 100.0) / pool_sz

            ratio: Optional[float] = round(seen_cnt / expected, 2) if expected >= 1.0 else None
            if ratio is not None and ratio >= 1.4 and seen_cnt >= 3:
                flow = "nhiều"
            elif ratio is not None and expected >= 2.0 and ratio <= 0.4:
                flow = "ít"
            else:
                flow = "bt"

            result[name] = {
                "seen": seen_cnt,
                "expected": round(expected, 2),
                "ratio": ratio,
                "flow": flow,
            }
        return result

    def observe(self, state: GameState, now: Optional[float] = None) -> List[str]:
        now_ts = time.time() if now is None else now
        new_events: List[str] = []

        with self._lock:
            cur_stg_tup = _stage_tuple(state.stage)
            prev_stg_tup = _stage_tuple(self.prev_stage)
            if cur_stg_tup and prev_stg_tup and cur_stg_tup < prev_stg_tup:
                self._reset_unlocked()

            if state.screen_mode != "planning_or_combat":
                self.prev_stage = state.stage
                self.prev_mode = state.screen_mode
                return new_events

            # Learn champion costs
            cost_updated = False
            for s in state.shop:
                if s.cost and 1 <= s.cost <= 5 and self.learned_costs.get(s.name) != s.cost:
                    self.learned_costs[s.name] = s.cost
                    cost_updated = True
            if cost_updated:
                save_json(self._costs_path, self.learned_costs)

            cur: Dict[int, ShopSlot] = {s.slot: s for s in state.shop if s.slot is not None}

            if self.prev_stage == state.stage and self.prev_mode == "planning_or_combat":
                vanished = [slot for idx, slot in self.prev_shop.items() if idx not in cur]
                changed = [
                    (idx, slot) for idx, slot in cur.items()
                    if idx in self.prev_shop and self.prev_shop[idx].name != slot.name
                ]
                added = [slot for idx, slot in cur.items() if idx not in self.prev_shop]

                if (
                    vanished
                    and not changed
                    and not added
                    and self.prev_gold is not None
                    and state.gold < self.prev_gold
                ):
                    delta = self.prev_gold - state.gold
                    known_costs = [
                        v.cost if v.cost is not None else self.learned_costs.get(v.name)
                        for v in vanished
                    ]
                    valid_purchase = False
                    if all(c is not None for c in known_costs):
                        valid_purchase = delta == sum(int(c) for c in known_costs if c is not None)
                    else:
                        valid_purchase = len(vanished) <= delta <= 5 * len(vanished)

                    if valid_purchase:
                        for v in vanished:
                            recent_ts = self.manual_recent.get(v.name)
                            if recent_ts is not None and (now_ts - recent_ts) <= 10.0:
                                self.manual_recent.pop(v.name, None)
                                continue
                            self.owned[v.name] += 1
                            ev = f"Tự nhận mua: {v.name}"
                            self.events.append(ev)
                            new_events.append(ev)
                elif len(changed) + len(added) >= 2:
                    self._count_shop_unlocked(cur, state.level)
            else:
                if cur:
                    self._count_shop_unlocked(cur, state.level)

            self.prev_shop = cur
            self.prev_stage = state.stage
            self.prev_gold = state.gold
            self.prev_mode = state.screen_mode

        return new_events

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "owned": {k: v for k, v in self.owned.items() if v > 0},
                "shops_counted": self.shops_counted,
                "events": list(self.events),
                "flow": self._flow_signals_unlocked(),
            }
