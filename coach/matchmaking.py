"""Opponent matchmaking tracker and Next-Opponent Pool predictor."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _is_pve_stage(stage: str) -> bool:
    m = re.fullmatch(r"([1-9])-([1-7])", (stage or "").strip())
    if not m:
        return False
    phase, rnd = int(m.group(1)), int(m.group(2))
    return phase == 1 or rnd == 7


def _stage_index(stage: str) -> int:
    m = re.fullmatch(r"([1-9])-([1-7])", (stage or "").strip())
    if not m:
        return -1
    return int(m.group(1)) * 7 + int(m.group(2))


class MatchmakingTracker:
    """Track lobby players, eliminations, and recent fights to predict top-k next opponents."""

    def __init__(self) -> None:
        self._players: List[str] = []
        self._eliminated: set[str] = set()
        self._missing_streak: Dict[str, int] = {}
        self._last_sidebar_stage: str = ""
        self._history: List[Tuple[int, str, str]] = []  # (stage_idx, stage, canonical_name)

    def reset(self) -> None:
        self._players.clear()
        self._eliminated.clear()
        self._missing_streak.clear()
        self._last_sidebar_stage = ""
        self._history.clear()

    def _canonical(self, name: str) -> str:
        clean = re.sub(r"[^\w]", "", (name or "").lower())
        if not clean:
            return ""
        for known in self._players:
            if clean == known:
                return known
            if len(clean) >= 5 and SequenceMatcher(None, clean, known).ratio() >= 0.8:
                return known
        return clean

    def observe_sidebar(self, stage: str, names: Iterable[str]) -> None:
        seen_now = set()
        for raw in names:
            canon = self._canonical(raw)
            if not canon:
                continue
            if canon not in self._players:
                self._players.append(canon)
            self._eliminated.discard(canon)
            self._missing_streak[canon] = 0
            seen_now.add(canon)

        if stage and stage != self._last_sidebar_stage and seen_now:
            self._last_sidebar_stage = stage
            for p in list(self._players):
                if p not in seen_now and p not in self._eliminated:
                    self._missing_streak[p] = self._missing_streak.get(p, 0) + 1
                    if self._missing_streak[p] >= 2:
                        self._eliminated.add(p)

    def eliminate(self, name: str) -> None:
        canon = self._canonical(name)
        if canon:
            self._eliminated.add(canon)

    def record_fight(self, stage: str, opponent: str) -> None:
        if not stage or _is_pve_stage(stage):
            return
        canon = self._canonical(opponent)
        if not canon:
            return
        if canon not in self._players:
            self._players.append(canon)
        s_idx = _stage_index(stage)
        if self._history and self._history[-1][1] == stage:
            self._history[-1] = (s_idx, stage, canon)
        else:
            self._history.append((s_idx, stage, canon))

    def next_pool(self, k: int = 3) -> List[Tuple[str, float]]:
        alive = [p for p in self._players if p not in self._eliminated]
        if not alive:
            return []

        exclude_n = max(0, min(4, len(alive) - 3))
        excluded: set[str] = set()
        if exclude_n > 0:
            for _, _, opp in reversed(self._history):
                if opp in alive and opp not in excluded:
                    excluded.add(opp)
                    if len(excluded) >= exclude_n:
                        break

        candidates = [p for p in alive if p not in excluded]
        if not candidates:
            candidates = list(alive)

        last_seen_idx: Dict[str, int] = {}
        for idx, (_, _, opp) in enumerate(self._history):
            last_seen_idx[opp] = idx

        n_hist = len(self._history)
        raw_weights: List[Tuple[str, float]] = []
        for p in candidates:
            if p not in last_seen_idx:
                weight = float(n_hist + 10)
            else:
                weight = float(max(1, n_hist - last_seen_idx[p]))
            raw_weights.append((p, weight))

        total = sum(w for _, w in raw_weights) or 1.0
        probs = [(p, round(w / total, 4)) for p, w in raw_weights]
        probs.sort(key=lambda item: (-item[1], item[0]))
        return probs[:k]


def opponent_from_lines(lines: List[Dict[str, Any]], known: Iterable[str]) -> Optional[str]:
    """Heuristic: extract opponent name from top-center combat banner OCR lines."""
    known_list = [re.sub(r"[^\w]", "", k.lower()) for k in known if k]
    if not known_list:
        return None
    best_name: Optional[str] = None
    best_ratio = 0.0
    for line in lines:
        box = line.get("box", [])
        if len(box) != 4 or not (box[1] < 0.12 and 0.3 < box[0] < 0.7):
            continue
        text = re.sub(r"[^\w]", "", str(line.get("text") or "").lower())
        if len(text) < 3 or text.isdigit():
            continue
        for k in known_list:
            ratio = SequenceMatcher(None, text, k).ratio()
            if ratio >= 0.75 and ratio > best_ratio:
                best_ratio = ratio
                best_name = k
    return best_name
