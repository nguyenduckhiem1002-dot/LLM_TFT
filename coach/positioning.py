"""Simulated Annealing Positioning Solver on a mirrored 4x7 hex grid (<25ms)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from coach.config import DATA_DIR
from coach.data_store import load_cached
from coach.formation import row_col

INTENTS = ("corner_left", "corner_right", "clump", "spread", "frontline_center")


@dataclass(frozen=True)
class UnitSpec:
    name: str
    role: str  # "front" | "back"
    range: int = 1
    is_carry: bool = False
    is_main_tank: bool = False


@dataclass(frozen=True)
class Threat:
    row: int  # 1..4 on enemy board (1 = enemy front, 4 = enemy back)
    col: int  # 1..7
    kind: str  # "cc" | "assassin" | "aoe" | "dmg"
    weight: float = 1.0


def cell_from_row_col(row: int, col: int) -> int:
    """Inverse of formation.row_col: row 1..4 (front..back), col 1..7 (left..right) -> cell 1..28."""
    return (4 - row) * 7 + col


def _to_cube(r8: int, col1: int) -> Tuple[int, int, int]:
    """Convert odd-r offset (r8 in 0..7, col1 in 1..7) to cube coordinates (q, r, s)."""
    c0 = col1 - 1
    q = c0 - ((r8 - (r8 & 1)) // 2)
    r = r8
    s = -q - r
    return q, r, s


def hex_distance(pos_a: Tuple[int, int], pos_b: Tuple[int, int], a_enemy: bool = False, b_enemy: bool = False) -> int:
    """Exact hex distance on mirrored 4x7 boards (our row 1 touches enemy row 1)."""
    r8_a = (3 + pos_a[0]) if a_enemy else (4 - pos_a[0])
    r8_b = (3 + pos_b[0]) if b_enemy else (4 - pos_b[0])
    qa, ra, sa = _to_cube(r8_a, pos_a[1])
    qb, rb, sb = _to_cube(r8_b, pos_b[1])
    return (abs(qa - qb) + abs(ra - rb) + abs(sa - sb)) // 2


def score_layout(
    assignment: Dict[str, int],
    units: Sequence[UnitSpec],
    intent: str,
    opponent_threats: Sequence[Tuple[float, Sequence[Threat]]],
) -> float:
    """Evaluate a board layout against weighted Next-Opponent Pool threats and tactical intent."""
    if not units:
        return 0.0
    coords: Dict[str, Tuple[int, int]] = {
        u.name: row_col(assignment[u.name]) for u in units if u.name in assignment
    }
    if not coords:
        return -100.0

    carries = [u for u in units if u.is_carry and u.name in coords]
    tanks = [u for u in units if u.is_main_tank and u.name in coords]

    # Static role + intent score
    static_score = 0.0
    for u in units:
        if u.name not in coords:
            continue
        r, c = coords[u.name]
        if u.range <= 1 and r >= 3:
            static_score -= 4.0
        if u.is_carry and u.range >= 3 and r <= 2:
            static_score -= 6.0

    if carries:
        cr, cc = coords[carries[0].name]
        if intent == "corner_left":
            static_score += 4.0 if (cr == 4 and cc <= 2) else -abs(4 - cr) - abs(1 - cc) * 0.5
        elif intent == "corner_right":
            static_score += 4.0 if (cr == 4 and cc >= 6) else -abs(4 - cr) - abs(7 - cc) * 0.5
        elif intent == "clump":
            for u in units:
                if u.name != carries[0].name and u.name in coords:
                    d = hex_distance((cr, cc), coords[u.name])
                    static_score += max(0.0, 3.0 - d) * 0.6
        elif intent == "spread":
            pts = list(coords.values())
            if len(pts) >= 2:
                min_d = min(
                    hex_distance(pts[i], pts[j])
                    for i in range(len(pts))
                    for j in range(i + 1, len(pts))
                )
                static_score += 1.5 * min_d
    if intent == "frontline_center":
        for u in units:
            if u.role == "front" and u.name in coords:
                r, c = coords[u.name]
                if r == 1 and 3 <= c <= 5:
                    static_score += 1.5

    if not opponent_threats:
        return static_score

    total_w = sum(max(0.0, w) for w, _ in opponent_threats) or 1.0
    matchup_score = 0.0
    for prob, threats in opponent_threats:
        if prob <= 0:
            continue
        s = 0.0
        has_assassin = any(t.kind == "assassin" for t in threats)
        for cu in carries:
            c_pos = coords[cu.name]
            for t in threats:
                if t.kind in ("cc", "aoe"):
                    s += 0.8 * t.weight * hex_distance(c_pos, (t.row, t.col), a_enemy=False, b_enemy=True)
            if has_assassin:
                # Penalize exposed corner carry without adjacent protector
                adj = sum(
                    1 for u in units
                    if u.name != cu.name and u.name in coords and hex_distance(c_pos, coords[u.name]) <= 1
                )
                if adj == 0:
                    s -= 5.0

        if tanks and threats:
            primary_t = max(
                (t for t in threats if t.kind in ("dmg", "cc")),
                key=lambda t: t.weight,
                default=threats[0],
            )
            tr, tc = coords[tanks[0].name]
            if tr == 1:
                s += 3.0 - 0.8 * abs(tc - primary_t.col)
            else:
                s -= 3.0
        matchup_score += (prob / total_w) * s

    return static_score + matchup_score


def _initial_assignment(
    units: Sequence[UnitSpec],
    intent: str,
    init_cells: Optional[Dict[str, int]],
) -> Dict[str, int]:
    used: set[int] = set()
    assign: Dict[str, int] = {}
    if init_cells:
        for u in units:
            cell = init_cells.get(u.name)
            if isinstance(cell, int) and 1 <= cell <= 28 and cell not in used:
                assign[u.name] = cell
                used.add(cell)

    front_pref = [25, 24, 26, 23, 27, 22, 28, 18, 19, 17, 20]
    if intent == "corner_left":
        back_pref = [1, 2, 8, 3, 9, 4, 10, 5, 11, 6, 7]
    elif intent == "corner_right":
        back_pref = [7, 6, 14, 5, 13, 4, 12, 3, 11, 2, 1]
    else:
        back_pref = [4, 3, 5, 2, 6, 1, 7, 11, 10, 12, 9, 13]

    for u in units:
        if u.name in assign:
            continue
        pref = front_pref if (u.role == "front" or u.range <= 1) else back_pref
        chosen = next((c for c in pref if c not in used), None)
        if chosen is None:
            chosen = next(c for c in range(1, 29) if c not in used)
        assign[u.name] = chosen
        used.add(chosen)
    return assign


def solve_cells(
    units: Sequence[UnitSpec],
    intent: str,
    opponent_threats: Sequence[Tuple[float, Sequence[Threat]]],
    init_cells: Optional[Dict[str, int]] = None,
    time_budget_ms: float = 25.0,
    seed: int = 0,
) -> Dict[str, int]:
    """Run Simulated Annealing under `time_budget_ms` to return {unit: cell(1..28)}."""
    if not units:
        return {}
    rng = random.Random(seed)
    cur = _initial_assignment(units, intent, init_cells)
    cur_score = score_layout(cur, units, intent, opponent_threats)
    best = dict(cur)
    best_score = cur_score

    unit_names = [u.name for u in units]
    all_cells = list(range(1, 29))
    deadline = time.perf_counter() + max(0.5, time_budget_ms) / 1000.0
    step = 0
    temp = 2.5

    while time.perf_counter() < deadline and step < 600:
        step += 1
        temp = max(0.05, temp * 0.992)
        nxt = dict(cur)
        u1 = rng.choice(unit_names)
        if len(unit_names) >= 2 and rng.random() < 0.45:
            u2 = rng.choice(unit_names)
            if u1 == u2:
                continue
            nxt[u1], nxt[u2] = nxt[u2], nxt[u1]
        else:
            occupied = set(cur.values())
            free = [c for c in all_cells if c not in occupied]
            if not free:
                continue
            nxt[u1] = rng.choice(free)

        nxt_score = score_layout(nxt, units, intent, opponent_threats)
        delta = nxt_score - cur_score
        if delta >= 0.0 or rng.random() < math.exp(delta / temp):
            cur = nxt
            cur_score = nxt_score
            if cur_score > best_score:
                best = dict(cur)
                best_score = cur_score

    return best


def choose_intent(
    opponent_threats: Sequence[Tuple[float, Sequence[Threat]]],
    comp: Optional[Dict[str, object]] = None,
) -> str:
    """Heuristic tactical intent selection from Next-Opponent Pool threats."""
    del comp
    n_sin = 0
    n_aoe = 0
    cc_cols: List[float] = []
    for prob, threats in opponent_threats:
        for t in threats:
            if t.kind == "assassin":
                n_sin += 1
            elif t.kind == "aoe":
                n_aoe += 1
            elif t.kind == "cc":
                cc_cols.append(t.col * prob)
    if n_sin > 0:
        return "clump"
    if n_aoe >= 2:
        return "spread"
    if cc_cols:
        avg_col = sum(cc_cols) / len(cc_cols)
        return "corner_left" if avg_col >= 4.0 else "corner_right"
    return "frontline_center"


def threats_from_comp(comp_name: Optional[str]) -> List[Threat]:
    """Build enemy Threat list from meta_positions.json or fallback center-back dmg."""
    if comp_name:
        raw = load_cached(DATA_DIR / "meta_positions.json", {}) or {}
        team = (raw.get("teams") or {}).get(comp_name)
        if isinstance(team, dict) and isinstance(team.get("cells"), dict):
            threats: List[Threat] = []
            for cell in list(team["cells"].values())[:4]:
                if isinstance(cell, int) and 1 <= cell <= 28:
                    r, c = row_col(cell)
                    kind = "cc" if r <= 2 else "dmg"
                    threats.append(Threat(row=r, col=c, kind=kind, weight=1.0))
            if threats:
                return threats
    return [Threat(row=4, col=4, kind="dmg", weight=1.0)]
