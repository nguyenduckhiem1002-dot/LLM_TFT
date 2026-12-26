"""Reinforcement learning from real game results: LinUCB Contextual Bandit + legacy EMA."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from coach.config import SCRATCH_DIR
from coach.data_store import atomic_write_json

PARAMS_PATH = SCRATCH_DIR / "rl_params.json"
GAMES_PATH = SCRATCH_DIR / "rl_games.jsonl"
LINUCB_PATH = SCRATCH_DIR / "rl_linucb.json"
PENDING_PATH = SCRATCH_DIR / "rl_pending.json"
ALPHA = 0.35

CONTEXT_KEYS = (
    "item_fit",
    "augment_fit",
    "contested",
    "hp",
    "gold",
    "stage",
    "streak",
    "lobby_tempo",
)
CONTEXT_DIM = len(CONTEXT_KEYS) + 1  # + bias

_LOCK = threading.RLock()
_BANDIT_CACHE: Optional["LinUCB"] = None
_BANDIT_SIG: Optional[Tuple[int, int]] = None


def _parse_stage_norm(stage: str) -> float:
    m = re.search(r"([1-8])\s*-\s*(\d+)", str(stage or ""))
    if not m:
        return 0.2
    phase, rnd = int(m.group(1)), int(m.group(2))
    return float(np.clip((phase - 1 + rnd / 7.0) / 6.0, 0.0, 1.0))


def _parse_streak_norm(streak: str) -> float:
    s = str(streak or "").lower()
    m = re.search(r"(-?\d+)", s)
    if not m:
        return 0.5
    val = int(m.group(1))
    if any(w in s for w in ("thua", "loss", "lose")):
        val = -abs(val)
    signed = float(np.clip(val / 6.0, -1.0, 1.0))
    return 0.5 * (signed + 1.0)


def build_context(
    item_fit: float = 0.0,
    augment_fit: Optional[float] = None,
    contested: float = 0.0,
    hp: Optional[float] = 100.0,
    gold: Optional[float] = 0.0,
    stage: str = "2-1",
    streak: str = "",
    lobby_tempo: Optional[float] = None,
) -> np.ndarray:
    """Build normalized 9-D context vector in [0, 1] with trailing bias=1.0."""
    x = np.array([
        float(np.clip(float(item_fit) / 14.0, 0.0, 1.0)),
        0.5 if augment_fit is None else float(np.clip(float(augment_fit) / 15.0, 0.0, 1.0)),
        min(max(0.0, float(contested)), 4.0) / 4.0,
        float(np.clip(float(100.0 if hp is None else hp) / 100.0, 0.0, 1.0)),
        min(max(0.0, float(0.0 if gold is None else gold)), 100.0) / 100.0,
        _parse_stage_norm(stage),
        _parse_streak_norm(streak),
        0.5 if lobby_tempo is None else float(np.clip(float(lobby_tempo), 0.0, 1.0)),
        1.0,
    ], dtype=np.float64)
    return x


class LinUCB:
    """Per-arm Linear Upper Confidence Bound contextual bandit (NumPy, <1ms)."""

    def __init__(self, d: int = CONTEXT_DIM, alpha: float = 0.6, lam: float = 1.0) -> None:
        self.d = int(d)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.arms: Dict[str, Dict[str, Any]] = {}
        self.decays: List[Dict[str, Any]] = []

    def _new_arm(self, now: Optional[float] = None) -> Dict[str, Any]:
        eye = np.eye(self.d, dtype=np.float64)
        return {
            "A": self.lam * eye,
            "A_inv": (1.0 / self.lam) * eye,
            "b": np.zeros(self.d, dtype=np.float64),
            "n": 0,
            "updated_ts": float(now if now is not None else time.time()),
        }

    def untouched_width(self, x: np.ndarray) -> float:
        return float(np.sqrt(max(0.0, float(np.dot(x, x)) / self.lam)))

    def score(self, arm: str, x: np.ndarray) -> Tuple[float, float]:
        entry = self.arms.get(arm)
        if entry is None:
            return 0.0, self.untouched_width(x)
        A_inv = entry["A_inv"]
        theta = A_inv @ entry["b"]
        mean = float(theta @ x)
        var = float(x @ (A_inv @ x))
        width = float(np.sqrt(max(0.0, var)))
        return mean, width

    def update(self, arm: str, x: np.ndarray, r: float, ts: Optional[float] = None) -> None:
        now = float(ts if ts is not None else time.time())
        entry = self.arms.get(arm)
        if entry is None:
            entry = self._new_arm(now=now)
            self.arms[arm] = entry
        A_inv = entry["A_inv"]
        Ax = A_inv @ x
        denom = 1.0 + float(x @ Ax)
        entry["A_inv"] = A_inv - np.outer(Ax, Ax) / denom
        entry["A"] = entry["A"] + np.outer(x, x)
        entry["b"] = entry["b"] + float(r) * x
        entry["n"] = int(entry["n"]) + 1
        entry["updated_ts"] = now

    def decay(self, factor: float, arms: Optional[Iterable[str]] = None) -> None:
        f = float(np.clip(factor, 0.0, 1.0))
        eye = self.lam * np.eye(self.d, dtype=np.float64)
        targets = list(self.arms.keys()) if arms is None else [a for a in arms if a in self.arms]
        for arm in targets:
            entry = self.arms[arm]
            A_new = eye + f * (entry["A"] - eye)
            entry["A"] = A_new
            entry["b"] = f * entry["b"]
            entry["A_inv"] = np.linalg.inv(A_new)

    def apply_time_decay(self, now: Optional[float] = None, daily_gamma: float = 0.97) -> None:
        cur = float(now if now is not None else time.time())
        for arm, entry in self.arms.items():
            days = max(0.0, (cur - float(entry.get("updated_ts", cur))) / 86400.0)
            if days >= 0.05:
                gamma = float(daily_gamma ** days)
                self.decay(gamma, arms=[arm])
                entry["updated_ts"] = cur

    def to_dict(self) -> Dict[str, Any]:
        return {
            "d": self.d,
            "alpha": self.alpha,
            "lam": self.lam,
            "arms": {
                name: {
                    "A": entry["A"].tolist(),
                    "b": entry["b"].tolist(),
                    "n": int(entry["n"]),
                    "updated_ts": float(entry["updated_ts"]),
                }
                for name, entry in self.arms.items()
            },
            "decays": self.decays[-50:],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "LinUCB":
        obj = cls(
            d=int(raw.get("d", CONTEXT_DIM)),
            alpha=float(raw.get("alpha", 0.6)),
            lam=float(raw.get("lam", 1.0)),
        )
        for name, e in (raw.get("arms") or {}).items():
            A = np.asarray(e["A"], dtype=np.float64)
            b = np.asarray(e["b"], dtype=np.float64)
            obj.arms[name] = {
                "A": A,
                "A_inv": np.linalg.inv(A),
                "b": b,
                "n": int(e.get("n", 0)),
                "updated_ts": float(e.get("updated_ts", time.time())),
            }
        obj.decays = list(raw.get("decays") or [])[-50:]
        return obj


def _load_params() -> Dict[str, Any]:
    if not PARAMS_PATH.exists():
        return {"comp_bonus": {}, "games": 0}
    try:
        return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"comp_bonus": {}, "games": 0}


def _migrate_ema_into(bandit: LinUCB, params: Dict[str, Any]) -> bool:
    changed = False
    bias_idx = bandit.d - 1
    for comp, bonus in (params.get("comp_bonus") or {}).items():
        if isinstance(bonus, (int, float)) and comp not in bandit.arms and abs(float(bonus)) > 1e-9:
            entry = bandit._new_arm()
            entry["b"][bias_idx] += float(bonus)
            entry["A"][bias_idx, bias_idx] += 1.0
            entry["A_inv"] = np.linalg.inv(entry["A"])
            entry["n"] = 1
            bandit.arms[comp] = entry
            changed = True
    return changed


def _get_bandit() -> LinUCB:
    global _BANDIT_CACHE, _BANDIT_SIG
    with _LOCK:
        sig: Optional[Tuple[int, int]] = None
        if LINUCB_PATH.exists():
            try:
                st = LINUCB_PATH.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
        if _BANDIT_CACHE is not None and _BANDIT_SIG == sig:
            return _BANDIT_CACHE

        if LINUCB_PATH.exists():
            try:
                raw = json.loads(LINUCB_PATH.read_text(encoding="utf-8"))
                bandit = LinUCB.from_dict(raw)
                bandit.apply_time_decay()
            except Exception:
                bandit = LinUCB()
        else:
            bandit = LinUCB()

        params = _load_params()
        if _migrate_ema_into(bandit, params):
            try:
                atomic_write_json(LINUCB_PATH, bandit.to_dict(), backup=False, indent=1)
                st = LINUCB_PATH.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except Exception:
                pass
        _BANDIT_CACHE = bandit
        _BANDIT_SIG = sig
        return bandit


def _save_bandit(bandit: LinUCB) -> None:
    global _BANDIT_CACHE, _BANDIT_SIG
    with _LOCK:
        atomic_write_json(LINUCB_PATH, bandit.to_dict(), backup=False, indent=1)
        _BANDIT_CACHE = bandit
        try:
            st = LINUCB_PATH.stat()
            _BANDIT_SIG = (st.st_mtime_ns, st.st_size)
        except OSError:
            _BANDIT_SIG = None


def load_comp_bonus() -> Dict[str, float]:
    raw = _load_params().get("comp_bonus", {})
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}


def comp_bonus(name: str, x: Optional[np.ndarray] = None) -> float:
    """Return contextual LinUCB comp bonus in [-1.5, 1.5]; 0.0 for unseen arms."""
    if not name:
        return 0.0
    bandit = _get_bandit()
    if name not in bandit.arms:
        return 0.0
    vec = build_context() if x is None else np.asarray(x, dtype=np.float64)
    mean, width = bandit.score(name, vec)
    u_width = bandit.untouched_width(vec)
    val = 2.0 * (mean + bandit.alpha * width - bandit.alpha * u_width)
    return round(float(np.clip(val, -1.5, 1.5)), 4)


def soft_decay(
    factor: float = 0.3,
    arms: Optional[Iterable[str]] = None,
    reason: str = "",
) -> Dict[str, Any]:
    """Shrink LinUCB statistics on meta/patch shift so old habits fade quickly."""
    with _LOCK:
        bandit = _get_bandit()
        arm_list = list(arms) if arms is not None else None
        bandit.decay(factor, arms=arm_list)
        event = {
            "ts": round(time.time(), 1),
            "factor": float(factor),
            "arms": arm_list,
            "reason": reason,
        }
        bandit.decays.append(event)
        bandit.decays = bandit.decays[-50:]
        _save_bandit(bandit)
        return event


def remember_context(comp: Optional[str], x: np.ndarray, stage: str = "") -> None:
    """Persist the context vector when locking or picking a top-1 comp in stage 3-2..4-2."""
    if not comp:
        return
    with _LOCK:
        cur: Dict[str, Any] = {}
        if PENDING_PATH.exists():
            try:
                cur = json.loads(PENDING_PATH.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        if cur.get("comp") == comp and cur.get("locked_stage"):
            return
        in_pivot_window = bool(re.fullmatch(r"(3-[2-7]|4-[1-2])", str(stage or "").strip()))
        payload = {
            "comp": comp,
            "x": [float(v) for v in x],
            "stage": stage,
            "locked_stage": stage if in_pivot_window else cur.get("locked_stage", ""),
            "ts": round(time.time(), 1),
        }
        try:
            atomic_write_json(PENDING_PATH, payload, backup=False, indent=1)
        except Exception:
            pass


def _pop_pending_context(comp: Optional[str]) -> np.ndarray:
    with _LOCK:
        if not PENDING_PATH.exists():
            return build_context()
        try:
            cur = json.loads(PENDING_PATH.read_text(encoding="utf-8"))
            PENDING_PATH.unlink(missing_ok=True)
            if comp and cur.get("comp") == comp and isinstance(cur.get("x"), list) and len(cur["x"]) == CONTEXT_DIM:
                return np.asarray(cur["x"], dtype=np.float64)
        except Exception:
            pass
        return build_context()


def record_game(comp: Optional[str], placement: int, ops: List[str]) -> Dict[str, Any]:
    """Reward = 9 - placement (win=8 .. 8th=1), normalized to [-1, 1]; updates LinUCB & EMA."""
    placement = max(1, min(8, int(placement)))
    if GAMES_PATH.exists():
        try:
            last = json.loads(GAMES_PATH.read_text(encoding="utf-8").splitlines()[-1])
            if (
                last.get("comp", "") == (comp or "")
                and int(last.get("placement", 0)) == placement
                and (time.time() - float(last.get("ts", 0))) < 300
            ):
                return last
        except Exception:
            pass

    reward = 9 - placement
    norm = (reward - 4.5) / 3.5
    params = _load_params()
    bonus = params.setdefault("comp_bonus", {})
    params["games"] = int(params.get("games", 0)) + 1
    if comp:
        old = float(bonus.get(comp, 0.0))
        bonus[comp] = round(max(-1.5, min(1.5, old * (1 - ALPHA) + norm * ALPHA)), 4)
        x = _pop_pending_context(comp)
        with _LOCK:
            bandit = _get_bandit()
            bandit.update(comp, x, norm)
            _save_bandit(bandit)

    row = {
        "ts": round(time.time(), 1),
        "comp": comp or "",
        "placement": placement,
        "reward": reward,
        "ops": ops[-40:],
        "comp_bonus": bonus.get(comp or "", 0.0),
    }
    try:
        GAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with GAMES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        PARAMS_PATH.write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
    return row


def status() -> Dict[str, Any]:
    bandit = _get_bandit()
    return {
        **_load_params(),
        "games_file": str(GAMES_PATH),
        "linucb_arms": len(bandit.arms),
        "linucb_decays": bandit.decays[-5:],
        "linucb_file": str(LINUCB_PATH),
    }
