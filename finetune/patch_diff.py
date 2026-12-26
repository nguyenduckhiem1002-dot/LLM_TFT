"""Pure patch / B-patch / AVP shift detector for continuous meta adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class MetaShift:
    meta_shift: bool
    patch_changed: bool
    b_patch: bool
    reasons: List[str]
    shifted_comps: Dict[str, float]
    new_comps: List[str]
    removed_comps: List[str]


def detect(
    prev_version: Optional[Dict[str, Any]],
    game_data: Dict[str, Any],
    meta_stats: Dict[str, Any],
    history: List[Dict[str, Any]],
    now: float,
    avp_threshold: float = 0.35,
    window_s: float = 86400.0,
) -> MetaShift:
    """Detect patch changes, B-patches, or >0.35 AVP swings within 24h."""
    reasons: List[str] = []
    patch_now = str(game_data.get("patch") or "unknown")
    hash_now = str(game_data.get("data_hash") or "")
    cluster_now = str(meta_stats.get("cluster") or "")

    patch_changed = False
    b_patch = False
    if prev_version:
        prev_patch = str(prev_version.get("patch") or "")
        prev_hash = str(prev_version.get("data_hash") or "")
        prev_cluster = str(prev_version.get("cluster") or "")
        if prev_patch and prev_patch != patch_now:
            patch_changed = True
            reasons.append(f"patch_changed:{prev_patch}->{patch_now}")
        elif (prev_hash and hash_now and prev_hash != hash_now) or (
            prev_cluster and cluster_now and prev_cluster != cluster_now
        ):
            b_patch = True
            reasons.append("b_patch_data_or_cluster_changed")

    comps_now = meta_stats.get("comps") or {}
    cutoff = now - window_s
    recent = [
        h for h in history
        if isinstance(h, dict) and isinstance(h.get("ts"), (int, float)) and h["ts"] >= cutoff
    ]
    recent.sort(key=lambda h: float(h["ts"]))
    baseline = recent[0] if recent else None
    baseline_comps = (baseline or {}).get("comps") or {}

    shifted_comps: Dict[str, float] = {}
    for name, info in comps_now.items():
        if name in baseline_comps and isinstance(info, dict) and isinstance(info.get("avp"), (int, float)):
            delta = round(float(info["avp"]) - float(baseline_comps[name]), 4)
            if abs(delta) > avp_threshold:
                shifted_comps[name] = delta

    if shifted_comps:
        reasons.append(f"avp_shift:{len(shifted_comps)}_comps")

    new_comps = sorted(set(comps_now.keys()) - set(baseline_comps.keys())) if baseline_comps else []
    removed_comps = sorted(set(baseline_comps.keys()) - set(comps_now.keys())) if baseline_comps else []

    meta_shift = bool(patch_changed or b_patch or shifted_comps)
    return MetaShift(
        meta_shift=meta_shift,
        patch_changed=patch_changed,
        b_patch=b_patch,
        reasons=reasons,
        shifted_comps=shifted_comps,
        new_comps=new_comps,
        removed_comps=removed_comps,
    )


def build_meta_version(
    game_data: Dict[str, Any],
    meta_stats: Dict[str, Any],
    shift: MetaShift,
    now: float,
) -> Dict[str, Any]:
    return {
        "patch": str(game_data.get("patch") or "unknown"),
        "data_hash": str(game_data.get("data_hash") or ""),
        "cluster": str(meta_stats.get("cluster") or ""),
        "updated": float(now),
        "meta_shift": bool(shift.meta_shift),
        "shift_reasons": list(shift.reasons),
        "shifted_comps": dict(shift.shifted_comps),
    }
