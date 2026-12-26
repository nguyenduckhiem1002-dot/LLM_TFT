"""FastAPI backend for TFT Coach companion UI."""

import json
from collections import Counter
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel

from coach.config import (
    DATA_DIR,
    LATEST_CAPTURE_PATH,
    LATEST_PREVIEW_PATH,
    ROIS_PATH,
    SCRATCH_DIR,
    VISION_BIN,
    load_json,
    load_rois,
    save_rois,
)
from coach.augment_advisor import score_augments_instant
from coach.autoplay import AutoPlayer
from coach.decision_engine import (
    stage_lineup,
    build_engine_advice,
    econ_decision,
    pool_plan,
    shop_marks,
)
from coach.game_tracker import GameTracker
from coach.joint_planner import candidate_plans
from coach.item_advisor import champion_bis_list, load_champion_bis, recommend_item_holder_instant, recommend_items
from coach.llm_client import (
    SYSTEM_DECISION,
    advise_augment,
    advise_item_holder,
    advise_round_plan,
    ask_knowledge,
    build_augment_prompt,
    build_item_holder_prompt,
    build_round_plan_prompt,
    check_llama_health,
    explain_plan,
)
from coach.training_status import training_status
from coach.round_history import RoundHistory
from coach.round_learning import event, performance, status as learning_status
from coach import scouting
from coach.matchmaking import MatchmakingTracker, opponent_from_lines
from coach.meta_scorer import commit_ready, compute_shop_fits, score_comps, verified_comp
from coach.parser import GameState, ShopSlot, parse_ocr_to_state, _parse_hp
from coach.rl_store import build_context, record_game as record_rl_game, remember_context, status as rl_status
from coach.sample_log import log_sample, observe_units
from coach.vi_en_map import mapper, strip_accents

app = FastAPI(title="TFT Coach Local")
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


SHOP_CARD_EXTEND_UP = 0.085


class SessionStore:
    def __init__(self) -> None:
        self.state: GameState = GameState()
        self.tracker: GameTracker = GameTracker()
        self.last_fingerprint: Optional[str] = None
        self.last_advice: Optional[Dict[str, Any]] = None
        self.last_augment_advice: Optional[Dict[str, Any]] = None
        self.last_ocr: Optional[Dict[str, Any]] = None
        self.window_id: Optional[int] = None
        self.last_scan_ts: float = 0.0
        self.overlay_enabled: bool = True
        self.last_extras: Dict[str, Any] = {}
        self.autoplay: AutoPlayer = AutoPlayer()
        self.game_ops: List[str] = []
        self.placement_logged: bool = False


SESSION = SessionStore()
HISTORY = RoundHistory(LATEST_CAPTURE_PATH.parent)


@app.get("/rounds", response_class=HTMLResponse)
def rounds_page():
    return (STATIC_DIR / "rounds.html").read_text(encoding="utf-8")


@app.get("/api/learning")
def learning():
    return dict(learning_status(), performance=performance())


@app.post("/api/learning/assisted/{start}")
def assisted(start: int):
    return {"marked": HISTORY.mark_assisted(start)}


@app.get("/api/rounds")
def rounds_data():
    return {**HISTORY.view(), "enabled": SESSION.autoplay.enabled,
            "scan": SESSION.last_scan_ts, "mode": SESSION.state.screen_mode,
            "last": SESSION.autoplay.last_action}
SCAN_LOCK = threading.Lock()


def _run_vision(args: List[str]) -> Dict[str, Any]:
    if args and args[0]=="ocr" and os.getenv("TFT_LOCAL_OCR")=="1":
        from coach.local_ocr import read
        return read(args[args.index("--image")+1], args[args.index("--only")+1])
    if not VISION_BIN.exists():
        raise HTTPException(status_code=500, detail=f"Missing native binary: {VISION_BIN}")
    proc = subprocess.run(
        [str(VISION_BIN), *args],
        capture_output=True,
        text=True,
        timeout=7 if args and args[0] == "ocr" else 10,
    )
    out = proc.stdout.strip()
    if args and args[0] == "ocr" and "OCR error on ROI" in proc.stderr:
        raise HTTPException(status_code=503, detail="Apple Vision không đọc được vùng OCR")
    if proc.returncode != 0:
        err_detail = out or proc.stderr.strip() or "tft-vision failed"
        raise HTTPException(status_code=500, detail=err_detail)
    try:
        return json.loads(out)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"Invalid JSON from tft-vision: {e}")


def _dedup_units(entries: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for entry in entries:
        base = re.sub(r"\[[^\]]*\]", "", entry)
        base = re.sub(r"\s+\d+★.*$", "", base).strip()
        key = strip_accents(base)
        if key and key not in seen:
            seen.add(key)
            out.append(entry)
    return out


SCOUT = scouting.Scout(LATEST_CAPTURE_PATH.with_name("scout-return.pending"))
MATCH = MatchmakingTracker()


def _live_resources(state):
    bot = SESSION.autoplay
    if not bot.enabled or (bot._last_stage and bot._stage_tup(state.stage) < bot._stage_tup(bot._last_stage)):
        return state.items, {}, ()
    owned = set(bot.observed_units())
    worn = {h:gear for h,gear in bot._equipped.items() if h in owned}
    return state.items or list(bot._slot_items.values()), worn, tuple(bot.selected_augments.values())


def _compute_top_comps(state: GameState) -> List[Dict[str, Any]]:
    shop_names = [s.name for s in state.shop]
    combined_board = _dedup_units(state.board + state.bench + SESSION.tracker.owned_entries() + SESSION.autoplay.observed_units())
    flow = SESSION.tracker.flow_signals()
    pool_signal = {n: float(v["ratio"]) for n, v in flow.items() if v.get("ratio") is not None}
    items, gear, augments = _live_resources(state)
    comps = score_comps(
        board=combined_board,
        bench=[],
        shop=shop_names,
        traits=state.traits,
        items=items, equipped_items=gear, selected_augments=augments,
        locked_comp=state.locked_comp,
        current_target=state.target_comp,
        limit=3,
        pool_signal=pool_signal or None,
        stage=state.stage,
        deployed=SESSION.autoplay.tracked_board(),
        contested=SCOUT.counts(state.stage)[1],
        hp=state.hp,
        gold=state.gold,
        streak=state.streak,
        include_ctx=True,
    )
    if comps:
        top0 = comps[0]
        ctx0 = top0.pop("_ctx", None)
        if ctx0 is not None and (top0.get("is_locked") or state.stage.startswith(("3-", "4-"))):
            remember_context(top0["name"], ctx0, state.stage)
    for c in comps:
        c.pop("_ctx", None)
    return comps


def _consider_pivot(state, top_comps):
    """Require a better roster even after the existing lock bonus."""
    if (SESSION.autoplay.enabled and state.auto_committed and state.locked_comp
            and state.screen_mode == "planning_or_combat" and len(top_comps) >= 2):
        bot = SESSION.autoplay
        old, candidate = top_comps[:2]
        if (old["is_locked"] and candidate["resource_score"] >= old["resource_score"] + 6
                and candidate["score"] >= old["score"] + 2
                and commit_ready(candidate, state.stage, bot.tracked_board(),
                                 bot.observed_units(), bot._equipped)):
            state.locked_comp = candidate["name"]
            state.locked_carry = candidate["carry"]
            bot.log.appendleft(f"Chuyển sang {candidate['name']} · " + ", ".join(candidate["resource_reasons"]))
            top_comps = _compute_top_comps(state)
    return top_comps


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "llama_ok": check_llama_health(),
        "llama_on_demand": os.getenv("TFT_LAZY_MLX") == "1",
        "training": training_status(),
        "vision_ok": VISION_BIN.exists(),
        "vision_bin": str(VISION_BIN),
    }


@app.get("/api/windows")
def list_windows() -> Dict[str, Any]:
    return _run_vision(["list-windows"])


AUGMENT_CHECK_STAGES = {"1-4", "2-1", "3-1", "3-2", "4-1", "4-2"}
CORE_ROIS_ONLY = "stage,gold,level_xp,hp_panel,traits,shop_1,shop_2,shop_3,shop_4,shop_5,aug_header"
ALL_ROIS_ONLY = CORE_ROIS_ONLY + ",aug_1,aug_2,aug_3"


def _pick_target_comp(state: GameState, top_comps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not top_comps:
        return None
    if state.locked_comp:
        matched = next((c for c in top_comps if c["name"] == state.locked_comp), None)
        if matched:
            return matched
    return top_comps[0]


def _log_round_sample(state: GameState, advice: Optional[Dict[str, Any]], frame=None) -> None:
    plan = (advice or {}).get("plan")
    if not plan or not state.hp_fresh or not state.gold_fresh:
        return
    think = (advice or {}).get("think", "")
    assistant = f"<think>\n{think}\n</think>\n\n" + json.dumps(plan, ensure_ascii=False)
    if frame is not None:
        state = state.model_copy(update={
            "board":[f"{n or '?'} (ô {k})" for k,n in frame["cells"].items()] or ["chưa rõ"],
            "bench":[f"{n or '?'} (ô {k})" for k,n in frame["bench"].items()] or ["chưa thấy ô có tướng"],
            "items":[n or "?" for n in frame["loose"]] if frame["loose"] is not None else ["chưa quét"]})
    log_sample(SYSTEM_DECISION, build_round_plan_prompt(state), assistant)


def _detect_placement(ocr_json: Dict[str, Any]) -> Optional[int]:
    lines = (ocr_json.get("rois", {}).get("full") or {}).get("lines") or []
    texts = [strip_accents(str(ln.get("text", ""))) for ln in lines]
    for txt in texts:
        m = re.search(r"\bhang\s*([1-8])\b", txt)
        if m:
            return int(m.group(1))
    # TOP 4 also appears mid-match with the four surviving players.
    if not any(k in " ".join(texts) for k in ("thoat ngay", "choi lai", "tiep tuc xem", "ban da bi ha", "chien thang")):
        return None
    for txt in texts:
        m = re.search(r"\btop\s*([1-8])\b", txt)
        if m:
            return int(m.group(1))
    return None


def _autoplay_step(ocr_json: Dict[str, Any], extras: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not SESSION.autoplay.enabled:
        return None
    ready = SESSION.autoplay.focus_ready(SESSION.window_id)
    full_lines = (ocr_json.get("rois", {}).get("full") or {}).get("lines") or []
    if LATEST_CAPTURE_PATH.exists() and SESSION.state.screen_mode in ("planning_or_combat","non_match_or_uncertain"):
        home_pixels = scouting.pixels(LATEST_CAPTURE_PATH)
        if scouting.away_screen(home_pixels):
            if ready and SCOUT.returning:
                return SESSION.autoplay._click(SESSION.window_id,.5,.912,"Về sân nhà","home",time.time())
            return None
        SCOUT.returning = False
        me_row = scouting.self_row(home_pixels)
        if me_row is not None:
            sidebar_names = scouting.players(full_lines, me_row)
            if sidebar_names:
                MATCH.observe_sidebar(SESSION.state.stage, sidebar_names.values())
        if not SESSION.autoplay.planning_frame and SESSION.autoplay.detect_combat(str(LATEST_CAPTURE_PATH)):
            opp_name = opponent_from_lines(full_lines, MATCH._players)
            if opp_name:
                MATCH.record_fight(SESSION.state.stage, opp_name)
    placement = _detect_placement(ocr_json)
    finished = bool(placement and not SESSION.placement_logged and SESSION.game_ops)
    if placement and not SESSION.placement_logged and SESSION.game_ops:
        SESSION.placement_logged = True
        board = SESSION.autoplay.tracked_board() or SESSION.state.board
        actual = verified_comp(SESSION.state.target_comp, board)
        record_rl_game(actual, placement, SESSION.game_ops)
        SESSION.game_ops = []
    # In a one-game trial the operator handles the lobby and acceptance.
    if os.environ.get("TFT_SINGLE_GAME") == "1":
        if finished:
            SESSION.autoplay.enabled = False
            SESSION.autoplay._record(f"Kết thúc ván thử, hạng {placement}", True)
        elif SESSION.state.screen_mode == "non_match_or_uncertain" or SESSION.placement_logged:
            return None
    if not ready and not finished:
        return None
    action = SESSION.autoplay.step(
        SESSION.state,
        extras,
        SESSION.last_advice,
        SESSION.last_augment_advice,
        full_lines,
        SESSION.window_id,
        image_path=str(LATEST_CAPTURE_PATH) if LATEST_CAPTURE_PATH.exists() else None,
    ) if ready and not finished else None
    if (ready and not finished and not action and SESSION.autoplay.enabled and SESSION.window_id and LATEST_CAPTURE_PATH.exists()
            and SESSION.state.screen_mode == "planning_or_combat"):
        tmp = LATEST_CAPTURE_PATH.with_name("scouting.png")
        def capture():
            time.sleep(.38)
            _run_vision(["capture","--window-id",str(SESSION.window_id),"--out",str(tmp)])
            return scouting.pixels(tmp)
        def ocr():
            raw = _run_vision(["ocr","--image",str(tmp),"--rois",str(ROIS_PATH),"--only","full"])
            return raw["rois"]["full"]["lines"]
        try:
            pref = tuple(p for p, _ in MATCH.next_pool())
            scouting.sample(SCOUT, SESSION.autoplay, SESSION.state, extras, full_lines,
                            SESSION.window_id, str(LATEST_CAPTURE_PATH), capture, ocr, preferred=pref)
        except (HTTPException, OSError, subprocess.TimeoutExpired):
            SESSION.autoplay.log.appendleft("Tạm ngừng soi do thiếu ảnh")
        finally:
            tmp.unlink(missing_ok=True)
    while SESSION.autoplay._released:
        SESSION.tracker.remove_owned(SESSION.autoplay._released.pop())
    # Lobby clicks can leave the previous placement visible for another scan.
    if action and action.get("ok") and not str(action.get("action", "")).startswith("Bấm nút '"):
        SESSION.game_ops.append(str(action.get("action", "")))
        if len(SESSION.game_ops) > 200:
            SESSION.game_ops = SESSION.game_ops[-200:]
    st = SESSION.state
    bot = SESSION.autoplay
    if finished or (not SESSION.placement_logged and st.screen_mode in ("planning_or_combat","augment","carousel","item_anvil")):
        plan = None
        blocked = False
        if not finished and bot.planning_frame and st.screen_mode == "planning_or_combat":
            plan_type = (extras.get("econ") or {}).get("action")
            if st.hp_fresh and st.gold_fresh and plan_type in ("save","roll","level"):
                plan = [st.hp, st.gold, st.level, plan_type,
                        event(action["action"]) if action and action.get("ok") else "idle"]
            text = " ".join(strip_accents(l.get("text","")) for l in full_lines)
            blocked = "hang du bi" in text and "day" in text
        frame = getattr(bot,"field_frame",None) if not finished and ready else None
        if frame:
            frame = dict(frame, augments=list(bot.selected_augments.values()),
                         shop=[s.name for s in st.shop] if st.shop_fresh else None)
            _log_round_sample(st,SESSION.last_advice,frame)
        _cur_opp = MATCH._history[-1][2] if MATCH._history and MATCH._history[-1][1] == st.stage else None
        HISTORY.record(st.stage,st.hp,st.gold,st.level,st.target_comp,st.locked_comp,
                       {f"{x},{y}":name for (x,y),name in bot._board_names.items()},
                       {k:sorted(v) for k,v in bot._equipped.items()},
                       {p["name"]:p["opponents"] for p in extras.get("pool_plan",[]) if p.get("opponents")},
                       list(bot.log),placement if finished else None,plan=plan,blocked=blocked,
                       details=getattr(bot, "review_details", None), gold_fresh=st.gold_fresh,
                       frame=frame,
                       image=LATEST_CAPTURE_PATH,
                       opponent=_cur_opp)
    return action


def _build_response_extras(state: GameState, top_comps: List[Dict[str, Any]]) -> Dict[str, Any]:
    shop_names = [s.name for s in state.shop]
    held_items = _live_resources(state)[0]
    item_advice = recommend_items(held_items, top_comps, anvil_items=state.anvil_items)
    joint_plans = candidate_plans(state, top_comps, held_items)
    target_comp_obj = _pick_target_comp(state, top_comps)
    econ = econ_decision(state, target_comp_obj)
    roster = Counter(SESSION.tracker.owned) | Counter(SESSION.autoplay.observed_units())
    marks = shop_marks(state, top_comps, roster, SESSION.tracker.cost_of)
    tracker_dict = SESSION.tracker.to_dict()
    tracker_dict["owned"] = dict(roster)
    p_plan = pool_plan(
        target_comp_obj,
        roster,
        tracker_dict.get("flow", {}),
        SESSION.tracker.cost_of,
    )
    copies, rivals = SCOUT.counts(state.stage)
    tracker_dict["scouted"] = len(SCOUT.samples)
    tracker_dict["scout_targets"] = sorted(scouting.targets(top_comps))
    for row in p_plan:
        if row["name"] in scouting.targets(top_comps):
            row.update(opponent_min=copies[row["name"]], opponents=rivals[row["name"]])
    extras = {
        "top_comps": top_comps,
        "shop_fits": compute_shop_fits(shop_names, top_comps),
        "lineup": stage_lineup(state, target_comp_obj, roster),
        "item_advice": item_advice,
        "joint_plans": joint_plans,
        "econ": econ,
        "shop_marks": marks,
        "pool_plan": p_plan,
        "tracker": tracker_dict,
        "next_opponents": MATCH.next_pool(),
    }
    SESSION.last_extras = extras
    return extras


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    top_comps = _compute_top_comps(SESSION.state)
    return {
        "state": SESSION.state.model_dump(),
        **_build_response_extras(SESSION.state, top_comps),
        "advice": SESSION.last_advice,
        "augment_advice": SESSION.last_augment_advice,
    }


@app.post("/api/state")
def update_state(payload: Dict[str, Any]) -> Dict[str, Any]:
    merged = SESSION.state.model_dump()
    for k, v in payload.items():
        if k in merged:
            merged[k] = v
    if "locked_comp" in payload:
        merged["auto_committed"] = False
    SESSION.state = GameState(**merged)
    top_comps = _compute_top_comps(SESSION.state)
    if top_comps and not SESSION.state.locked_comp:
        SESSION.state.target_comp = top_comps[0]["name"]
        SESSION.state.target_comp_units = top_comps[0]["units"]
    return {
        "state": SESSION.state.model_dump(),
        **_build_response_extras(SESSION.state, top_comps),
        "augment_advice": SESSION.last_augment_advice,
    }


@app.post("/api/demo")
def load_demo_state() -> Dict[str, Any]:
    SESSION.state = GameState(
        stage="4-3",
        level=7,
        xp="38/60",
        gold=44,
        hp=57,
        streak="thắng 3",
        max_board=7,
        target_comp="Renegade Qiyana",
        target_comp_units=["Ekko", "Evelynn", "Gragas", "Graves", "K'Sante", "Kennen", "Qiyana"],
        board=[
            "Ekko 2★ [Evenshroud, Spirit Visage]",
            "Neeko 1★",
            "Evelynn 3★",
            "Gragas 3★",
            "Ezreal 3★ [Red Buff]",
            "Viego 1★",
        ],
        bench=["K'Sante 2★", "Qiyana 2★ [Edge of Night, Hand Of Justice]", "Swain 1★", "Kennen 1★", "Yone 1★"],
        items=["Tear Of The Goddess", "Recurve Bow", "Giant's Belt", "B.F. Sword"],
        shop=[
            ShopSlot(name="Braum", cost=3),
            ShopSlot(name="Bard", cost=3),
            ShopSlot(name="Qiyana", cost=2),
            ShopSlot(name="Seraphine", cost=2),
            ShopSlot(name="Neeko", cost=1),
        ],
        traits={
            "K/DA": 3,
            "Encore": 2,
            "Juggernaut": 2,
            "Prodigy": 2,
            "Choreographer": 1,
            "Heartsteel": 1,
            "Pentakill": 1,
            "Renegade": 1,
        },
    )
    SESSION.tracker.reset()
    SESSION.last_fingerprint = None
    top_comps = _compute_top_comps(SESSION.state)
    extras = _build_response_extras(SESSION.state, top_comps)
    SESSION.last_advice = build_engine_advice(
        SESSION.state, top_comps, SESSION.tracker, extras.get("item_advice"),
        scout_counts=SCOUT.counts(SESSION.state.stage),
        joint_plans=extras.get("joint_plans"),
    )
    return {
        "state": SESSION.state.model_dump(),
        **extras,
        "advice": SESSION.last_advice,
        "augment_advice": SESSION.last_augment_advice,
    }


class BuyUnitRequest(BaseModel):
    name: str
    cost: Optional[int] = None


@app.post("/api/buy-unit")
def buy_unit(req: BuyUnitRequest) -> Dict[str, Any]:
    SESSION.tracker.add_owned(req.name, manual=True)
    if req.cost and SESSION.state.gold >= req.cost:
        SESSION.state.gold -= req.cost
    top_comps = _compute_top_comps(SESSION.state)
    extras = _build_response_extras(SESSION.state, top_comps)
    SESSION.last_advice = build_engine_advice(
        SESSION.state, top_comps, SESSION.tracker, extras.get("item_advice"),
        scout_counts=SCOUT.counts(SESSION.state.stage),
        joint_plans=extras.get("joint_plans"),
    )
    return {
        "state": SESSION.state.model_dump(),
        **extras,
        "advice": SESSION.last_advice,
        "augment_advice": SESSION.last_augment_advice,
    }


class ItemsRequest(BaseModel):
    action: str  # "add" | "remove" | "clear"
    item: Optional[str] = None


@app.post("/api/items")
def update_items(req: ItemsRequest) -> Dict[str, Any]:
    if req.action == "clear":
        SESSION.state.items = []
    elif req.action == "add" and req.item:
        SESSION.state.items.append(req.item)
    elif req.action == "remove" and req.item:
        if req.item in SESSION.state.items:
            SESSION.state.items.remove(req.item)
    top_comps = _compute_top_comps(SESSION.state)
    return {
        "state": SESSION.state.model_dump(),
        **_build_response_extras(SESSION.state, top_comps),
        "advice": SESSION.last_advice,
        "augment_advice": SESSION.last_augment_advice,
    }


# The 1280x752 client renders a lone digit as a fixed 6x10 glyph.
# Apple Vision sometimes returns no text for these even after enlargement.
_GOLD_GLYPHS = {
    "2": ("011110", "110111", "100011", "110011", "000010",
          "000110", "001100", "001000", "011001", "111111"),
    "9": ("011100", "110110", "100011", "100011", "100011",
          "110011", "011111", "000010", "000100", "011000"),
}


def _recover_small_gold(path, rois):
    """The coin may be read as a leading 9 and a lone zero is often missed."""
    panel = rois.get("gold", {})
    raw = re.sub(r"\D", "", panel.get("text", ""))
    if not rois.get("level_xp", {}).get("text"):
        return
    with Image.open(path) as im:
        if im.size != (1280, 752):
            return
        patch = im.crop((630,627,656,637)).convert("RGB")
        digit = im.crop((636,622,665,642))
    ink = {(x,y) for y in range(10) for x in range(26) if min(patch.getpixel((x,y)))>140}
    if not ink or any(x<9 or x>16 for x,y in ink):
        return
    if (all(any((x,y) in ink for x in (10,11)) and any((x,y) in ink for x in (14,15))
            and (12,y) not in ink and (13,y) not in ink for y in range(3,7))
            and all(any((x,y) in ink for x in (12,13)) for y in (0,9))):
        rois["gold"] = {"text":"0","source":"single_zero"}
    elif len(raw) == 2 and raw[0] in "89":
        rois["gold"] = {"text":raw[1],"source":"single_digit"}
    elif not raw:
        for value, glyph in _GOLD_GLYPHS.items():
            errors = sum(((x+10, y) in ink) != (bit == "1")
                         for y, row in enumerate(glyph) for x, bit in enumerate(row))
            if errors <= 4:
                rois["gold"] = {"text": value, "source": "single_glyph"}
                return
        # Exclude the coin. OCR frequently reads it as a leading 9.
        out = path.with_suffix(".gold.png")
        try:
            digit.resize((203, 140), Image.Resampling.LANCZOS).save(out)
            result = _run_vision(["ocr", "--image", str(out), "--rois", str(ROIS_PATH), "--only", "full"])
            lines = result["rois"]["full"]["lines"]
            if len(lines) == 1 and lines[0].get("confidence", 0) >= .8:
                value = lines[0]["text"].strip()
                if re.fullmatch("[0-9]", value):
                    rois["gold"] = {"text": value, "source": "digit_zoom"}
        except (OSError, HTTPException, KeyError, subprocess.TimeoutExpired):
            return
        finally:
            out.unlink(missing_ok=True)


def _recover_small_hp(path, rois):
    """Read the enlarged self-HP column, excluding opponent HP to its right."""
    if SESSION.autoplay._panel_name(rois.get("full", {}).get("lines", [])):
        rois["hp_panel"] = {"text": "", "lines": [], "source": "occluded"}
        return
    panel = rois.get("hp_panel", {})
    # The damage chart has small two-digit totals in exactly the HP column.
    # Only the top portrait still contains the player's HP in this layout.
    damage = any("sat thuong gay ra" in strip_accents(rois.get(key, {}).get("text", ""))
                 for key in ("hp_panel", "full"))
    if damage:
        panel = dict(panel, lines=[line for line in panel.get("lines", [])
                                   if len(line.get("box", [])) == 4 and line["box"][1] < .14],
                     text="", source="damage_header")
        rois["hp_panel"] = panel
    if _parse_hp(panel.get("text", ""), panel.get("lines")) is not None:
        return
    out = path.with_suffix(".hp.png")
    try:
        with Image.open(path) as im:
            w,h = im.size
            region = im.crop((round(.925*w),round(.18*h),round(.958*w),round(.76*h)))
            region.resize((150,1572)).save(out)
        result = _run_vision(["ocr", "--image", str(out), "--rois", str(ROIS_PATH), "--only", "full"])
        lines = result["rois"]["full"]["lines"]
        own = [l for l in lines if len(l.get("box", [])) == 4
               and (not damage or l["box"][1] < .14)
               and .36 <= l["box"][0]+l["box"][2]/2 <= .62
               and .021 <= l["box"][3] <= .04 and l.get("confidence", 1) >= .5
               and re.fullmatch(r"[1-9]\d?|100", l.get("text","").strip())]
        if len(own)==1:
            rois["hp_panel"] = {"text": own[0]["text"], "lines": [], "source": "zoom"}
    except (OSError, HTTPException, KeyError, subprocess.TimeoutExpired):
        return
    finally:
        out.unlink(missing_ok=True)


def _capture_ocr(wid, path, roi_only):
    """Retry once on a new frame. Never play from a timed-out capture."""
    for attempt in range(2):
        _run_vision(["capture", "--window-id", str(wid), "--out", str(path)])
        try:
            return _run_vision(["ocr", "--image", str(path), "--rois", str(ROIS_PATH),
                                "--only", roi_only])
        except subprocess.TimeoutExpired as exc:
            if attempt:
                raise HTTPException(status_code=504, detail="OCR quá hạn hai lần, bỏ khung hình") from exc
            SESSION.autoplay.log.appendleft("OCR quá hạn, chụp lại cửa sổ game")


class ScanRequest(BaseModel):
    window_id: int
    skip_if_unchanged: bool = False
    run_llm: bool = True


@app.post("/api/scan")
def scan_window(req: ScanRequest) -> Dict[str, Any]:
    if req.skip_if_unchanged and SCAN_LOCK.locked():
        extras = SESSION.last_extras or _build_response_extras(
            SESSION.state, _compute_top_comps(SESSION.state)
        )
        return {
            "ok": True,
            "unchanged": True,
            "busy": True,
            "ocr_ms": 0.0,
            "llm_ms": 0.0,
            "tokens_per_sec": None,
            "state": SESSION.state.model_dump(),
            **extras,
            "advice": SESSION.last_advice,
            "augment_advice": SESSION.last_augment_advice,
            "raw_ocr": {},
        }

    with SCAN_LOCK:
        mapper.maybe_reload()
        SESSION.window_id = req.window_id
        SESSION.last_scan_ts = time.time()
        t0 = time.perf_counter()
        tmp_capture = LATEST_CAPTURE_PATH.parent / f"capture_{time.time_ns()}.png"
        try:
            scan_all_now = (
                SESSION.state.stage in AUGMENT_CHECK_STAGES
                or SESSION.state.screen_mode in ("unknown", "augment", "item_anvil")
            )
            roi_only = ALL_ROIS_ONLY if scan_all_now else CORE_ROIS_ONLY
            local = os.getenv("TFT_LOCAL_OCR")=="1"
            if local:
                roi_only = ALL_ROIS_ONLY
            if SESSION.autoplay.enabled:
                roi_only += ",full"
            ocr_json = _capture_ocr(req.window_id, tmp_capture, roi_only)
            if SESSION.autoplay.enabled and (SESSION.state.screen_mode in ("planning_or_combat", "augment")
                                             or SESSION.autoplay._panel_name(ocr_json.get("rois", {}).get("full", {}).get("lines", []))):
                _recover_small_gold(tmp_capture, ocr_json.get("rois", {}))
                if not local or SESSION.autoplay._panel_name(ocr_json["rois"].get("full",{}).get("lines",[])):
                    _recover_small_hp(tmp_capture, ocr_json.get("rois", {}))
            if not scan_all_now and not local:
                rois_map = ocr_json.get("rois", {})
                header_txt = rois_map.get("aug_header", {}).get("text", "").strip()
                shops_empty = all(not rois_map.get(f"shop_{i}", {}).get("text", "").strip() for i in range(1, 6))
                is_carousel_stage = SESSION.state.stage.endswith("-4")
                if len(header_txt) >= 3 or (shops_empty and not is_carousel_stage):
                    aug_json = _run_vision([
                        "ocr", "--image", str(tmp_capture), "--rois", str(ROIS_PATH),
                        "--only", "aug_1,aug_2,aug_3",
                    ])
                    rois_map.update(aug_json.get("rois", {}))
            if tmp_capture.exists():
                os.replace(tmp_capture, LATEST_CAPTURE_PATH)
        finally:
            if tmp_capture.exists():
                try:
                    tmp_capture.unlink()
                except OSError:
                    pass
        ocr_ms = round((time.perf_counter() - t0) * 1000, 1)

        SESSION.last_ocr = ocr_json
        _stage_roi = ocr_json.get("rois", {}).get("stage")
        if _stage_roi is not None and not str(_stage_roi.get("text", "")).strip():
            # Some arena skins (e.g. carousel -4 rounds) defeat the small stage ROI; fall back to full OCR.
            for _ln in (ocr_json.get("rois", {}).get("full") or {}).get("lines") or []:
                _m = re.search(r"\b([1-8])\s*-\s*([1-7])\b", str(_ln.get("text", "")))
                if _m:
                    _stage_roi["text"] = f"{_m.group(1)}-{_m.group(2)}"
                    break
        new_state = parse_ocr_to_state(ocr_json, prev=SESSION.state)
        if new_state.stage.startswith("1-") and not SESSION.state.stage.startswith("1-"):
            SCOUT.reports.clear()
            SCOUT.samples.clear()
            SCOUT.visited.clear()
            SCOUT.stage = ""
            SCOUT.returning = False
            MATCH.reset()
        if SESSION.autoplay.enabled:
            _fl = (ocr_json.get("rois", {}).get("full") or {}).get("lines") or []
            _joined = " ".join(strip_accents(str(ln.get("text", ""))) for ln in _fl)
            if ("ban da bi ha" in _joined or "hang " in _joined) and any(
                k in _joined for k in ("thoat ngay", "tiep tuc xem", "choi lai")
            ):
                new_state.screen_mode = "non_match_or_uncertain"
        before = SESSION.tracker.owned.copy()
        if SESSION.tracker.observe(new_state):
            observe_units(new_state.stage, list(SESSION.tracker.owned - before))
        fp = new_state.fingerprint()

        top_comps = _compute_top_comps(new_state)
        top_comps = _consider_pivot(new_state, top_comps)
        if (SESSION.autoplay.enabled and not new_state.locked_comp and top_comps
                and new_state.screen_mode == "planning_or_combat"
                and commit_ready(top_comps[0], new_state.stage, SESSION.autoplay.tracked_board(),
                                 SESSION.autoplay.observed_units(), SESSION.autoplay._equipped)):
            new_state.auto_committed = True
            new_state.locked_comp = top_comps[0]["name"]
            new_state.locked_carry = top_comps[0]["carry"]
            top_comps[0]["is_locked"] = True
            SESSION.autoplay.log.appendleft(f"Chốt đội hình {new_state.locked_comp}")
        if new_state.locked_comp:
            matched = next((c for c in top_comps if c["name"] == new_state.locked_comp), None)
            if matched:
                new_state.target_comp = matched["name"]
                new_state.target_comp_units = matched["units"]
        elif top_comps:
            if top_comps[0].get("fit_level") == "low":
                new_state.target_comp = None
                new_state.target_comp_units = []
                msg = "Đầu trận chưa rõ hướng bài — ưu tiên mua khung mạnh & giữ kinh tế."
                if msg not in new_state.warnings:
                    new_state.warnings.append(msg)
            else:
                new_state.target_comp = top_comps[0]["name"]
                new_state.target_comp_units = top_comps[0]["units"]

        _m_old = re.match(r"([1-8])-(\d+)", SESSION.state.stage or "")
        _m_new = re.match(r"([1-8])-(\d+)", new_state.stage or "")
        if _m_old and _m_new and (int(_m_new.group(1)), int(_m_new.group(2))) < (int(_m_old.group(1)), int(_m_old.group(2))):
            SESSION.game_ops = []
            SESSION.placement_logged = False
        SESSION.state = new_state
        extras = _build_response_extras(SESSION.state, top_comps)

        if req.skip_if_unchanged and fp == SESSION.last_fingerprint and (SESSION.last_advice is not None or SESSION.last_augment_advice is not None or new_state.screen_mode in ("non_match_or_uncertain", "carousel")):
            if new_state.screen_mode == "planning_or_combat":
                SESSION.last_advice = build_engine_advice(
                    SESSION.state, top_comps, SESSION.tracker, extras.get("item_advice"),
                    scout_counts=SCOUT.counts(SESSION.state.stage),
                    joint_plans=extras.get("joint_plans"),
                )
                if not SESSION.autoplay.enabled:
                    _log_round_sample(SESSION.state, SESSION.last_advice)
            auto_action = _autoplay_step(ocr_json, extras)
            return {
                "ok": True,
                "unchanged": True,
                "paused": new_state.screen_mode in ("non_match_or_uncertain", "carousel"),
                "ocr_ms": ocr_ms,
                "llm_ms": 0.0,
                "tokens_per_sec": None,
                "state": SESSION.state.model_dump(),
                **extras,
                "advice": SESSION.last_advice,
                "augment_advice": SESSION.last_augment_advice,
                "autoplay": SESSION.autoplay.status(),
                "auto_action": auto_action,
                "raw_ocr": ocr_json.get("rois", {}),
            }

        SESSION.last_fingerprint = fp
        advice = SESSION.last_advice
        augment_advice = None
        paused = False

        if new_state.screen_mode in ("non_match_or_uncertain", "carousel"):
            paused = True
            SESSION.last_augment_advice = None
        elif new_state.screen_mode == "item_anvil":
            SESSION.last_augment_advice = None
        elif len(SESSION.state.augments) >= 2:
            instant_aug = score_augments_instant(SESSION.state, SESSION.state.augments, top_comps)
            think = "; ".join(f"#{i+1}: {r}" for i, r in enumerate(instant_aug["reasons"]))
            log_sample(
                SYSTEM_DECISION,
                build_augment_prompt(SESSION.state, SESSION.state.augments),
                f"<think>\n{think}\n</think>\n\n" + json.dumps({"pick": instant_aug["pick"]}),
            )
            augment_advice = {
                "augments": SESSION.state.augments,
                "plan": {"pick": instant_aug["pick"]},
                "instant_pick": instant_aug["pick"],
                "instant_scores": instant_aug["scores"],
                "instant_reasons": instant_aug["reasons"],
                "think": f"Gợi ý nhanh ({instant_aug['instant_ms']}ms): " + think,
                "llm_ms": instant_aug["instant_ms"],
                "is_instant": True,
            }
            SESSION.last_augment_advice = augment_advice
        else:
            SESSION.last_augment_advice = None
            advice = build_engine_advice(
                SESSION.state, top_comps, SESSION.tracker, extras.get("item_advice"),
                scout_counts=SCOUT.counts(SESSION.state.stage),
                joint_plans=extras.get("joint_plans"),
            )
            SESSION.last_advice = advice
            if not SESSION.autoplay.enabled:
                _log_round_sample(SESSION.state, advice)

        auto_action = _autoplay_step(ocr_json, extras)
        return {
            "ok": True,
            "unchanged": False,
            "paused": paused,
            "ocr_ms": ocr_ms,
            "llm_ms": 0.0,
            "tokens_per_sec": None,
            "state": SESSION.state.model_dump(),
            **extras,
            "advice": advice,
            "augment_advice": augment_advice,
            "autoplay": SESSION.autoplay.status(),
            "auto_action": auto_action,
            "raw_ocr": ocr_json.get("rois", {}),
        }


class AdviseRequest(BaseModel):
    custom_prompt: Optional[str] = None


@app.post("/api/advise")
def api_advise(req: AdviseRequest) -> Dict[str, Any]:
    top_comps = _compute_top_comps(SESSION.state)
    if not req.custom_prompt and top_comps and not SESSION.state.target_comp:
        if top_comps[0].get("fit_level") != "low":
            SESSION.state.target_comp = top_comps[0]["name"]
            SESSION.state.target_comp_units = top_comps[0]["units"]
    extras = _build_response_extras(SESSION.state, top_comps)
    if req.custom_prompt:
        advice = advise_round_plan(SESSION.state, custom_prompt=req.custom_prompt, top_comps=top_comps)
    else:
        advice = build_engine_advice(
            SESSION.state, top_comps, SESSION.tracker, extras.get("item_advice"),
            scout_counts=SCOUT.counts(SESSION.state.stage),
            joint_plans=extras.get("joint_plans"),
        )
    SESSION.last_advice = advice
    return {
        "state": SESSION.state.model_dump(),
        **extras,
        "advice": advice,
        "augment_advice": SESSION.last_augment_advice,
    }


@app.post("/api/explain")
def api_explain() -> Dict[str, Any]:
    st = SESSION.state
    extras = SESSION.last_extras or _build_response_extras(st, _compute_top_comps(st))
    econ = extras.get("econ", {})
    marks = extras.get("shop_marks", [])
    buy_marks = [f"{m['name']} ({m['label']})" for m in marks if m.get("mark") != "skip"]
    pool = [f"{p['name']} {p['owned']}/{p['need']} ({p['flow']})" for p in (extras.get("pool_plan") or [])[:5]]
    lines = [
        f"Vòng {st.stage}, Lv {st.level}, {st.gold} vàng, {st.hp} máu. Đội mục tiêu: {st.target_comp or 'chưa rõ'}.",
        f"Quyết định kinh tế: {econ.get('action', 'save')} (giữ {econ.get('reserve', 0)}v, roll {econ.get('rolls', 0)} lượt) — {econ.get('reason', '')}",
        f"Shop đánh dấu: {', '.join(buy_marks) if buy_marks else 'không có tướng cần mua'}.",
        f"Pool mục tiêu: {', '.join(pool) if pool else 'chưa rõ'}.",
    ]
    if SESSION.last_augment_advice:
        aug_pick = SESSION.last_augment_advice.get("plan", {}).get("pick")
        lines.append(f"Lõi đang chọn: #{aug_pick}.")
    lines.append("Hãy giải thích ngắn gọn bằng tiếng Việt (3-4 câu) tại sao nên làm theo kế hoạch này.")
    try:
        return explain_plan("\n".join(lines))
    except Exception as e:
        return {"explanation": "", "error": str(e)}


class OwnedRequest(BaseModel):
    action: str  # "add" | "remove" | "clear"
    name: Optional[str] = None


@app.post("/api/owned")
def api_owned(req: OwnedRequest) -> Dict[str, Any]:
    if req.action == "clear":
        SESSION.tracker.clear_owned()
    elif req.action == "add" and req.name:
        SESSION.tracker.add_owned(req.name, manual=True)
    elif req.action == "remove" and req.name:
        SESSION.tracker.remove_owned(req.name)
    top_comps = _compute_top_comps(SESSION.state)
    extras = _build_response_extras(SESSION.state, top_comps)
    SESSION.last_advice = build_engine_advice(
        SESSION.state, top_comps, SESSION.tracker, extras.get("item_advice"),
        scout_counts=SCOUT.counts(SESSION.state.stage),
        joint_plans=extras.get("joint_plans"),
    )
    return {
        "state": SESSION.state.model_dump(),
        **extras,
        "advice": SESSION.last_advice,
        "augment_advice": SESSION.last_augment_advice,
    }


@app.post("/api/new-game")
def api_new_game() -> Dict[str, Any]:
    if os.getenv("TFT_SINGLE_GAME") == "1":
        # The previous client may have been restarted during a memory pause.
        SESSION.window_id = None
    SESSION.state = GameState()
    SESSION.tracker.reset()
    SESSION.last_advice = None
    SESSION.last_augment_advice = None
    SESSION.last_fingerprint = None
    SESSION.last_extras = {}
    SESSION.game_ops = []
    SESSION.placement_logged = False
    top_comps = _compute_top_comps(SESSION.state)
    extras = _build_response_extras(SESSION.state, top_comps)
    return {
        "state": SESSION.state.model_dump(),
        **extras,
        "advice": None,
        "augment_advice": None,
    }


def _overlay_lines(st: GameState, extras: Dict[str, Any]) -> List[str]:
    """Real-time decision text shown in the in-game overlay panel."""
    lines: List[str] = []
    if st.screen_mode == "planning_or_combat":
        if st.target_comp:
            lines.append(f"Bài: {st.target_comp}")
        econ = extras.get("econ") or {}
        act = econ.get("action", "save")
        if act == "roll":
            head = f"ROLL {econ.get('rolls', 0)} lượt (giữ {econ.get('reserve', 0)}v)"
        elif act == "level":
            head = f"LÊN CẤP {econ.get('level_target', st.level + 1)}"
        else:
            head = "GIỮ VÀNG"
        reason = econ.get("reason", "")
        lines.append(f"► {head}: {reason}".strip(" :"))
        buys = [
            f"{m['name']} ({m['label']})" + ("" if m.get("affordable", True) else " [thiếu vàng]")
            for m in extras.get("shop_marks", [])
            if m.get("mark") != "skip"
        ]
        if buys:
            lines.append("MUA: " + ", ".join(buys[:5]))
        lineup = extras.get("lineup") or {}
        if lineup.get("front") or lineup.get("back"):
            lines.append("Trước " + ", ".join(lineup["front"]) + " · Sau " + ", ".join(lineup["back"]))
        ia = extras.get("item_advice") or {}
        craftable = [c for c in ia.get("craftable", []) if c.get("is_bis")]
        if craftable:
            c = craftable[0]
            holders = "/".join(c.get("holders") or [])
            lines.append(f"GHÉP NGAY: {c['name']} ({c['short_recipe']})" + (f" → {holders}" if holders else ""))
        else:
            parts = []
            for g in (ia.get("auto_slam_guide") or [])[:2]:
                its = g.get("items") or []
                if its:
                    parts.append(f"{g['holder']} ← {its[0]['name']} ({its[0]['short_recipe']})")
            if parts:
                lines.append("ĐỒ: " + " · ".join(parts))
        bis_champs = ia.get("bis_champions") or []
        if bis_champs:
            parts = []
            for bc in bis_champs[:3]:
                its = ", ".join(it.get("vi_name") or it["name"] for it in bc.get("items", [])[:3])
                role = "Tank" if bc.get("role") == "front" else "Carry"
                parts.append(f"{bc['champion']}({role})←{its}")
            lines.append("ĐỒ CHUẨN: " + " · ".join(parts))
    elif st.screen_mode == "augment" and SESSION.last_augment_advice:
        aug_adv = SESSION.last_augment_advice
        pick = aug_adv.get("plan", {}).get("pick")
        augs = aug_adv.get("augments", [])
        reasons = aug_adv.get("instant_reasons") or []
        if pick and 1 <= int(pick) <= len(augs):
            lines.append(f"★ CHỌN LÕI #{pick}: {augs[int(pick) - 1].split(':', 1)[0]}")
        for idx, a in enumerate(augs[:3], start=1):
            r = reasons[idx - 1] if idx - 1 < len(reasons) else ""
            mark = "★" if idx == pick else " "
            lines.append(f"{mark} {idx}) {a.split(':', 1)[0]} — {r}")
    elif st.screen_mode == "tutorial":
        lines.append("HƯỚNG DẪN: tự kéo tướng vào sân / bấm nút tiếp tục")
    elif st.screen_mode == "item_anvil":
        ap = (extras.get("item_advice") or {}).get("anvil_pick")
        if ap:
            lines.append(f"★ CHỌN ĐỒ #{ap['pick']}: {ap['item']} — {ap.get('reason', '')}")
            for idx, it in enumerate((ap.get("items") or [])[:3], start=1):
                mark = "★" if idx == ap["pick"] else " "
                lines.append(f"{mark} {idx}) {it}")
        ap = SESSION.autoplay
        if ap.enabled:
            lines.append(f"TỰ CHƠI: {ap.last_action or 'đang chờ lượt'}")
    return lines


@app.get("/api/bis")
def get_bis() -> Dict[str, Any]:
    """Standard item list (BiS) per champion across all MetaTFT + curated comps."""
    data = load_champion_bis()
    return {"champions": data, "count": len(data), "sample": champion_bis_list("Jinx")}


@app.get("/api/overlay")
def get_overlay() -> Dict[str, Any]:
    st = SESSION.state
    now_ts = time.time()
    visible = (
        SESSION.overlay_enabled
        and SESSION.window_id is not None
        and (now_ts - SESSION.last_scan_ts) <= 15.0
        and st.screen_mode in ("planning_or_combat", "augment", "item_anvil", "tutorial")
    )
    if not visible:
        return {"visible": False, "window_id": SESSION.window_id, "boxes": [], "lines": []}

    rois = load_rois()
    extras = SESSION.last_extras or {}
    boxes: List[Dict[str, Any]] = []

    if st.screen_mode == "planning_or_combat":
        for m in extras.get("shop_marks", []):
            if m.get("mark") == "skip":
                continue
            roi = rois.get(f"shop_{m['slot']}")
            if not roi:
                continue
            y = max(0.0, float(roi["y"]) - SHOP_CARD_EXTEND_UP)
            h = float(roi["h"]) + (float(roi["y"]) - y)
            color = {"buy": "green", "flex": "blue", "pair": "yellow"}.get(m["mark"], "blue")
            boxes.append({
                "x": float(roi["x"]),
                "y": round(y, 4),
                "w": float(roi["w"]),
                "h": round(h, 4),
                "color": color,
                "label": m["label"],
            })

        econ = extras.get("econ")
        gold_roi = rois.get("gold")
        if econ and gold_roi:
            act = econ.get("action", "save")
            if act == "roll":
                e_color = "amber"
                e_label = f"ROLL → giữ {econ.get('reserve', 0)}v ({econ.get('rolls', 0)} lượt)"
            elif act == "level":
                e_color = "blue"
                e_label = f"LÊN CẤP {econ.get('level_target', st.level + 1)}"
            else:
                e_color = "green"
                e_label = "GIỮ VÀNG"
            boxes.append({
                "x": float(gold_roi["x"]),
                "y": float(gold_roi["y"]),
                "w": float(gold_roi["w"]),
                "h": float(gold_roi["h"]),
                "color": e_color,
                "label": e_label,
            })
    elif st.screen_mode == "augment" and SESSION.last_augment_advice:
        aug_adv = SESSION.last_augment_advice
        pick = aug_adv.get("plan", {}).get("pick")
        scores = aug_adv.get("instant_scores") or []
        for idx in range(1, 4):
            roi = rois.get(f"aug_{idx}")
            if not roi:
                continue
            sc_val = scores[idx - 1] if (idx - 1) < len(scores) else None
            sc_str = f"{sc_val:g}" if sc_val is not None else ""
            if pick == idx:
                boxes.append({
                    "x": float(roi["x"]),
                    "y": float(roi["y"]),
                    "w": float(roi["w"]),
                    "h": float(roi["h"]),
                    "color": "amber",
                    "label": f"CHỌN ★ {sc_str}".strip(),
                })
            elif idx <= len(aug_adv.get("augments", [])):
                boxes.append({
                    "x": float(roi["x"]),
                    "y": float(roi["y"]),
                    "w": float(roi["w"]),
                    "h": float(roi["h"]),
                    "color": "gray",
                    "label": sc_str or f"#{idx}",
                })
    elif st.screen_mode == "item_anvil":
        anvil_pick = (extras.get("item_advice") or {}).get("anvil_pick")
        if anvil_pick and anvil_pick.get("pick"):
            pick = int(anvil_pick["pick"])
            if getattr(st, "anvil_panel", "") == "bottom":
                cx = (0.376, 0.497, 0.620)[min(max(pick, 1), 3) - 1]
                boxes.append({
                    "x": cx - 0.058, "y": 0.836, "w": 0.116, "h": 0.112,
                    "color": "blue", "label": f"CHỌN: {anvil_pick.get('item', '')}",
                })
            else:
                roi = rois.get(f"aug_{pick}")
                if roi:
                    boxes.append({
                        "x": float(roi["x"]),
                        "y": float(roi["y"]),
                        "w": float(roi["w"]),
                        "h": float(roi["h"]),
                        "color": "blue",
                        "label": "CHỌN",
                    })

    return {
        "visible": True,
        "window_id": SESSION.window_id,
        "boxes": boxes,
        "lines": _overlay_lines(st, extras),
    }


@app.post("/api/overlay/toggle")
def toggle_overlay() -> Dict[str, Any]:
    SESSION.overlay_enabled = not SESSION.overlay_enabled
    return {"enabled": SESSION.overlay_enabled}


@app.get("/api/autoplay")
def api_autoplay_status() -> Dict[str, Any]:
    return SESSION.autoplay.status()


@app.get("/api/meta")
def get_meta_status() -> Dict[str, Any]:
    return {
        "version": load_json(DATA_DIR / "meta_version.json", {}),
        "status": load_json(SCRATCH_DIR / "meta" / "status.json", {}),
    }


@app.get("/api/rl")
def api_rl_status() -> Dict[str, Any]:
    return rl_status()


@app.post("/api/autoplay/toggle")
def api_autoplay_toggle() -> Dict[str, Any]:
    if SESSION.autoplay.enabled:
        HISTORY.mark_assisted()
    SESSION.autoplay.set_enabled(not SESSION.autoplay.enabled)
    return SESSION.autoplay.status()


class AutoPlayRequest(BaseModel):
    enabled: bool


@app.post("/api/autoplay")
def api_autoplay_set(req: AutoPlayRequest) -> Dict[str, Any]:
    if SESSION.autoplay.enabled and not req.enabled:
        HISTORY.mark_assisted()
    SESSION.autoplay.set_enabled(req.enabled)
    return SESSION.autoplay.status()


class AugmentRequest(BaseModel):
    augments: List[str]
    fast_only: bool = False


@app.post("/api/augment")
def api_augment(req: AugmentRequest) -> Dict[str, Any]:
    if not req.augments:
        raise HTTPException(status_code=400, detail="Provide 1-3 augment names")
    top_comps = _compute_top_comps(SESSION.state)
    instant = score_augments_instant(SESSION.state, req.augments, top_comps)
    if req.fast_only:
        return {
            "plan": {"pick": instant["pick"]},
            "instant_pick": instant["pick"],
            "instant_scores": instant["scores"],
            "instant_reasons": instant["reasons"],
            "think": "; ".join(f"#{i+1}: {r}" for i, r in enumerate(instant["reasons"])),
            "llm_ms": instant["instant_ms"],
            "is_instant": True,
        }
    try:
        res = advise_augment(SESSION.state, req.augments)
        res["instant_pick"] = instant["pick"]
        res["instant_reasons"] = instant["reasons"]
        if res.get("uncertain") or not res.get("plan", {}).get("pick"):
            res["plan"] = {"pick": instant["pick"]}
        return res
    except Exception:
        return {
            "plan": {"pick": instant["pick"]},
            "instant_pick": instant["pick"],
            "instant_reasons": instant["reasons"],
            "think": "; ".join(f"#{i+1}: {r}" for i, r in enumerate(instant["reasons"])),
            "llm_ms": instant["instant_ms"],
            "is_instant": True,
        }


class ItemHolderRequest(BaseModel):
    item_name: str
    units: Optional[List[str]] = None
    use_llm: bool = False


@app.post("/api/item-holder")
def api_item_holder(req: ItemHolderRequest) -> Dict[str, Any]:
    units = req.units if req.units else (SESSION.state.board + SESSION.state.bench)
    top_comps = _compute_top_comps(SESSION.state)
    if not req.use_llm:
        res = recommend_item_holder_instant(req.item_name, units, top_comps)
        holder = (res.get("plan") or {}).get("holder")
        if holder:
            log_sample(
                SYSTEM_DECISION,
                build_item_holder_prompt(req.item_name, units),
                f"<think>\n{res.get('think', '')}\n</think>\n\n" + json.dumps({"holder": holder}, ensure_ascii=False),
            )
        return res
    try:
        return advise_item_holder(req.item_name, units)
    except Exception:
        return recommend_item_holder_instant(req.item_name, units, top_comps)


class AskRequest(BaseModel):
    question: str


@app.post("/api/ask")
def api_ask(req: AskRequest) -> Dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is empty")
    try:
        return ask_knowledge(req.question.strip())
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"llama-server error: {e}")


@app.get("/api/rois")
def get_rois() -> Dict[str, Any]:
    return load_rois()


@app.post("/api/rois")
def update_rois(rois: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    save_rois(rois)
    return {"ok": True, "rois": rois}


@app.get("/api/preview-rois")
def preview_rois() -> FileResponse:
    if not LATEST_CAPTURE_PATH.exists():
        raise HTTPException(status_code=404, detail="No capture yet. Scan a window first.")
    img = Image.open(LATEST_CAPTURE_PATH).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    rois = load_rois()
    colors = ["#22d3ee", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#60a5fa"]
    for idx, (name, box) in enumerate(rois.items()):
        color = colors[idx % len(colors)]
        x0 = int(box["x"] * w)
        y0 = int(box["y"] * h)
        x1 = int((box["x"] + box["w"]) * w)
        y1 = int((box["y"] + box["h"]) * h)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        draw.text((x0 + 4, max(0, y0 + 2)), name, fill=color)
    img.save(LATEST_PREVIEW_PATH)
    return FileResponse(LATEST_PREVIEW_PATH, media_type="image/png")


def _auto_window_id(windows):
    candidates = [w for w in windows if w.get("is_tft_candidate")]
    if os.getenv("TFT_SINGLE_GAME") == "1":
        candidates = [w for w in candidates if w.get("owner") == "TFTClient-Mac-Shipping"]
        if len(candidates) != 1:
            return None
    return int(candidates[0]["id"]) if candidates else None


def _auto_loop() -> None:
    """Server-side autonomous scan+autoplay loop (does not depend on the HUD webview)."""
    while True:
        time.sleep(.08 if (SESSION.state.hp or 100)<=35 or os.getenv("TFT_LOCAL_OCR")=="1" else .4)
        if not SESSION.autoplay.enabled:
            continue
        if SESSION.window_id is None:
            try:
                wins = _run_vision(["list-windows"]).get("windows", [])
                SESSION.window_id = _auto_window_id(wins)
            except Exception:
                pass
            if SESSION.window_id is None:
                time.sleep(1)
            continue
        if SCAN_LOCK.locked():
            continue
        try:
            started = time.perf_counter()
            result = scan_window(ScanRequest(window_id=SESSION.window_id, skip_if_unchanged=True, run_llm=False))
            if os.getenv("TFT_SCAN_TIMING")=="1":
                with (LATEST_CAPTURE_PATH.parent/"scan-timing.jsonl").open("a") as out:
                    print(json.dumps([int(time.time()), SESSION.state.stage, result["ocr_ms"],
                                      round(1000*(time.perf_counter()-started)), bool(result.get("auto_action"))]),file=out)
        except Exception as exc:
            SESSION.autoplay.log.appendleft(f"Lỗi quét: {type(exc).__name__} {str(exc)[:100]}")


threading.Thread(target=_auto_loop, daemon=True, name="tft-auto-loop").start()
