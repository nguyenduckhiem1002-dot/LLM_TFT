"""Auto-play driver: turns engine decisions into mouse/keyboard input into the TFT window."""

from collections import deque
import json
import os
import re
import subprocess
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from coach.refocus import Refocus
from coach.formation import planned_hexes
from coach.augment_advisor import reset_slot
from coach.emblems import emblem_name, holder_count, trait_key
from coach.resources import ARTIFACT_NAMES, item_key
from coach.roster import bare_one_star, package_icon, package_tooltip, sale_candidate, upgrade
from coach.config import BIN_DIR, DATA_DIR, load_json, load_rois
from coach.item_advisor import COMPONENTS, RECIPES, load_champion_bis
from coach.vi_en_map import mapper, strip_accents

FIGHT_LABELS = ("chien dau",)

ITEM_X = 0.017
INPUT_BIN = BIN_DIR / "tft-input"
CONFIG_PATH = DATA_DIR / "autoplay.json"

QUEUE_BUTTONS = {
    "choi", "choi lai", "danh lai", "tim tran", "tim dau", "chap nhan",
    "chap nhan tran", "dong y", "xac nhan", "vao tran", "bat dau",
    "san sang", "thoat ngay", "tiep tuc",
}
TUTORIAL_BUTTONS = {
    "chien dau", "tiep tuc", "bat dau", "da hieu", "ok", "dong y", "bo qua",
    "xong", "tiep", "chon", "hoan tat", "thoat ngay",
}
DEFAULT_TUTORIAL_DRAGS = [
    [[0.215, 0.72], [0.495, 0.432]],
    [[0.215, 0.72], [0.432, 0.432]],
    [[0.344, 0.72], [0.466, 0.495]],
]
# TFT mobile board formation coordinates (front row first, then back row).
DEFAULT_BOARD_TARGETS: List[Tuple[float, float]] = [
    (x, .405) for x in (.470, .531, .409, .592, .348, .653, .287)
] + [
    (x, .610) for x in (.298, .697, .365, .630, .432, .563, .498)
] + [
    (x, .470) for x in (.498, .435, .561, .372, .624, .309, .687)
] + [
    (x, .535) for x in (.465, .530, .400, .595, .335, .660, .270)
]
XP_LABELS = ("mua xp", "mua kinh nghiem")
ROLL_LABELS = ("doi lai", "lam moi", "doi moi", "doilai", "lammoi", "doimoi")
CAROUSEL_CLICKS: List[Tuple[float, float]] = [(0.5, 0.5), (0.45, 0.55), (0.55, 0.55)]
# Bottom "Chọn Một" 3-card item picker card centers.


def combat_banner(lines):
    # A magnetic remover tooltip also mentions "giao tranh".
    for line in lines:
        text = re.sub("[^a-z]", "", strip_accents(line.get("text","")))
        if text != "giaotranh":
            continue
        box = line.get("box")
        if not box or (len(box)==4 and .35<=box[0]+box[2]/2<=.65 and box[1]<.30):
            return True
    return False


class AutoPlayer:
    def __init__(self) -> None:
        self.enabled: bool = False
        self._refocus = Refocus()
        self._focus_error = ""
        self._pending_econ = None
        self.cooldowns: Dict[str, float] = {}
        self.attempts: Dict[str, int] = {}
        self.log: Deque[str] = deque(maxlen=8)
        self.last_action: str = ""
        self._drag_idx: int = 0
        self._carousel_idx: int = 0
        self._tut_tick: int = 0
        self._orb_tries: Dict[Any, int] = {}
        self._orb_budget: Dict[str, int] = {}
        self._drag_budget: Dict[str, int] = {}
        self._buy_budget: Dict[str, int] = {}
        self._bench_full_stage: str = ""
        self._xp_budget: Dict[str, int] = {}
        self._roll_budget: Dict[str, int] = {}
        self._place_blocked_stage: str = ""
        self._last_mode: Optional[str] = None
        self._last_stage: str = ""
        self.planning_frame = False
        self.rush = False
        # Champion identity tracking (OCR cannot read unit names): bench slot idx -> name, hex target -> name.
        self._bench_names: Dict[int, str] = {}
        self._board_names: Dict[Tuple[float, float], str] = {}
        self._pending_place: Optional[Dict[str, Any]] = None
        self._item_queue: List[str] = []
        self._hover_pending: Optional[Dict[str, Any]] = None
        self._sell_budget: Dict[str, int] = {}
        self._orb_target: Optional[Dict[str, Any]] = None
        self._icons = {}
        self._slot_items: Dict[float, str] = {}
        self._inspect = None
        self._inspected = set()
        self._craft = None
        self._deferred_items = set()
        self._gear_turn = None
        self._hover_index = 0
        self._hovered = set()
        self._unread_icons = {}
        self._pending_buys = None
        self._slot_check = self._sold = None
        self._examined, self._avoid = set(), set()
        self._sale_skips = set()
        self._seen_slots, self._rejected = set(), set()
        self._package_checks = set()
        self._package_pending = None
        self._combat_reserved = 0
        self._roles, self._released = {}, []
        self._augment_attempts = {}
        self._augment_used = set()
        self._augment_wait = None
        self._augment_start = None
        meta_items = load_json(DATA_DIR/"meta_items.json",{}) or {}
        self._alternatives = meta_items.get("alternatives",{})
        self._artifacts = meta_items.get("artifacts",{})
        self._equipped = {}
        self.selected_augments = {}
        self._pending_augment = None
        self._equip_check = None
        self._missing_hexes = set()
        self._partial_slots = None
        self._swapped_stage = ""
        self._positioned = set()
        self._merge_attempts = set()
        self._identity_loaded = False
        self._identity_saved_at = 0.0
        self._identity_path = BIN_DIR.parent / ".runtime" / "autoplay_identity.json"

    def set_enabled(self, flag: bool) -> None:
        self._package_pending = None
        self.enabled = bool(flag)
        self._pending_econ = None
        self._focus_error = ""
        self._pending_augment = None
        self._slot_check = self._inspect = None
        self.attempts.clear()
        self.cooldowns.clear()
        self._orb_tries.clear()
        self._orb_budget.clear()
        self._drag_budget.clear()
        self._sell_budget.clear()
        self._orb_target = None
        self._deferred_items.clear()
        self._gear_turn = None
        self._pending_buys = self._craft = self._hover_pending = None
        self._buy_budget.clear()
        self._bench_full_stage = ""
        self._xp_budget.clear()
        self._roll_budget.clear()
        self._place_blocked_stage = ""
        self.log.clear()
        self.last_action = "BẬT tự chơi" if self.enabled else "TẮT tự chơi"

    def tracked_board(self):
        return list(self._board_names.values()) if self.enabled else []

    def status(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "last_action": self.last_action, "log": list(self.log)}

    def _run_input(self, args: List[str]) -> Tuple[bool, str]:
        if not INPUT_BIN.exists():
            return False, "missing bin/tft-input"
        try:
            proc = subprocess.run(
                [str(INPUT_BIN), *args], capture_output=True, text=True, timeout=5
            )
            out = proc.stdout.strip()
            data = json.loads(out) if out.startswith("{") else {}
            if proc.returncode == 0 and data.get("ok"):
                return True, ""
            return False, data.get("error") or proc.stderr.strip() or "input failed"
        except Exception as e:
            return False, str(e)

    def focus_ready(self, wid):
        ok, err = self._run_input(["focus", "--window-id", str(wid)])
        if not ok:
            if self._focus_error != err:
                self._package_pending = None
                self._focus_error = err
                self._slot_check = self._inspect = self._hover_pending = None
                self._record("Tạm dừng thao tác, kiểm tra cửa sổ game", False, err)
            if (self.enabled and "not frontmost" in err and os.getenv("TFT_AUTO_REFOCUS") == "1"
                    and self._refocus.attempt(wid)):
                self._record("Đã yêu cầu đưa TFT lên trước, chờ xác nhận focus", True)
            return False
        if self._focus_error:
            self._focus_error = ""
            self._record("Game đã có focus, chờ ảnh mới", True)
            return False
        return True

    def _record(self, msg: str, ok: bool, err: str = "") -> Dict[str, Any]:
        self.last_action = msg
        self.log.appendleft(msg if ok or not err else f"{msg} (lỗi: {err[:80]})")
        return {"ok": ok, "action": msg, "error": err}

    def _ready(self, key: str, now: float, cooldown_s: float) -> bool:
        if self.attempts.get(key, 0) >= 3:
            return False
        if now - self.cooldowns.get(key, 0.0) < cooldown_s:
            return False
        return True

    @staticmethod
    def _transient(err: str) -> bool:
        return ("Accessibility" in err) or ("frontmost" in err)

    def _click(self, window_id: int, nx: float, ny: float, label: str, key: str, now: float) -> Dict[str, Any]:
        self.cooldowns[key] = now
        if .86 <= nx <= .92 and 0 <= ny <= .10:
            return self._record("Chặn nhấp vào vùng cài đặt", False)
        ok, err = self._run_input(["click", "--window-id", str(window_id), "--nx", f"{nx:.4f}", "--ny", f"{ny:.4f}"])
        if ok:
            self.attempts.pop(key, None)
        elif not self._transient(err):
            self.attempts[key] = self.attempts.get(key, 0) + 1
        return self._record(label, ok, err)

    def _double_click(self, window_id: int, nx: float, ny: float, label: str, key: str, now: float) -> Dict[str, Any]:
        # Loot orbs only pop on a fast double-click; a single click just focuses them.
        self.cooldowns[key] = now
        if .86 <= nx <= .92 and 0 <= ny <= .10:
            return self._record("Chặn nhấp vào vùng cài đặt", False)
        ok, err = self._run_input(["click", "--window-id", str(window_id), "--nx", f"{nx:.4f}", "--ny", f"{ny:.4f}"])
        if ok:
            ok, err = self._run_input(["click", "--window-id", str(window_id), "--nx", f"{nx:.4f}", "--ny", f"{ny:.4f}"])
        if ok:
            self.attempts.pop(key, None)
        elif not self._transient(err):
            self.attempts[key] = self.attempts.get(key, 0) + 1
        return self._record(label, ok, err)

    def _key(self, window_id: int, key_name: str, label: str, key: str, now: float) -> Dict[str, Any]:
        self.cooldowns[key] = now
        ok, err = self._run_input(["key", "--window-id", str(window_id), "--key", key_name])
        if ok:
            self.attempts.pop(key, None)
        elif not self._transient(err):
            self.attempts[key] = self.attempts.get(key, 0) + 1
        return self._record(label, ok, err)

    @staticmethod
    def _image_clusters(
        image_path: Optional[str],
        pred: Any,
        x0: float, x1: float, y0: float, y1: float,
        min_count: int, merge: float = 0.04, cell: int = 24, max_out: int = 8,
    ) -> List[Tuple[float, float]]:
        if not image_path:
            return []
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return []
        w, h = img.size
        px = img.load()
        cells: Dict[Tuple[int, int], int] = {}
        step = max(1, w // 760)
        for y in range(int(h * y0), int(h * y1), step):
            for x in range(int(w * x0), int(w * x1), step):
                if pred(*px[x, y]):
                    key = (x // cell, y // cell)
                    cells[key] = cells.get(key, 0) + 1
        pts = sorted([(c, k) for k, c in cells.items() if c >= min_count], reverse=True)
        out: List[Tuple[float, float]] = []
        for _, (gx, gy) in pts:
            cx, cy = (gx * cell + cell / 2) / w, (gy * cell + cell / 2) / h
            if all(abs(cx - ox) > merge or abs(cy - oy) > merge for ox, oy in out):
                out.append((cx, cy))
            if len(out) >= max_out:
                break
        return out

    @classmethod
    def detect_gold_orbs(cls, image_path: Optional[str]) -> List[Tuple[float, float]]:
        """Gold coin orbs on the board."""
        return cls._image_clusters(
            image_path,
            lambda r, g, b: r > 200 and g > 160 and b < 110 and r - b > 110,
            0.25, 0.75, 0.25, 0.70, 8, merge=0.035, max_out=6,
        )

    @classmethod
    def detect_treasure_orbs(cls, image_path: Optional[str]) -> List[Tuple[float, float]]:
        """True blue loot orbs only (round ~48-96px sphere with dark swirl + bright cyan "?" glyph)."""
        if not image_path:
            return []
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return []
        w, h = img.size
        # Test the blue core and cyan rim separately. Connected components
        # merge an orb touching the blue board-capacity watermark into that text.
        r, g, b = np.asarray(img).transpose(2, 0, 1)
        dark = (r < 95) & (g < 125) & (b > 135)
        cyan = (g > 165) & (b > 190) & (r < 170)
        scale = h / 1112
        step = max(1, round(4 * scale))
        yy, xx = np.mgrid[int(.12*h):int(.655*h):step, int(.23*w):int(.77*w):step]
        cy, cx = yy.ravel(), xx.ravel()
        keep = dark[cy, cx] | cyan[cy, cx]
        cy, cx = cy[keep], cx[keep]
        a, b = np.mgrid[-24:25:4, -24:25:4]
        inside = a*a + b*b <= 26**2
        dx = np.rint(b[inside]*scale).astype(int)
        dy = np.rint(a[inside]*scale).astype(int)
        iy, ix = cy[:, None]+dy, cx[:, None]+dx
        keep = (dark[iy, ix].mean(axis=1) > .40) & (cyan[iy, ix].mean(axis=1) > .13)
        cy, cx = cy[keep], cx[keep]
        angle = np.arange(48) * np.pi / 24
        radius = np.array([26, 28, 30, 32])[:, None] * scale
        dy = np.rint(radius * np.sin(angle)).astype(int)
        dx = np.rint(radius * np.cos(angle)).astype(int)
        rim = cyan[cy[:, None, None] + dy, cx[:, None, None] + dx]
        scores = rim.any(axis=1).mean(axis=1)
        out = []
        for i in np.argsort(-scores):
            if scores[i] < .58:
                break
            x, y = float(cx[i]/w), float(cy[i]/h)
            if all(abs(x-u) > .032 or abs(y-v) > .05 for u, v in out):
                out.append((x, y))
        return out[:14]

    @staticmethod
    def detect_gold_orbs(image_path):
        """Find a bright gold ring around a darker core and yellow question mark."""
        if not image_path:
            return []
        try:
            with Image.open(image_path) as im:
                w, h = im.size
                r, g, b = np.asarray(im.convert("RGB")).transpose(2, 0, 1)
        except OSError:
            return []
        yellow = (r > 231) & (g > 172) & (g < 237) & (b < 115)
        core = (r > 238) & (g > 208) & (b < 150)
        scale = h / 752
        y, x = np.nonzero(core[::2, ::2])
        y, x = y * 2, x * 2
        valid = (x > .23*w) & (x < .77*w) & (y > .12*h) & (y < .65*h)
        y, x = y[valid], x[valid]
        if not len(x):
            return []
        angles = np.arange(40) * np.pi / 20
        def ring(mask, sizes):
            radii = np.array(sizes)[:, None] * scale
            dy = np.rint(radii * np.sin(angles)).astype(int)
            dx = np.rint(radii * np.cos(angles)).astype(int)
            return mask[y[:, None, None]+dy, x[:, None, None]+dx]
        rim = ring(yellow, [20, 23, 26, 29]).any(axis=1).mean(axis=1)
        shadow = ring((g < 137) & (b < 115), [8, 12, 15]).mean(axis=(1, 2))
        outside = ring(yellow, [34, 38, 42]).mean(axis=(1, 2))
        points = []
        for i in np.argsort(-rim):
            if rim[i] < .68:
                break
            if shadow[i] < .32 or outside[i] > .23:
                continue
            u, v = float(x[i]/w), float(y[i]/h)
            if all(abs(u-a) > .032 or abs(v-b) > .05 for a,b in points):
                points.append((u, v))
        return points[:8]

    @staticmethod
    def _bar_centers(mask, min_width):
        """Locate continuous horizontal HP bars, merging adjacent scan lines."""
        h, w = mask.shape
        out = []
        # Thin separators mark HP segments on the same unit.
        mask[:, 1:-1] |= mask[:, :-2] & mask[:, 2:]
        gaps = mask[:, :-3] & mask[:, 3:]
        mask[:, 1:-2] |= gaps
        mask[:, 2:-1] |= gaps
        for y in range(int(h * .12), int(h * .73)):
            if not mask[y].any():
                continue
            edges = np.flatnonzero(np.diff(mask[y], prepend=False, append=False))
            for left, right in edges.reshape(-1, 2):
                if not min_width * w <= right - left <= .046 * w:
                    continue
                cx, cy = float((left + right) / (2*w)), y / h
                if .19 <= cx <= .80 and all(abs(cx-x) > .023 or abs(cy-v) > .012 for x, v in out):
                    out.append((cx, cy))
        return out

    @classmethod
    def detect_units(cls, image_path: Optional[str]) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """Locate our units via their green HP bars: returns (bench_bars, board_bars)."""
        if not image_path:
            return [], []
        try:
            with Image.open(image_path) as img:
                rgb = np.asarray(img.convert("RGB"))
        except OSError:
            return [], []
        r, g, b = rgb.transpose(2, 0, 1)
        green = g.astype(np.int16) - np.maximum(r,b)
        bars = cls._bar_centers((g > 138) & (green > 54), .022)
        bench, board = [], []
        for x, y in bars:
            if y > 0.62:
                bench.append((x, y))
            elif x >= 0.27 and y <= 0.60:
                board.append((x, y))
        return bench, board

    @classmethod
    def detect_combat(cls, image_path: Optional[str]) -> bool:
        """Combat sends our green HP bars to the enemy half (or shows the dark damage panel)."""
        if not image_path:
            return False
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return False
        w, h = img.size
        px = img.load()
        r, g, b = np.asarray(img).transpose(2, 0, 1)
        # The red 8/7 capacity watermark and PvE monsters appear during planning.
        green = g.astype(np.int16) - np.maximum(r,b)
        enemy = (r > 105) & (g < 48) & (b < 48)
        enemies = [(x,y) for x,y in cls._bar_centers(enemy, .014) if .27 < x < .74 and .13 < y < .58]
        # The blue capacity digits and slash are visible during preparation
        # even when PvE enemies are already on their starting hexes.
        if enemies and all(y < .34 for _,y in enemies):
            area = np.s_[round(.23*h):round(.317*h),round(.4375*w):round(.59*w)]
            blue = (r[area]<90) & (g[area]>95) & (g[area]<195) & (b[area]>215)
            if all(part.size and part.mean() > .09 for part in np.array_split(blue,3,axis=1)):
                return False
        # Moving spell effects can resemble multiple green bench bars.
        if any(abs(x-u) > .045 or abs(y-v) > .04 for x,y in enemies for u,v in enemies):
            return True
        if sum(y > .62 for _,y in cls._bar_centers((g > 138) & (green > 54), .022)) >= 2:
            return False
        if enemies:
            return True
        top_green = 0
        for y in range(int(h * 0.10), int(h * 0.20), 2):
            for x in range(int(w * 0.22), int(w * 0.78), 2):
                r, g, b = px[x, y]
                if g > 180 and r < 120 and b < 120 and g - r > 90:
                    top_green += 1
        if top_green > 10:
            return True
        # Combat also paints bright orange/yellow spell effects across the board.
        orange = total = 0
        for y in range(int(h * 0.15), int(h * 0.72), 3):
            for x in range(int(w * 0.22), int(w * 0.78), 3):
                r, g, b = px[x, y]
                total += 1
                if r > 200 and g > 90 and b < 100 and r - b > 120:
                    orange += 1
        if total and orange > total * 0.01:
            return True
        s = n = 0
        for y in range(int(h * 0.27), int(h * 0.55), 4):
            for x in range(int(w * 0.92), int(w * 0.99), 4):
                r, g, b = px[x, y]
                s += (r + g + b) / 3.0
                n += 1
        return n > 0 and (s / n) < 85

    @classmethod
    def bench_slots(cls, image_path: Optional[str]) -> List[Tuple[float, float]]:
        """Occupied bench slot centers (fixed 9-slot row); empty slots are not draggable."""
        bench, _ = cls.detect_units(image_path)
        out = []
        for i in range(9):
            sx = 0.219 + i * 0.0625
            ys = [y for x, y in bench if cls._slot_idx(x) == i]
            if ys:
                out.append((sx, 0.715))  # unit body centre; the HP bar above it is not draggable
        return out

    @classmethod
    def detect_grey_orbs(cls, image_path: Optional[str]) -> List[Tuple[float, float]]:
        """Pale translucent "?" loot orbs (low-saturation white rim/sparkle, ~35px bubbles)."""
        if not image_path:
            return []
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return []
        w, h = img.size
        # A white highlight alone can be hair or a spell. Require a pale
        # circular rim around the highlight, scaled to the client height.
        rgb = np.asarray(img)
        scale = h / 1112
        step = max(1, round(3 * scale))
        yy, xx = np.mgrid[int(.16*h):int(.655*h):step, int(.28*w):int(.74*w):step]
        sample = rgb[yy, xx]
        bright = (sample.min(axis=2) > 150) & (np.ptp(sample, axis=2) < 60)
        cy, cx = yy[bright], xx[bright]
        if not len(cx) or len(cx) > 2000:
            return []
        angles = np.arange(32)*np.pi/16
        radii = np.arange(16, 24, 2)[:, None] * scale
        dy = np.rint(radii*np.sin(angles)).astype(int)
        dx = np.rint(radii*np.cos(angles)).astype(int)
        out = []
        for shift_x, shift_y in ((0,0),(0,6),(0,-6),(6,0),(-6,0)):
            x, y = cx+round(shift_x*scale), cy+round(shift_y*scale)
            rim = rgb[y[:,None,None]+dy, x[:,None,None]+dx]
            pale = (rim.mean(axis=3) > 115) & (np.ptp(rim,axis=3) < 40)
            scores = pale.any(axis=1).mean(axis=1)
            out.extend((scores[i], float(x[i]/w), float(y[i]/h))
                       for i in np.flatnonzero(scores >= .78))
        unique = []
        for _, x, y in sorted(out, reverse=True):
            if all(abs(x-u) > .025 or abs(y-v) > .045 for u,v in unique):
                unique.append((x,y))
        return unique

    @classmethod
    def safe_treasure_orbs(cls, image_path: Optional[str], gold=None) -> List[Tuple[float, float]]:
        """Loot outside unit bodies, with gold orbs first."""
        if gold is None:
            gold = cls.detect_gold_orbs(image_path)
        bench, board = cls.detect_units(image_path)
        units = bench + board
        # Loot can land below the back row. Avoid bodies, including the bench.
        pts = [
            (x, y) for x, y in cls.detect_treasure_orbs(image_path)
            if y < 0.655
        ] + [(x, y) for x, y in cls.detect_grey_orbs(image_path) if .28 < x < .72 and .19 < y < .655]
        merged: List[Tuple[float, float]] = []
        for x, y in gold + sorted(pts, key=lambda p: -p[1]):
            if all(abs(x - mx) > 0.025 or abs(y - my) > 0.025 for mx, my in merged):
                merged.append((x, y))
        return [
            (x, y) for x, y in merged
            if all(abs(x - ux) > .024 or not (-.012 < y - uy < .085) for ux, uy in units)
        ]

    @classmethod
    def detect_item_slots(cls, image_path: Optional[str]) -> List[float]:
        """Mobile inventory has ten square sockets left of the trait icons."""
        if not image_path:
            return []
        try:
            with Image.open(image_path) as img:
                rgb = np.asarray(img.convert("RGB"))
        except OSError:
            return []
        h, w = rgb.shape[:2]
        sockets = []
        for i in range(10):
            # The macOS title bar stays fixed in pixels when the client resizes.
            scale = min(1., (1112/1920) * w / h) if .579 <= h/w <= .61 else 1.
            y = round(.9985 - (1 - (.284 + .0485 * i))*scale, 4) if scale < .998 else round(.284 + .0485 * i, 4)
            icon = rgb[int((y-.013)*h):int((y+.013)*h), int(.010*w):int(.024*w)]
            if icon.size and icon.mean() > 18 and icon.std() > 12:
                sockets.append(y)
        return sockets

    @staticmethod
    def _item_features(image_path, slots):
        if not image_path or not slots:
            return {}
        with Image.open(image_path) as image:
            w, h = image.size
            rgb = image.convert("RGB")
        return {y: np.asarray(rgb.crop((round(.009*w), round((y-.014)*h),
                                        round(.025*w), round((y+.014)*h))).resize((6,6)), dtype=float)
                for y in slots}

    def _read_inventory(self, path, slots):
        # The client compacts all item icons upwards after a drag. Coordinates
        # alone cannot identify an item, even if the old slot remains filled.
        signatures = self._item_features(path, slots)
        reference = load_json(DATA_DIR / "component_features.json", {}) or {}
        labels = {}
        for y, feature in signatures.items():
            if y in self._icons and np.abs(self._icons[y]-feature).mean() >= 7:
                self._hovered.discard(y)
            scores = sorted((float(np.abs(feature-np.asarray(ref)).mean()), name)
                            for name, ref in reference.items())
            if scores and scores[0][0] < 17 and (len(scores)==1 or scores[1][0]-scores[0][0]>8):
                labels[round(y,3)] = scores[0][1]
            elif round(y,3) in self._slot_items:
                old = self._icons.get(y)
                if old is not None and np.abs(old-feature).mean() < 7:
                    labels[round(y,3)] = self._slot_items[round(y,3)]
        self._icons = signatures
        self._slot_items = labels

    @staticmethod
    def _find_button(full_lines: List[Dict[str, Any]], labels: Tuple[str, ...] | set) -> Optional[Tuple[float, float, str, str]]:
        for ln in full_lines:
            raw = str(ln.get("text", "")).strip()
            norm = re.sub(r"[^a-z0-9\s]", " ", strip_accents(raw))
            norm = " ".join(norm.split())
            if not norm:
                continue
            for label in labels:
                # Single-word labels ("chơi") must equal the whole line ("CHƠI QUÁ 180" is not a button);
                # multi-word labels need whole-word boundaries ("tìm trận" != "tìm trang bị").
                matched = norm == label or (
                    " " in label and re.search(rf"(?:^|\s){re.escape(label)}(?:\s|$)", norm)
                )
                # Skip long sentence lines (e.g. "Bạn đã từ chối kiểm tra sẵn sàng..."), buttons are short.
                if matched and len(norm.split()) <= len(label.split()) + 3:
                    box = ln.get("box") or []
                    if len(box) == 4:
                        return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0, label, raw
        return None

    @staticmethod
    def _slot_idx(bx: float) -> int:
        return max(0, min(8, round((bx - 0.219) / 0.0625)))

    @staticmethod
    def _role_for(name: str, comp: Dict[str, Any]) -> str:
        """'front' for tanks, 'back' for carries/utility (from comp lists, then BIS data)."""
        n = strip_accents(name or "")
        if not n:
            return ""
        if n in {strip_accents(u) for u in (comp.get("front") or [])}:
            return "front"
        if n == strip_accents(comp.get("carry", "")):
            return "back"
        if n in {strip_accents(u) for u in (comp.get("alt_carries") or [])}:
            return "back"
        for ch, entry in load_champion_bis().items():
            if strip_accents(ch) == n:
                return "front" if entry.get("role") == "front" else "back"
        return ""

    @staticmethod
    def _item_key(title):
        return item_key(title)

    def _defer_item(self, holder, item):
        # A failed drag may move the inventory or unit. Coordinates are not identity.
        self._deferred_items.add((holder, self._item_key(item)))
        self.log.appendleft(f"Chưa xác nhận {item} cho {holder}, hoãn đến vòng sau")

    def _expire_craft(self, now):
        if self._craft and now - self._craft["time"] > 5:
            self._defer_item(self._craft["holder"], self._craft["item"])
            self._craft = None

    def _confirm_item(self, slots, now):
        if not self._equip_check:
            return
        holder, item, before, started = self._equip_check
        if now-started > 5:
            self._defer_item(holder, item)
            self._equip_check = None
            return
        if len(slots) == before-1:
            self._equipped.setdefault(holder, set()).add(self._item_key(item))
            self.log.appendleft(f"Kho giảm một món sau khi lắp {item} cho {holder}")
            self._equip_check = None

    def _equip_plan(
        self, item_name: str, comp: Dict[str, Any], board_units: List[Tuple[float, float]]
    ) -> Optional[Tuple[str, Tuple[float, float]]]:
        """Require a matching item and a visible health bar near the tracked hex."""
        norm = self._item_key(item_name)
        emblem = emblem_name(item_name)
        usable = set(map(trait_key, comp.get("traits", []))) | set(comp.get("visible_traits", ()))
        if emblem and trait_key(emblem) not in usable:
            return None
        matches = []
        for (x, y), name in self._board_names.items():
            if comp.get("units") and name not in comp["units"]:
                continue
            used = self._equipped.get(name, set())
            if norm in used or len(used)>=3:
                continue
            core = comp.get("core_items", {}).get(name, [])
            entry = load_champion_bis().get(name, {})
            direct = norm in map(strip_accents, core)
            bis = norm in map(strip_accents, entry.get("items", []) + entry.get("items_vi", []))
            if emblem:
                count = holder_count(emblem, name)
                if name not in comp.get("units", []) or not (direct or bis or count):
                    continue
                if name == comp.get("carry") and not (direct or bis):
                    continue
                # Spread spare emblems before filling a single unit's last slot.
                bis = (3 - len(used), count or int(bis))
            tank = (name in comp.get("front", []) and name != comp.get("carry")
                    and name not in comp.get("alt_carries", []) and y < .49)
            defensive = norm in {"warmog's armor","evenshroud","sunfire cape","dragon's claw",
                                  "bramble vest","gargoyle stoneplate","spirit visage"}
            if not direct and not bis and not (tank and defensive):
                continue
            bars = [(bx, by) for bx, by in board_units
                    if abs(bx - x) < .036 and abs(by + .045 - y) < .04]
            if len(bars) == 1:
                bx, by = bars[0]
                matches.append((direct, bis, name == comp.get("carry"), name, (bx, by + .045)))
        return max(matches)[-2:] if matches else None

    def _spare_holder(self, title, comp, bars):
        # Completed gear can be used outside a three-item recommendation. Never
        # spend two loose components on an off-team fallback.
        if emblem_name(title):
            return None
        item = self._item_key(title)
        choices = []
        for (x,y),name in self._board_names.items():
            if comp.get("units") and name not in comp["units"]:
                continue
            used = self._equipped.get(name,set())
            if item in used or len(used)>=3:
                continue
            unit = re.sub("[^a-z]","",name.lower())
            weight = next((w for en,w in self._alternatives.get(unit,{}).items()
                           if strip_accents(en)==item),0)
            if item in self._artifacts:
                if name not in comp.get("units", []):
                    continue
                weight = self._artifacts[item].get(unit, 0)
            nearby = [(bx,by+.045) for bx,by in bars if abs(x-bx)<.03 and abs(y-by-.045)<.04]
            if weight and len(nearby) == 1:
                choices.append((weight,name,nearby[0]))
        return max(choices)[1:] if choices else None

    def _emergency_holder(self, item, bars, comp, minimum=.35):
        # A spare recipe must have observed builds on a visible team member.
        choices = []
        for (x,y), name in self._board_names.items():
            if name not in comp.get("units", []):
                continue
            used = self._equipped.get(name, set())
            weight = self._alternatives.get(re.sub("[^a-z]", "", name.lower()), {}).get(item, 0)
            if item == "Thief's Gloves" and (used or name == comp.get("carry")):
                continue
            if weight < .015 and (name != comp.get("carry") or len(used) != 2):
                continue
            if (minimum == .015 and name != comp.get("carry") and weight < .35
                    and not comp.get("is_locked") and comp.get("fit_level") != "strong"):
                continue
            if weight < minimum or len(used) >= 3 or item_key(item) in used:
                continue
            nearby = [(bx,by+.045) for bx,by in bars if abs(bx-x)<.03 and abs(by+.045-y)<.035]
            if len(nearby) == 1:
                choices.append((weight,name,nearby[0]))
        return max(choices)[1:] if choices else None

    def _next_item(self, known, comp, bars, slots, now, emergency=False):
        # A second drag requires the first icon to disappear and the same holder to remain.
        self._expire_craft(now)
        if self._craft:
            c = self._craft
            if len(slots) != c["before"] - 1:
                return None
            plan = (self._emergency_holder(c["item"], bars, comp, c.get("minimum", .35)) if c.get("emergency")
                    else self._equip_plan(c["item"], comp, bars))
            if plan and plan[0] == c["holder"] and any(
                name == c["part"] for y, name in known
            ):
                y = next(y for y,name in known if name == c["part"])
                return y, c["part"], plan, None
            return None
        aliases = {strip_accents(v): row["en"] for row in COMPONENTS for v in row.values()}
        parts = sum(strip_accents(title) in aliases for _,title in known)
        phase = self._stage_tup(comp.get("stage", ""))[0]
        surplus = phase >= 3 and parts >= 4 and (comp.get("is_locked") or comp.get("fit_level") == "strong")
        minimum = .004 if emergency and comp.get("is_locked") else (.015 if surplus else .35)
        if emergency and phase >= 3 and comp.get("carry") in self._board_names.values():
            minimum = min(minimum, .015)
        choices = []
        def item_order(pair):
            trait = emblem_name(pair[1])
            if not trait:
                return (1, 0, 0)
            eligible = sum(bool(holder_count(trait,h)) for h in self._board_names.values()
                           if h in comp.get("units", []) and len(self._equipped.get(h,())) < 3)
            return (0, trait_key(trait) not in comp.get("visible_traits", ()), eligible)
        known = sorted(known, key=item_order)
        for i, (y, title) in enumerate(known):
            part = aliases.get(strip_accents(title))
            if not part:
                plan = self._equip_plan(title, comp, bars) or self._spare_holder(title,comp,bars)
                if plan and (plan[0], self._item_key(title)) not in self._deferred_items:
                    return y, title, plan, None
                continue
            for other, title2 in known[i+1:]:
                part2 = aliases.get(strip_accents(title2))
                recipe = RECIPES.get((part, part2)) or RECIPES.get((part2, part))
                if not recipe:
                    continue
                item = recipe[0]
                plan = self._equip_plan(item, comp, bars)
                fallback = not plan and (emergency or surplus)
                if fallback:
                    plan = self._emergency_holder(item, bars, comp, minimum)
                # An unconfirmed drag may have left a component on this unit.
                # A different recipe could combine with it unintentionally.
                if plan and not any(h == plan[0] for h, _ in self._deferred_items):
                    pending = dict(before=len(slots), part=title2, item=item, holder=plan[0], time=now,
                                   emergency=fallback, minimum=minimum)
                    popularity = self._alternatives.get(re.sub("[^a-z]", "", plan[0].lower()), {}).get(item, 0)
                    score = (not fallback, item in comp.get("core_items", {}).get(plan[0], []),
                             popularity if fallback else 0, plan[0] == comp.get("carry"))
                    choices.append((score, (y, title, plan, pending)))
        return max(choices, key=lambda x: x[0])[1] if choices else None

    @staticmethod
    def _tooltip_title(full_lines: List[Dict[str, Any]]) -> str:
        """Item tooltip title line (appears at y~0.60-0.67 when hovering a held item icon)."""
        cands: List[Tuple[float, str]] = []
        valid = {strip_accents(v) for row in COMPONENTS for v in row.values()}
        valid.update(ARTIFACT_NAMES)
        valid.update(strip_accents(v) for pair in RECIPES.values() for v in pair)
        valid.update(strip_accents(v) for entry in load_champion_bis().values()
                     for v in entry.get("items", []) + entry.get("items_vi", []))
        for ln in full_lines:
            box = ln.get("box") or []
            if len(box) != 4:
                continue
            cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
            raw = str(ln.get("text", "")).strip()
            if not (0.04 <= cx <= 0.24 and 0.14 <= cy <= 0.79):
                continue
            norm = strip_accents(raw).lower()
            # Item names are short (<~5 words); skip description / champion passive sentences and UI noise.
            if len(raw) < 3 or len(raw) > 28 or ":" in raw or len(raw.split()) > 5:
                continue
            if any(k in norm for k in ("hang du bi", "mua xp", "doi lai", "cap ", "noi tai", "kich hoat", "hoi ", "sat thuong", "muc tieu", "giao tranh")):
                continue
            if norm in valid or emblem_name(raw):
                cands.append((cy, raw))
        if not cands:
            return ""
        cands.sort()
        return cands[0][1]

    @staticmethod
    def _stage_tup(stage: str) -> Tuple[int, int]:
        m = re.match(r"(\d+)-(\d+)", stage or "")
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    def _confirm_augment(self, state, now):
        if not self._pending_augment:
            return
        stage, card, clicked = self._pending_augment
        if stage != state.stage or now - clicked > 12:
            self._pending_augment = None
        elif state.screen_mode == "planning_or_combat" and now - clicked >= .5:
            self.selected_augments[stage] = card
            self._identity_saved_at = 0
            self._pending_augment = None

    def _sync_identity(self, state: Any, now_ts: float) -> None:
        """Persist bench/board/slot item maps so a server restart mid-game keeps champion names."""
        if not self._identity_loaded:
            self._identity_loaded = True
            try:
                data = json.loads(self._identity_path.read_text(encoding="utf-8"))
                if self._stage_tup(state.stage) >= self._stage_tup(str(data.get("stage", ""))):
                    self._bench_names = {int(k): v for k, v in (data.get("bench") or {}).items()}
                    self._board_names = {
                        (float(k.split(",")[0]), float(k.split(",")[1])): v
                        for k, v in (data.get("board") or {}).items()
                    }
                    for pos in reversed(list(self._board_names)):
                        if any(abs(pos[0]-x)<.025 and abs(pos[1]-y)<.035
                               for x,y in self._board_names if (x,y)!=pos):
                            self._board_names.pop(pos)
                    self._equipped = {n:set(items) for n,items in data.get("equipped",{}).items()}
                    self.selected_augments = dict(data.get("selected_augments") or {})
                    self._roles.update(data.get("roles") or {})
                    self._slot_items = {}  # re-identify after restart
                    if data.get("stage"):
                        self._last_stage = str(data["stage"])
            except Exception:
                pass
            self._last_stage = state.stage
        if now_ts - self._identity_saved_at > 2.0 and state.screen_mode == "planning_or_combat":
            self._identity_saved_at = now_ts
            try:
                self._identity_path.write_text(json.dumps({
                    "stage": state.stage,
                    "roles": self._roles,
                    "selected_augments": self.selected_augments,
                    "equipped": {n:sorted(items) for n,items in self._equipped.items()},
                    "bench": {str(k): v for k, v in self._bench_names.items()},
                    "board": {f"{k[0]},{k[1]}": v for k, v in self._board_names.items()},
                    "slots": {str(k): v for k, v in self._slot_items.items()},
                }, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    @staticmethod
    def _panel_info(lines):
        # The client moves the whole panel vertically to avoid the player portrait.
        rows = [(l["box"][1], l["text"].strip()) for l in lines
                if len(l.get("box", [])) == 4 and l["box"][0] >= .87 and l.get("text")]
        for y, text in rows:
            if .32 < y < .62 and (re.fullmatch(r"[\d.,]+\s*/\s*[\d.,]+", text) or re.fullmatch(r"\d{1,4}\s+\d{3,4}", text)):
                for ny, label in rows:
                    if .011 < y-ny < .031:
                        name = mapper.match_champion_strict(label)
                        if name and strip_accents(label) == strip_accents(name):
                            return name, y - .369
        return "", 0.

    @staticmethod
    def _panel_name(lines):
        return AutoPlayer._panel_info(lines)[0]

    def observed_units(self):
        return self.tracked_board() + (list(self._bench_names.values()) if self.enabled else [])

    def _right_click(self, window_id, xy):
        x, y = xy
        return self._run_input(["click", "--button", "right", "--window-id", str(window_id),
                                "--nx", f"{x:.4f}", "--ny", f"{y:.4f}"])

    @staticmethod
    def _bench_xy(idx):
        return (.215 + idx * .0625, .718)

    def _check_slot(self, wid, kind, idx, **details):
        xy = details["pos"] if kind in ("out", "verify") else self._bench_xy(idx)
        ok, err = self._right_click(wid, xy)
        if ok:
            self._slot_check = dict(kind=kind, idx=idx, xy=xy, **details)
        label = {"sell":"kiểm tra bán", "read":"đọc tướng", "out":"kiểm tra tướng trên sân",
                 "in":"kiểm tra tướng thay", "verify":"xác nhận đổi"}[kind]
        return self._record(f"{label.capitalize()} ô {idx+1}", ok, err)

    def _check_package(self, wid, lines, path, occupied, now):
        if self._package_pending is not None:
            idx, started = self._package_pending
            self._package_pending = None
            if (now - started > 4 or idx in occupied or self._panel_name(lines)
                    or not package_icon(path, idx) or not package_tooltip(lines, idx)):
                return self._record(f"Không xác minh được gói đồ ô {idx+1}, giữ nguyên", False)
            ok, err = self._drag_slot(wid, idx, (.5,.92))
            return self._record(f"Thử mở gói trang bị ô {idx+1}", ok, err)
        if self._panel_name(lines) or any(package_tooltip(lines, i) for i in range(9)):
            return None
        for idx in reversed(range(9)):
            if idx in occupied or idx in self._package_checks or not package_icon(path, idx):
                continue
            self._package_checks.add(idx)
            ok, err = self._right_click(wid, self._bench_xy(idx))
            if ok:
                self._package_pending = idx, now
            return self._record(f"Kiểm tra gói trang bị ô {idx+1}", ok, err)
        return None

    def _manage_roster(self, wid, state, extras, lines, path, occupied, combat, urgent, now):
        stage = state.stage
        phase = self._stage_tup(stage)[0]
        comp = (extras.get("top_comps") or [{}])[0]
        copies = (extras.get("tracker") or {}).get("owned", {})
        costs = load_json(DATA_DIR / "champion_costs.json", {}) or {}
        locked = bool(comp.get("is_locked") and comp.get("units") and state.locked_comp == comp.get("name"))
        if comp.get("is_locked") and not locked:
            comp = dict(comp, is_locked=False)
        if self._sold:
            i, name, gold, started = self._sold
            if not combat and i not in occupied and (occupied or len(self._seen_slots)<=1) and state.gold > gold:
                self._sold = None
                self._bench_names.pop(i, None)
                self._bench_full_stage = ""
                self._released.append(name)
                self.log.appendleft(f"Đã dọn ô {i+1}: {name} (+{state.gold-gold}v)")
                return None
            if now - started < 3:
                return None
            self._sold = None
        check = self._slot_check
        if check:
            self._slot_check = None
            kind, i = check["kind"], check["idx"]
            name, offset = self._panel_info(lines)
            if name:
                for ln in lines:
                    box = ln.get("box",[])
                    if len(box)==4 and box[0]>.90 and .44<box[1]-offset<.49:
                        role = {"truoc":"front","sau":"back"}.get(strip_accents(ln.get("text","")))
                        if role:
                            self._roles[name] = role
                closed, err = self._right_click(wid, check["xy"])
                if not closed:
                    return self._record("Không đóng được bảng tướng", False, err)
            if kind == "verify":
                # Re-read the destination, never drag again to verify a swap.
                if not combat and not name and check.get("reads", 0) < 2:
                    check["reads"] = check.get("reads", 0) + 1
                    if check["reads"] == 1:
                        self._slot_check = check
                        return self._record("Chờ bảng tướng hiện tên", False)
                    return self._check_slot(wid, "verify", i, pos=check["pos"],
                                            incoming=check["incoming"], outgoing=check["outgoing"],
                                            reads=2)
                if name == check["incoming"] and not combat:
                    self._board_names[check["pos"]] = name
                    # The bench may have merged or moved. Inspect it independently.
                    self._examined.discard(i)
                    return self._record(f"Đã đổi {check['outgoing']} → {name}", True)
                self._board_names.pop(check["pos"], None)
                self._bench_names.pop(i, None)
                self._examined.discard(i)
                reason = "đang giao tranh" if combat else f"cần {check['incoming']}, đọc được {name or 'tên trống'}"
                return self._record("Chưa xác nhận đổi tướng", False, reason)
            if kind == "out":
                if (name != check["outgoing"] or combat or i not in occupied
                        or not bare_one_star(path, offset) or name == comp.get("carry")):
                    return None
                return self._check_slot(wid,"in",i,pos=check["pos"],incoming=check["incoming"],outgoing=name)
            if not name:
                if kind == "sell":
                    if check.get("reads",0) < 1:
                        check["reads"] = 1
                        self._slot_check = check
                        return self._record("Chờ đọc lại tên trước khi bán", False)
                    self._sale_skips.add(i)
                return None
            self._bench_names[i] = name
            if combat or i not in occupied:
                return None
            if kind == "in":
                if phase <= 2 and copies.get(name,0)>=3 and bare_one_star(path,offset):
                    return None
                if name != check["incoming"]:
                    return None
                dest = check["pos"]
                if not any(abs(x-dest[0])<.03 and abs(y+.045-dest[1])<.04 for x,y in self.detect_units(path)[1]):
                    return None
                ok, err = self._drag_slot(wid,i,dest)
                if ok:
                    self._swapped_stage = stage
                    self._board_names.pop(dest, None)
                    self._bench_names.pop(i, None)
                    self._examined.discard(i)
                    time.sleep(.35)
                    return self._check_slot(wid,"verify",i,pos=dest,incoming=name,outgoing=check["outgoing"])
                return self._record("Đổi tướng",ok,err)
            if kind == "sell":
                if (name != check["expected"] or not bare_one_star(path, offset) or name in comp.get("units",[])
                        or (not locked and (len(occupied)<8 or name in self._board_names.values()
                            or list(self._bench_names.values()).count(name)>1 or copies.get(name,0)>=2))):
                    self._sale_skips.add(i)
                    return None
                self._sell_budget[stage] = self._sell_budget.get(stage,0)+1
                ok, err = self._drag_slot(wid,i,(.50,.92))
                if ok:
                    self._clear_tooltip(wid)
                    self._sold = (i,name,state.gold,now)
                    self._avoid.add(name)
                return self._record(f"Thử bán {name} ô {i+1}",ok,err)
        if self._pending_place or self._pending_buys or self._craft or self._hover_pending or self._inspect:
            return None
        if not combat and occupied:
            self._seen_slots = occupied
        slots = self._seen_slots if combat else occupied
        if not slots:
            return None
        bench = {i:self._bench_names[i] for i in slots if i in self._bench_names}
        def clean_bench():
            if self._sell_budget.get(stage,0) >= (5 if locked else 2):
                return None
            available = {i:n for i,n in bench.items() if i not in self._sale_skips}
            candidate = sale_candidate(available,self._board_names,comp,costs,copies,
                                       {s.name for s in state.shop},set() if locked else self._avoid)
            if candidate:
                i, name = candidate
                return self._check_slot(wid,"sell",i,expected=name)
        carry_waiting = (phase >= 3 and comp.get("carry") in bench.values()
                         and comp.get("carry") not in self._board_names.values())
        if (not combat and (carry_waiting or not urgent or len(slots)==9) and phase>=2 and self._swapped_stage != stage and len(bench)
                and self._board_names and (
                    (carry_waiting and (self._place_blocked_stage == stage or getattr(self,"_check_carry_swap",False)
                                        or getattr(self,"review_details",{}).get("full_board")))
                    or sum(y>=.31 for _,y in self.detect_units(path)[1])>=int(state.max_board or state.level or 1))):
            roles = {n:self._roles.get(n) or self._role_for(n,comp) for n in bench.values()}
            candidate = upgrade(bench,self._board_names,comp,phase,roles,costs,copies,self._rejected)
            if candidate:
                i,pos,incoming,outgoing = candidate
                self._rejected.add(candidate[2:])
                return self._check_slot(wid,"out",i,pos=pos,incoming=incoming,outgoing=outgoing)
        blocked = self._bench_full_stage == stage
        surplus = locked and any(n not in comp["units"] for n in bench.values())
        if not combat and ((len(slots)>=8 and (len(slots)==9 or blocked or not urgent))
                           or (surplus and (len(slots)>=6 or not urgent))):
            move = clean_bench()
            if move:
                return move
        if not combat and blocked and len(slots)>=7:
            unknown = slots - set(bench) - self._examined
            if unknown:
                i = min(unknown)
                self._examined.add(i)
                return self._check_slot(wid,"read",i)
        if len(slots)<9 and urgent and not carry_waiting:
            return None
        if (combat and (extras.get("econ") or {}).get("action") == "level"):
            return None
        if len(slots)>=2 and ((combat and (state.hp or 100)>35) or len(slots)==9 or ((state.hp or 100)>35 and len(slots)>=6 and len(self._examined)<4 and not urgent)):
            for i in sorted(slots - set(bench) - self._examined):
                self._examined.add(i)
                return self._check_slot(wid,"read",i)
        return None

    def _dismiss_selection(self, wid, now):
        # ESC opens settings in the mobile client. Right-click empty ground
        # beyond the last playable hex and check the following scan instead.
        key = "dismiss_selection"
        if not self._ready(key, now, 2.0):
            return self._record("Chờ ảnh mới sau khi bỏ chọn", False)
        self.cooldowns[key] = now
        ok, err = self._right_click(wid, (.76, .55))
        return self._record("Thử bỏ chọn ở mép sân", ok, err)

    def _clear_tooltip(self, wid):
        self._run_input(["move", "--window-id", str(wid), "--nx", "0.76", "--ny", "0.78"])

    def _unstable_slots(self, occupied):
        # A tooltip over several bars is not evidence of a sale or a merge.
        if len(self._seen_slots - occupied) >= 2 and self._partial_slots != occupied:
            self._partial_slots = occupied
            return True
        self._partial_slots = None
        # Bench bars disappear during the portal animation before combat is detectable.
        if occupied or not self._bench_names:
            self._seen_slots = occupied
        return False

    def _recheck_carry(self, comp, bars, targets=None):
        carry = comp.get("carry")
        names = list(self._board_names.values())
        if not comp.get("is_locked") or carry in names or not self._equipped.get(carry):
            return None
        # A formation is a place to inspect, never evidence of identity.
        def close(a, b):
            return abs(a[0]-b[0]) < .026 and abs(a[1]-b[1]) < .035
        candidates = []
        preferred = planned_hexes(comp, targets or DEFAULT_BOARD_TARGETS).get(carry)
        if preferred:
            candidates.append(next((p for p in self._board_names if close(p,preferred)),tuple(preferred)))
        candidates.extend(pos for pos,name in sorted(self._board_names.items()) if names.count(name) > 1)
        for pos in candidates:
            if any(close(pos,p) for p in self._inspected):
                continue
            if sum(close(pos,(x,y+.045)) for x,y in bars) == 1:
                return pos
        return None

    def _refresh_board(self, bars):
        bars = [(x,y) for x,y in bars if .31 <= y <= .60]
        if not bars:
            return
        missing = {pos for pos in self._board_names
                   if not any(abs(x-pos[0])<.03 and abs(y+.045-pos[1])<.04 for x,y in bars)}
        for pos in missing & self._missing_hexes:
            self._board_names.pop(pos, None)
            self._inspected.discard(pos)
        self._missing_hexes = missing

    def _drag_slot(self, wid, idx, dest):
        x,y = self._bench_xy(idx)
        return self._run_input(["drag","--window-id",str(wid),"--x1",str(x),"--y1",str(y),
                                "--x2",str(dest[0]),"--y2",str(dest[1])])

    @staticmethod
    def _econ_snapshot(state, action):
        if action == "level":
            return state.level, state.xp
        return tuple((slot.slot, slot.name) for slot in state.shop)

    def _sent_econ(self, state, action, now):
        # An input event is only a request. Look for a visible change on a later scan.
        attempts = 1
        if self._pending_econ and self._pending_econ["action"] == action:
            attempts += self._pending_econ["attempts"]
        self._pending_econ = dict(action=action, gold=state.gold, attempts=attempts,
                                  before=self._econ_snapshot(state, action), sent=now)

    def _check_econ(self, state):
        pending = self._pending_econ
        if not pending or not state.gold_fresh:
            return
        action = pending["action"]
        current = self._econ_snapshot(state, action)
        if state.gold < pending["gold"] or (current and current != pending["before"]):
            self._pending_econ = None
            self.log.appendleft("Đã thấy thay đổi sau khi " + ("mua XP" if action == "level" else "roll"))

    def _spend(self, state, econ, full_lines, window_id, now_ts, image_path,
               in_combat, urgent, bench_full, critical, roll_limit):
        action = econ.get("action")
        if not (state.hp_fresh and state.gold_fresh):
            return None
        if action == "roll" and not state.shop_fresh:
            return None
        if action == "level" and not state.xp_fresh:
            return None
        pending = self._pending_econ
        if pending and action == pending["action"]:
            # Avoid repeated purchases on a frozen frame. One retry per unchanged state.
            if pending["attempts"] >= 2 or now_ts - pending["sent"] < 1.2:
                label = "mua XP" if action == "level" else "roll"
                return self._record(f"Chưa thấy thay đổi sau khi {label}, chờ cập nhật", False)
        xp_limit = 24 if critical else 16
        if action == "level" and self._xp_budget.get(state.stage, 0) < xp_limit:
            # Hover tips repeat "Mua XP" above the shop over a bench unit.
            shop_buttons = [ln for ln in full_lines if len(ln.get("box", [])) == 4
                            and ln["box"][1] >= .79 and ln["box"][0] < .26]
            btn = self._find_button(shop_buttons, XP_LABELS)
            key = f"econ:level:{state.stage}:{state.level}:{state.gold}"
            if self._ready(key, now_ts, 0.8):
                cost = econ.get("xp_cost") or 0
                buys = 1
                if cost and cost <= (state.gold or 0) and cost % 4 == 0:
                    buys = min(5 if critical else 3, cost // 4, (state.gold - int(econ.get("reserve", 0))) // 4,
                               xp_limit - self._xp_budget.get(state.stage, 0))
                if buys < 1:
                    return None
                if buys > 1 and btn and .13 < btn[0] < .25 and .81 < btn[1] < .93:
                    for index in range(buys):
                        result = self._click(window_id, btn[0], btn[1], "Mua XP", key, now_ts)
                        if not result["ok"]:
                            return result
                        if index == 0:
                            self._sent_econ(state, action, now_ts)
                        self._xp_budget[state.stage] = self._xp_budget.get(state.stage, 0) + 1
                        time.sleep(.12)
                    if image_path:
                        self._clear_tooltip(window_id)
                    return self._record(f"Bấm mua XP {buys} lần", True)
                if btn:
                    result = self._click(window_id, btn[0], btn[1], "Lên cấp (Mua XP)", key, now_ts)
                else:
                    result = self._key(window_id, "f", "Lên cấp (phím F)", key, now_ts)
                if result["ok"]:
                    self._sent_econ(state, action, now_ts)
                    self._xp_budget[state.stage] = self._xp_budget.get(state.stage, 0) + 1
                return result
        if action == "roll" and (econ.get("rolls") or 0) > 0 and self._roll_budget.get(state.stage, 0) < roll_limit:
            btn = self._find_button([l for l in full_lines if len(l.get("box",[]))==4 and l["box"][0]<.25 and l["box"][1]>.9], ROLL_LABELS)
            reserve = int(econ.get("reserve") or 0)
            budget_left = roll_limit - self._roll_budget.get(state.stage, 0)
            # One roll at a time: after each roll the next scan buys matching champions before rolling again.
            can_roll = int(state.gold or 0) - 2 >= reserve and (not in_combat or (critical and 0<len(self._seen_slots)+self._combat_reserved<9 and not self._pending_buys)) and not urgent and not bench_full and budget_left > 0
            key = f"econ:roll:{state.stage}:{state.gold}:{self._roll_budget.get(state.stage, 0)}"
            if can_roll and self._ready(key, now_ts, 0.3):
                self.cooldowns[key] = now_ts
                if btn:
                    ok, err = self._run_input([
                        "click", "--window-id", str(window_id),
                        "--nx", f"{btn[0]:.4f}", "--ny", f"{btn[1]:.4f}",
                    ])
                else:
                    ok, err = self._run_input(["key", "--window-id", str(window_id), "--key", "d"])
                if ok:
                    self._sent_econ(state, action, now_ts)
                    self._roll_budget[state.stage] = self._roll_budget.get(state.stage, 0) + 1
                    self._clear_tooltip(window_id)
                    time.sleep(.25 if critical else .75)  # let the new shop render before the next OCR scan
                elif not self._transient(err):
                    self.attempts[key] = self.attempts.get(key, 0) + 1
                return self._record(f"Roll (giữ {reserve}v)", ok, err)

    def step(
        self,
        state: Any,
        extras: Dict[str, Any],
        advice: Optional[Dict[str, Any]],
        augment_advice: Optional[Dict[str, Any]],
        full_lines: List[Dict[str, Any]],
        window_id: Optional[int],
        now: Optional[float] = None,
        image_path: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        self.field_frame = None
        self.review_details = {}
        self.planning_frame = False
        if not self.enabled or window_id is None:
            return None
        now_ts = time.time() if now is None else now
        rois = load_rois()
        mode = state.screen_mode
        joined = " ".join(strip_accents(str(ln.get("text", ""))) for ln in full_lines)
        if "chuan bi doi hinh" in joined or "sao chep" in joined and "doi moi" in joined:
            return None
        if "cai dat" in joined and any(t in joined for t in ("am thanh", "do hoa", "khoi phuc mac dinh")):
            # A user-opened settings panel must be left untouched.
            return None
        if state.stage != self._last_stage:
            from coach.round_learning import status
            self.rush = status().get("rush") is True
            self._pending_econ = None
            self._slot_check = self._sold = None
            # Stage OCR can lag behind an open augment panel. Keep the reset
            # history until that panel closes.
            if mode != "augment" or self._last_mode != "augment":
                self._augment_used.clear()
                self._augment_attempts.clear()
                self._augment_start = self._augment_wait = None
            self._deferred_items.clear()
            self._gear_turn = None
            self._package_checks.clear()
            self._package_pending = None
            self._examined.clear()
            self._rejected.clear()
            self._positioned.clear()
            self._merge_attempts.clear()
            self._sale_skips.clear()
            self._avoid.clear()
            self._inspected.clear()
            self._inspect = None
            self._orb_tries.clear()
            self._hover_index = 0
            self._hovered.clear()
            self._orb_target = None
            old_m = re.match(r"\d+-(\d+)", self._last_stage or "")
            new_m = re.match(r"\d+-(\d+)", state.stage or "")
            if old_m and new_m and (int(state.stage.split("-")[0]), int(new_m.group(1))) < (int(self._last_stage.split("-")[0]), int(old_m.group(1))):
                for budget in (self._orb_budget, self._buy_budget, self._xp_budget, self._roll_budget,
                               self._sell_budget, self._drag_budget):
                    budget.clear()
                self._craft = None
                self._place_blocked_stage = self._bench_full_stage = ""
                self._pending_buys = None
                self._seen_slots.clear()
                self._unread_icons.clear()
                self._equipped.clear()
                self.selected_augments.clear()
                self._pending_augment = None
                self._equip_check = None
                self._missing_hexes.clear()
                self._partial_slots = None
                self._swapped_stage = ""
                self._bench_names.clear()
                self._board_names.clear()
                self._item_queue.clear()
                self._pending_place = None
                self._hover_pending = None
                self._orb_target = None
                self._slot_items.clear()
            self._last_stage = state.stage
            self._identity_saved_at = 0.0
        self._confirm_augment(state, now_ts)
        # The final drag can land just as the planning timer expires.
        if mode == "planning_or_combat" and image_path and self._equip_check:
            self._confirm_item(self.detect_item_slots(image_path), now_ts)
        self._sync_identity(state, now_ts)
        if mode != self._last_mode:
            self._package_pending = None
            self._last_mode = mode
            self.attempts.clear()

        if (state.stage == "1-1" and mode in ("tutorial", "augment")
                and not any(t in joined for t in ("huong dan", "keo tuong", "tiep tuc", "chon loi", "nang cap"))):
            return None
        if mode == "augment" and augment_advice:
            pick = (augment_advice.get("plan") or {}).get("pick")
            if self._augment_start is None or now_ts-self._augment_start > 90:
                self._augment_used.clear()
                self._augment_attempts.clear()
                self._augment_wait = None
                self._augment_start = now_ts
            elapsed = now_ts-self._augment_start
            short_timer = any(len(l.get("box",[]))==4 and .54<l["box"][0]<.65 and l["box"][1]<.08
                              and str(l.get("text","")).strip().isdigit() and int(l["text"])<=8 for l in full_lines)
            if image_path and len(state.augments)<3 and elapsed<6 and not short_timer:
                return None
            if self._augment_wait and not short_timer:
                idx, old, started = self._augment_wait
                if now_ts-started < .95:
                    return None
                current = state.augments[idx].split(":",1)[0] if len(state.augments)==3 else ""
                if current and strip_accents(current) != strip_accents(old):
                    self._augment_used.add(idx)
                    self.log.appendleft(f"Đã đổi lõi ô {idx+1} · {old} → {current}")
                elif now_ts-started < 2.2:
                    return None
                else:
                    self.log.appendleft(f"Chưa xác nhận đổi lõi ô {idx+1}")
                self._augment_wait = None
            scores = augment_advice.get("instant_scores", [])
            if len(state.augments)==3 and pick and scores:
                skip = self._augment_used | {i for i,n in self._augment_attempts.items() if n >= 2}
                reset = reset_slot(image_path,scores,skip,now_ts-self._augment_start,full_lines)
                if reset:
                    idx,x,y = reset
                    result = self._click(window_id,x,y,f"Đổi lõi yếu ô {idx+1}",
                                         f"reset:{state.stage}:{idx}",now_ts)
                    if result["ok"]:
                        self._augment_attempts[idx] = self._augment_attempts.get(idx,0)+1
                        self._augment_wait = (idx,state.augments[idx].split(":",1)[0],now_ts)
                    return result
                # Give buttons and fresh card text time to render before committing.
                if image_path and not short_timer and elapsed<2 and not self._augment_used:
                    return None
            roi = rois.get(f"aug_{pick}") if pick else None
            key = f"aug:{state.stage}:{pick}:{hash(tuple(state.augments))}"
            if roi and self._ready(key, now_ts, 2.5):
                title = (state.augments[pick - 1].split(":", 1)[0] if pick <= len(state.augments) else "")
                reasons = augment_advice.get("instant_reasons") or []
                if pick <= len(reasons):
                    self.log.appendleft(f"Lõi ô {pick} · {reasons[pick-1]} · {len(self._augment_used)} lần đổi đã xác nhận")
                result = self._click(
                    window_id, roi["x"] + roi["w"] / 2, roi["y"] + roi["h"] / 2,
                    f"Chọn lõi #{pick} {title}", key, now_ts,
                )
                if result["ok"] and title:
                    self._pending_augment = (state.stage, state.augments[pick-1], now_ts)
                return result
            return None

        if mode == "item_anvil":
            ap = (extras.get("item_advice") or {}).get("anvil_pick") or {}
            pick = ap.get("pick")
            key = f"anvil:{state.stage}:{pick}:{hash(tuple(state.anvil_items))}"
            if pick and self._ready(key, now_ts, 2.5):
                if getattr(state, "anvil_panel", "") == "bottom":
                    idx = int(pick) - 1
                    if not 0 <= idx < len(state.anvil_centers):
                        return None
                    cx, cy = state.anvil_centers[idx], .875
                else:
                    roi = rois.get(f"aug_{pick}")
                    if not roi:
                        return None
                    cx, cy = roi["x"] + roi["w"] / 2, roi["y"] + roi["h"] / 2
                res = self._click(window_id, cx, cy, f"Chọn đồ #{pick} {ap.get('item', '')}", key, now_ts)
                return res
            return None

        if mode == "planning_or_combat":
            self._check_econ(state)
            fight_btn = self._find_button(full_lines, FIGHT_LABELS)
            cfg = load_json(CONFIG_PATH, {}) or {}

            critical = state.hp is not None and 0 < state.hp <= 35
            buy_limit = 99 if critical else 8
            roll_limit = 99 if critical else 14
            _units_cache = None
            def _get_units():
                nonlocal _units_cache
                if _units_cache is None:
                    _units_cache = self.detect_units(image_path)
                return _units_cache
            # 0. Buy all marked champions from the shop in one burst.
            banner = combat_banner(full_lines)
            in_combat = banner or self.detect_combat(image_path)
            # Monsters already show red HP in preparation. Bench HP bars vanish in combat.
            if (in_combat and self._stage_tup(state.stage)[1] == 7 and
                    self.bench_slots(image_path) and not banner):
                in_combat = False
            self.planning_frame = not in_combat
            if not in_combat:
                econ = extras.get("econ") or {}
                self.review_details.update(t=int(now_ts), reserve=econ.get("reserve"), busy=1)
                if state.xp_fresh and state.xp != "0/2":
                    self.review_details["xp"] = econ.get("xp_cost")
            if in_combat:
                self._hover_pending = None
                self._orb_target = None  # interrupted by combat: retry after the fight, don't blacklist
            if self._inspect:
                xy = self._inspect
                self._inspect = None
                name = self._panel_name(full_lines)
                if name and not in_combat:
                    _, offset = self._panel_info(full_lines)
                    for ln in full_lines:
                        box = ln.get("box", [])
                        if len(box)==4 and box[0]>.90 and .44<box[1]-offset<.49:
                            role = {"truoc":"front","sau":"back"}.get(strip_accents(ln.get("text","")))
                            if role:
                                self._roles[name] = role
                    self._board_names[xy] = name
                    ok, err = self._right_click(window_id, xy)
                    return self._record(f"Đọc tên trên sân: {name}", ok, err)
            # A panel left open after a stage change can hide HP indefinitely.
            # Let pending inspections read their panel before trying to dismiss it.
            if not state.hp_fresh and not self._slot_check and self._panel_name(full_lines):
                return self._dismiss_selection(window_id, now_ts)
            if self._hover_pending is not None and not in_combat:
                hp = self._hover_pending
                if now_ts - hp["t"] > 0.25:
                    title = self._tooltip_title(full_lines)
                    if title and hp["slot_y"] in self._icons:
                        self._slot_items[round(float(hp["slot_y"]), 3)] = title
                        self._hover_pending = None
                    elif now_ts - hp["t"] > 1.4:
                        if hp["slot_y"] in self._icons:
                            self._unread_icons[hp["slot_y"]] = self._icons[hp["slot_y"]]
                        self._hover_pending = None
                        self._clear_tooltip(window_id)
            # Never replay an old shop or scout coordinate to cancel a selected unit.
            if any("ban duoc" in strip_accents(str(line.get("text", ""))) and
                   len(line.get("box", [])) == 4 and line["box"][1] > .80 for line in full_lines):
                return self._dismiss_selection(window_id, now_ts)
            # Reconcile the last placement drag: bench slot emptied = unit landed on its target hex.
            check_carry_swap = False
            if self._pending_place and not in_combat:
                p = self._pending_place
                occ_idx = {self._slot_idx(x) for x, _ in self.bench_slots(image_path)}
                tx, ty = p["target"]
                landed = any(abs(x - tx) < .036 and abs(y + .045 - ty) < .04
                             for x, y in _get_units()[1])
                if landed and p["idx"] not in occ_idx and not in_combat:
                    self._bench_names.pop(p["idx"], None)
                    if p.get("name"):
                        self._board_names[(round(p["target"][0], 3), round(p["target"][1], 3))] = p["name"]
                    self.log.appendleft(f"Xác nhận ô sân có tướng {p.get('name') or '?'}")
                    self._pending_place = None
                elif now_ts - p["t"] > 2.5:
                    if p.get("name"):
                        self._bench_names[p["idx"]] = p["name"]
                        target_team = (extras.get("top_comps") or [{}])[0]
                        capacity = int(state.max_board or state.level or 0)
                        check_carry_swap = (p["name"] == target_team.get("carry") and p["idx"] in occ_idx
                                            and capacity > 1 and len(self._board_names) >= capacity-1)
                    self._pending_place = None
                else:
                    return self._record("Chờ xác nhận đưa tướng lên sân", False)

            bench_vis = self.bench_slots(image_path)
            occupied = {self._slot_idx(x) for x, _ in bench_vis}
            if image_path and not in_combat:
                if self._unstable_slots(occupied):
                    self._clear_tooltip(window_id)
                    self.planning_frame = False
                    return None
                if occupied:
                    self._refresh_board(_get_units()[1])
            urgent = state.shop_fresh and any(m.get("mark")=="buy" and m.get("affordable",True)
                         and m.get("name") not in self._avoid and m.get("label")!="GIỮ MÁU" for m in extras.get("shop_marks",[]))
            if not in_combat:
                econ = extras.get("econ") or {}
                details = self.review_details
                capacity = int(getattr(state, "max_board", None) or state.level or 0)
                full_label = capacity > 0 and any(
                    len(line.get("box", [])) == 4 and .38 < line["box"][0] < .57
                    and .15 < line["box"][1] < .3
                    and re.fullmatch(rf"{capacity}\s*/\s*{capacity}", str(line.get("text", "")).strip())
                    for line in full_lines)
                board_bars = [(x, y) for x, y in _get_units()[1] if y >= .31] if image_path else []
                self._check_carry_swap = check_carry_swap
                details.update(t=int(now_ts), slots=len(occupied), urgent=int(urgent),
                               reserve=econ.get("reserve"),
                               full_board=int(capacity > 0 and (
                                   full_label or len(board_bars) >= capacity or len(self._board_names) >= capacity
                               )),
                               busy=int(bool(self._pending_buys or self._pending_place or self._pending_econ
                                             or self._sold or self._slot_check or self._craft or self._equip_check
                                             or self._hover_pending or self._package_pending)))
                if state.xp_fresh and state.xp != "0/2":
                    details["xp"] = econ.get("xp_cost")
                if self._craft:
                    details.update(recipe=self._craft["item"], expired=int(now_ts-self._craft["time"] > 5),
                                   role=self._craft.get("role"))
                if image_path and board_bars and not (self._pending_place or self._sold or self._pending_buys):
                    from coach.field_sample import collect
                    self.field_frame = collect(board_bars,occupied,self._board_names,self._bench_names,
                                               None,{},self._equipped)
            comp0 = (extras.get("top_comps") or [{}])[0]
            self._expire_craft(now_ts)
            econ = extras.get("econ") or {}
            full_message = "hang du bi" in joined and "day" in joined
            full = full_message or len(occupied) >= 9 or self._bench_full_stage == state.stage
            carry = comp0.get("carry")
            carry_waiting = (not in_combat and carry and carry not in self._board_names.values()
                             and any(self._bench_names.get(i) == carry for i in occupied))
            inspect_gear = (not in_combat and image_path and not self._pending_place and not self._sold
                    and not self._slot_check and not self._pending_buys and not self._package_pending
                    and cfg.get("auto_equip", True) and self._drag_budget.get(state.stage, 0) < 12)
            if inspect_gear:
                item_slots = self.detect_item_slots(image_path)
                self._read_inventory(image_path, item_slots)
                if self.field_frame is not None:
                    self.field_frame["loose"] = [self._slot_items.get(round(y,3)) for y in item_slots]
            # Keep the economy plan and reserve. Give gear one opportunity after
            # every three rolls, never a permanent veto when the inventory is full.
            pressure = (state.hp_fresh and state.gold_fresh and
                        (critical or (not in_combat and state.gold >= 60 and self._stage_tup(state.stage)[0] >= 3)))
            rolls = self._roll_budget.get(state.stage, 0)
            gear_turn = (not in_combat and rolls > 0 and rolls % 3 == 0
                         and self._gear_turn != rolls and not self._pending_econ)
            # Once the retry is exhausted, leave other actions available while
            # _spend still blocks further clicks until the screen changes.
            waiting_for_change = (self._pending_econ and self._pending_econ["attempts"] >= 2
                                  and self._pending_econ["action"] == econ.get("action"))
            if (pressure and not waiting_for_change and not carry_waiting and not self._slot_check and not self._sold
                    and not self._pending_place and not self._pending_buys and not self._craft
                    and not self._hover_pending and not self._orb_target and not self._package_pending):
                rush_xp = econ.get("action") == "level" and (full or not urgent) and state.xp_fresh
                rush_roll = (econ.get("action") == "roll" and not urgent and not full
                             and (in_combat or self.review_details.get("full_board"))
                             and state.shop_fresh and bool(state.shop))
                if rush_roll and gear_turn:
                    self._gear_turn = rolls
                elif rush_xp or rush_roll:
                    move = self._spend(state, econ, full_lines, window_id, now_ts, image_path,
                                       in_combat, urgent, full, critical, roll_limit)
                    if move:
                        return move
            unknown = []
            choice = None
            if inspect_gear and (self._craft or not (pressure and urgent)):
                known = [
                    (y, self._slot_items[round(y, 3)]) for y in item_slots if round(y, 3) in self._slot_items
                ]
                unknown = [y for y in item_slots if round(y, 3) not in self._slot_items and y not in self._hovered]
                equip_team = dict(comp0, stage=state.stage, visible_traits={trait_key(t) for t,n in state.traits.items() if n > 0})
                bars = _get_units()[1]
                if known and occupied and not (self._craft or self._equip_check or self._hover_pending):
                    suspect = self._recheck_carry(equip_team, bars, cfg.get("board_hexes"))
                    if suspect:
                        if self._panel_name(full_lines):
                            return self._dismiss_selection(window_id, now_ts)
                        ok, err = self._right_click(window_id, suspect)
                        if ok:
                            self._inspect = suspect
                            self._inspected.add(suspect)
                            self._board_names.pop(suspect, None)
                        return self._record("Đọc lại ô chủ lực trước khi lắp đồ", ok, err)
                choice = self._next_item(known, equip_team, bars, item_slots, now_ts,
                                         emergency=critical and state.hp_fresh) if known or self._craft else None
                if choice and self._hover_pending is None and not self._equip_check:
                    slot_y, item_name, (holder, (ux, uy)), pending = choice
                    if pending:
                        role = ("carry" if holder == comp0.get("carry") else
                                "front" if holder in comp0.get("front", []) else "other")
                        pending["role"] = role
                        self.review_details.update(recipe=pending["item"], role=role)
                    key = f"equip:{state.stage}:{holder}:{self._item_key(item_name)}"
                    if self._ready(key, now_ts, 1.0):
                        self.cooldowns[key] = now_ts
                        self.attempts[key] = self.attempts.get(key, 0) + 1
                        ok, err = self._run_input([
                            "drag", "--window-id", str(window_id),
                            "--x1", f"{ITEM_X:.4f}", "--y1", f"{slot_y:.4f}",
                            "--x2", f"{ux:.4f}", "--y2", f"{uy:.4f}",
                        ])
                        if not ok and not self._transient(err):
                            self.attempts[key] = self.attempts.get(key, 0) + 1
                        self._drag_budget[state.stage] = self._drag_budget.get(state.stage, 0) + 1
                        if ok:
                            if not pending:
                                finished = self._craft["item"] if self._craft else item_name
                                self._equip_check = (holder, finished, len(item_slots), now_ts)
                            self._craft = pending
                            self._slot_items.pop(round(slot_y, 3), None)
                        return self._record(f"Thử lắp {item_name} → {holder}", ok, err)
            if self._craft and not in_combat:
                return self._record("Chờ xác nhận mảnh đầu", False)
            if full_message:
                self._bench_full_stage = state.stage
            if in_combat:
                self._package_pending = None
            elif (image_path and not self._slot_check and not self._sold and not self._pending_place
                  and not self._pending_buys and not self._craft and not self._hover_pending
                  and (self._package_pending or full_message or len(occupied) >= 7 or state.stage.endswith(("-7","-1")))):
                package = self._check_package(window_id, full_lines, image_path, occupied, now_ts)
                if package:
                    return package
            # A third copy can sometimes merge directly on a full bench.
            # If the client refuses, fall back to verified sales on the next scan.
            if (not in_combat and len(occupied)==9 and urgent and not self._slot_check
                    and not self._sold and not self._pending_buys and not self._pending_place and not self._craft):
                for mark in extras.get("shop_marks",[]):
                    name = mark.get("name")
                    roi = rois.get(f"shop_{mark.get('slot')}")
                    if (roi and mark.get("label")=="LÊN 2★" and mark.get("affordable")
                            and name not in self._merge_attempts and self.observed_units().count(name)==2):
                        move = self._click(window_id,roi["x"]+roi["w"]/2,roi["y"]+roi["h"]/2,
                                           f"Thử ghép 2★ khi đầy: {name}",f"merge:{name}",now_ts)
                        if move["ok"]:
                            self._merge_attempts.add(name)
                            self._clear_tooltip(window_id)
                        return move
            # Fill a confirmed vacancy before optional scans or another loot attempt.
            fill_now = (not in_combat and image_path and cfg.get("board_drag", True)
                        and capacity > 0 and not check_carry_swap and not self.review_details.get("full_board",1)
                        and any(i in self._bench_names for i in occupied)
                        and not (self._pending_buys or self._pending_place or self._craft or self._equip_check
                                 or self._slot_check or self._sold or self._hover_pending or self._package_pending)
                        and self._place_blocked_stage != state.stage and self._drag_budget.get(state.stage,0)<12
                        and not self._panel_name(full_lines))
            # Recover board identity after restart, auto-deployment or merges.
            if (not fill_now and (not critical or len(self._slot_items)>=4) and not in_combat and image_path
                    and not self._slot_check and not self._sold and not self._pending_buys
                    and not self._pending_place and not self._craft and not self._equip_check
                    and not self._hover_pending and len(self._inspected) < 8 and occupied
                    and not urgent and len(occupied) < 9
                    and ((extras.get("econ") or {}).get("action") != "level"
                         or len(self._inspected) < 2)):
                bars = _get_units()[1]
                for bx, by in sorted(bars, key=lambda b: b[1]):
                    if not (.31 <= by <= .59 and .27 <= bx <= .74):
                        continue
                    xy = (round(bx, 3), round(by+.049, 3))
                    if any(abs(xy[0]-x) < .026 and abs(xy[1]-y) < .035
                           for x,y in set(self._board_names) | self._inspected):
                        continue
                    ok, err = self._right_click(window_id, xy)
                    if ok:
                        self._inspect = xy
                        self._inspected.add(xy)
                    return self._record("Kiểm tra tướng trên sân", ok, err)

            if not fill_now and image_path and cfg.get("board_drag",True):
                checking = self._slot_check is not None
                move = self._manage_roster(window_id,state,extras,full_lines,image_path,occupied,in_combat,urgent,now_ts)
                if move or self._slot_check or self._sold:
                    return move
                if checking:
                    return self._record("Chờ ảnh mới sau khi kiểm tra ô", False)
            # Unit loot bounces when the bench is full. Make room first.
            crowded = len(bench_vis) >= 9 or self._bench_full_stage == state.stage
            loot_limit = 0 if urgent and len(occupied)<9 else (2 if crowded else 8)
            pve_loot = (state.stage.endswith(("-7", "-1")) or state.gold < 2) and not urgent
            if critical and pve_loot:
                loot_limit = min(loot_limit, 3)
            gold_orbs = self.detect_gold_orbs(image_path) if image_path and not in_combat and not self._craft else []
            if gold_orbs:
                loot_limit = max(loot_limit, 2)
            if not fill_now and (not critical or pve_loot or gold_orbs or self._orb_target) and not in_combat and not self._craft and (self._orb_target or self._orb_budget.get(state.stage, 0) < loot_limit):
                points = self.safe_treasure_orbs(image_path, gold_orbs) if image_path else self.safe_treasure_orbs(image_path)
                if critical and not pve_loot:
                    points = [p for p in points if p in gold_orbs]
                if crowded:
                    # A full bench rejects champion drops. Prefer blue loot
                    # and leave time for XP, equipment and unit placement.
                    blue = self.detect_treasure_orbs(image_path)
                    points = [p for p in points if p in blue or p in gold_orbs]
                target = self._orb_target
                if target:
                    x, y = target["xy"]
                    if any(abs(x-u) < .025 and abs(y-v) < .025 for u, v in points):
                        if now_ts - target["t"] < 2.5:
                            return None
                        self.log.appendleft(f"Báu vật vẫn còn ({x:.3f}, {y:.3f})")
                    elif target.get("misses", 0) < 1:
                        target["misses"] = 1
                        return None
                    else:
                        visible = gold_orbs + self.detect_treasure_orbs(image_path) + self.detect_grey_orbs(image_path)
                        if any(abs(x-u)<.025 and abs(y-v)<.025 for u,v in visible):
                            self.log.appendleft("Báu vật bị tướng che, chưa xác nhận nhặt")
                        else:
                            self.log.appendleft(f"Báu vật biến mất sau hai lần quét ({x:.3f}, {y:.3f})")
                    self._orb_target = None
                points.sort(key=lambda point: any(isinstance(k,tuple) and abs(k[0]-point[0])<.025
                                                 and abs(k[1]-point[1])<.025 for k in self._orb_tries))
                for x, y in points:
                    if self._orb_budget.get(state.stage, 0) >= loot_limit:
                        break
                    key = next((k for k in self._orb_tries if isinstance(k, tuple)
                                and abs(x-k[0]) < .025 and abs(y-k[1]) < .025), (x, y))
                    count = self._orb_tries.get(key, 0)
                    if count >= 2:
                        continue
                    # Right click moves the tactician. Left click can pick up a champion.
                    aim = (x, y - (.026 if y >= .62 else 0))
                    if count:
                        aim = (x + (.026 if x < .5 else -.026), y - .018)
                    ok, err = self._right_click(window_id, aim)
                    res = self._record(f"Thử nhặt báu vật ({x:.3f}, {y:.3f})", ok, err)
                    if res["ok"]:
                        self._orb_tries[key] = count + 1
                        self._orb_budget[state.stage] = self._orb_budget.get(state.stage, 0) + 1
                        self._orb_target = {"xy": (x, y), "t": now_ts, "key": key}
                    return res

            occupied = {self._slot_idx(x) for x, _ in bench_vis}
            if not in_combat:
                self._combat_reserved = 0
            elif critical and self._pending_buys:
                pending = self._pending_buys
                if (state.gold < pending.get("gold", 0) and state.shop
                        and not set(pending["names"]).intersection(s.name for s in state.shop)):
                    # Allow further rolls but reserve space until we can see the bench again.
                    self._combat_reserved += len(pending["names"])
                    self._pending_buys = None
            if self._pending_buys and not in_combat:
                pending = self._pending_buys
                added = sorted(occupied - pending["before"])
                if len(added) == len(pending["names"]) and pending["before"] <= occupied:
                    self._bench_names.update(zip(added, pending["names"]))
                    self._pending_buys = None
                elif now_ts - pending["time"] > 2.5:
                    # A merge, missed buy or auto-deployment makes slot assignment ambiguous.
                    self._pending_buys = None
                else:
                    return None
            if not in_combat and occupied:
                self._bench_names = {i: n for i, n in self._bench_names.items() if i in occupied}
            if len(occupied) >= 9 or full_message:
                self._bench_full_stage = state.stage
            elif not in_combat and 0 < len(occupied) < 9:
                self._bench_full_stage = ""
            bench_full = self._bench_full_stage == state.stage
            if bench_full:
                self._bench_full_stage = state.stage
            if joined.find("khong the dua ra nhieu tuong") >= 0 or "gioi han" in joined:
                self._place_blocked_stage = state.stage
            buy_targets = []
            target = (extras.get("top_comps") or [{}])[0]
            committed = (self._stage_tup(state.stage)[0] >= 3 and target.get("units")
                         and (target.get("is_locked") or target.get("fit_level") != "low"))
            combat_buy = in_combat and urgent and bool(self._seen_slots) and len(self._seen_slots)+self._combat_reserved<9
            if combat_buy:
                occupied = self._seen_slots
            if state.shop_fresh and not fill_now and (not in_combat or combat_buy) and not self._pending_buys and not self._craft and not self._pending_place and not bench_full and self._buy_budget.get(state.stage, 0) < buy_limit:
                for m in sorted(extras.get("shop_marks", []), key=lambda m: m.get("buy_order", 99)):
                    if m.get("name") in self._avoid:
                        continue
                    if (committed or combat_buy or len(occupied)>=6) and (m.get("mark")!="buy" or m.get("label")=="GIỮ MÁU"):
                        continue
                    if m.get("mark") not in ("buy", "flex", "pair") or not m.get("affordable", True):
                        continue
                    if bench_full or (m.get("mark") == "flex" and (
                        getattr(self, "_bench_full_stage", "") == state.stage or int(state.gold or 0) < 10
                    )):
                        continue
                    roi = rois.get(f"shop_{m.get('slot')}")
                    key = f"buy:{state.stage}:{m.get('slot')}:{m.get('name')}"
                    if roi and self._ready(key, now_ts, 0.8):
                        buy_targets.append((m, roi, key))
            if buy_targets:
                bought = []
                for m, roi, key in buy_targets[:min(9-len(occupied)-self._combat_reserved, buy_limit-self._buy_budget.get(state.stage,0), 5)]:
                    if len(occupied)+len(bought)>=6 and (m["mark"]!="buy" or m.get("label")=="GIỮ MÁU"):
                        continue
                    res = self._click(
                        window_id, roi["x"] + roi["w"] / 2, roi["y"] + roi["h"] / 2,
                        f"Thử mua {m.get('name')}", key, now_ts,
                    )
                    if not res["ok"]:
                        return res
                    bought.append(str(m.get("name")))
                    time.sleep(0.10)
                if image_path:
                    self._clear_tooltip(window_id)
                if bought:
                    self._pending_buys = {"time": now_ts, "names": bought, "before": occupied, "gold": state.gold}
                self._buy_budget[state.stage] = self._buy_budget.get(state.stage, 0) + len(bought)
                return self._record("Đã bấm mua: " + ", ".join(bought), True)

            comp0 = (extras.get("top_comps") or [{}])[0]

            # 2. Put bench units onto the board: tanks front row (y~0.405), carries back row (y~0.61).
            board_limited = getattr(self, "_place_blocked_stage", "") == state.stage
            if (not in_combat and not self._pending_place and not self._craft and cfg.get("board_drag", True)
                    and self._drag_budget.get(state.stage, 0) < 12 and not board_limited):
                board_units = [(x,y) for x,y in _get_units()[1] if y >= .31]
                bench_units = self.bench_slots(image_path)
                capacity = int(getattr(state, "max_board", None) or state.level or 0)
                full_label = any(
                    len(line.get("box", [])) == 4 and .38 < line["box"][0] < .57
                    and .15 < line["box"][1] < .3
                    and re.fullmatch(rf"{capacity}\s*/\s*{capacity}", str(line.get("text", "")).strip())
                    for line in full_lines)
                self.review_details["full_board"] = int(full_label or len(board_units) >= capacity)
                if full_label or len(board_units) >= capacity or len(self._board_names) >= capacity:
                    bench_units = []
                elif not bench_units:
                    # bench units sometimes lack a visible HP bar: only drag slots we know hold a bought unit
                    bench_units = [(0.219 + i * 0.0625, 0.715) for i in sorted(self._bench_names)]
                targets = cfg.get("board_hexes") or DEFAULT_BOARD_TARGETS
                free_targets = [
                    (tx, ty) for tx, ty in targets
                    if all(abs(tx - x) > .035 or abs(ty - y) > .05 for x,y in self._board_names)
                    and all(abs(tx - bx) > 0.035 or abs((ty - 0.045) - by) > 0.06 for bx, by in board_units)
                ]
                cells_override = None
                if cfg.get("solver_positioning"):
                    from coach.positioning import UnitSpec, choose_intent, solve_cells, threats_from_comp
                    unit_specs = [
                        UnitSpec(
                            name=u,
                            role="front" if u in comp0.get("front", []) else "back",
                            range=1 if u in comp0.get("front", []) else 4,
                            is_carry=(u == comp0.get("carry")),
                            is_main_tank=bool(comp0.get("front") and u == comp0["front"][0]),
                        )
                        for u in comp0.get("units", [])
                    ]
                    known_comps = extras.get("opponent_comps") or {}
                    opp_threats = [(prob, threats_from_comp(known_comps[name]))
                                   for name, prob in (extras.get("next_opponents") or [])
                                   if name in known_comps]
                    intent = choose_intent(opp_threats, comp0)
                    cells_override = solve_cells(unit_specs, intent, opp_threats, init_cells=comp0.get("cells"))
                formation = planned_hexes(comp0, targets, cells_override=cells_override)
                front_row = [t for t in free_targets if t[1] <= 0.43]
                back_row = [t for t in free_targets if t[1] >= 0.54]
                mid_row = [t for t in free_targets if 0.43 < t[1] < 0.54]
                front_count = sum(1 for _, by in board_units if by < 0.45)
                copies = (extras.get("tracker") or {}).get("owned", {})
                def placement_priority(point):
                    name = self._bench_names.get(self._slot_idx(point[0]), "")
                    role = self._roles.get(name) or self._role_for(name, comp0)
                    need = "front" if front_count < max(1, (state.level or 1) // 2) else "back"
                    upgraded = copies.get(name, 0) >= 3
                    core = name == comp0.get("carry") or name in comp0.get("front", [])
                    early = self._stage_tup(state.stage)[0] <= 2
                    selected = name in (extras.get("lineup") or {}).get(need, [])
                    if committed:
                        return (name in comp0["units"] and name not in self._board_names.values(),
                                name == comp0.get("carry") and name not in self._board_names.values(),
                                bool(name) and name not in self._board_names.values(),
                                core, role == need, upgraded, -point[0])
                    return (upgraded if early else core, role == need, selected, core if early else upgraded,
                            name in comp0.get("units", []), bool(name), -point[0])
                for bx, by in sorted(bench_units, key=placement_priority, reverse=True):
                    idx = self._slot_idx(bx)
                    name = self._bench_names.get(idx, "")
                    role = self._roles.get(name) or self._role_for(name, comp0) or ("front" if front_count < 2 else "back")
                    pref = (front_row + mid_row + back_row) if role == "front" else (back_row + mid_row + front_row)
                    preferred = formation.get(name)
                    if preferred in free_targets and name not in self._board_names.values():
                        pref = [preferred]
                    elif formation:
                        unreserved = [xy for xy in pref if xy not in formation.values()]
                        if unreserved and ((role == "front" and unreserved[0][1] <= .47)
                                           or (role == "back" and unreserved[0][1] >= .535)):
                            pref = unreserved
                    key = f"place:{state.stage}:{idx}"
                    if not self._ready(key, now_ts, 1.2) or not pref:
                        continue
                    self.cooldowns[key] = now_ts
                    tx, ty = pref[0]
                    if preferred == pref[0]:
                        role = "front" if ty <= .47 else "back"
                    ok, err = self._run_input([
                        "drag", "--window-id", str(window_id),
                        "--x1", f"{bx:.4f}", "--y1", f"{min(0.72, by + 0.005):.4f}",
                        "--x2", f"{tx:.4f}", "--y2", f"{ty:.4f}",
                    ])
                    if not ok and not self._transient(err):
                        self.attempts[key] = self.attempts.get(key, 0) + 1
                    self._drag_budget[state.stage] = self._drag_budget.get(state.stage, 0) + 1
                    if ok:
                        self._pending_place = {"idx": idx, "name": name, "target": (tx, ty), "t": now_ts}
                        tag = name or "?"
                        return self._record(f"Thử đưa {tag} → {'hàng trước' if role == 'front' else 'hàng sau'}", ok, err)
                    return self._record("Đưa tướng vào sân", ok, err)

                if (not urgent and occupied and capacity and len(board_units)==capacity
                        and len(self._positioned)<2 and not self._hover_pending and not self._equip_check
                        and not self._pending_buys):
                    # Move only to a vacant hex. Re-read the destination before using it for items.
                    for pos,name in sorted(self._board_names.items(),
                                           key=lambda p: (p[1] != comp0.get("carry"),p[1] not in formation)):
                        if name in self._positioned:
                            continue
                        role = self._roles.get(name) or self._role_for(name, comp0)
                        vacant = front_row if role=="front" and pos[1]>.535 else (
                            back_row if role=="back" and pos[1]<.46 else [])
                        preferred = formation.get(name)
                        if preferred:
                            if abs(pos[0]-preferred[0]) < .035 and abs(pos[1]-preferred[1]) < .04:
                                continue
                            if preferred in free_targets and not critical:
                                vacant = [preferred]
                            elif (pos[1] < .5) == (preferred[1] < .5):
                                continue
                        if not vacant or not any(abs(x-pos[0])<.026 and abs(y+.045-pos[1])<.036
                                                 for x,y in board_units):
                            continue
                        self._positioned.add(name)
                        dest = min(vacant,key=lambda t:abs(t[0]-pos[0]))
                        ok,err = self._run_input(["drag","--window-id",str(window_id),
                            "--x1",str(pos[0]),"--y1",str(pos[1]),"--x2",str(dest[0]),"--y2",str(dest[1])])
                        if ok:
                            self._board_names.pop(pos,None)
                            self._inspected.discard(pos)
                            time.sleep(.32)
                            if self._right_click(window_id,dest)[0]:
                                self._inspect = dest
                        label = f" theo MetaTFT ô {comp0['cells'][name]}" if preferred == dest else ""
                        return self._record(f"Chỉnh vị trí {name}{label}",ok,err)

            if (unknown and not choice and not self._craft and self._hover_index < 10
                    and not self._equip_check and not self._pending_buys
                    and self._hover_pending is None and self._ready("hover_item", now_ts, 1.5)):
                # Scan top sockets first, then retry icons missed in prior rounds.
                hover_y = min(unknown, key=lambda y: (
                    y in self._unread_icons and np.abs(self._unread_icons[y]-self._icons[y]).mean()<9, y))
                self._hover_index += 1
                self._hovered.add(hover_y)
                self.cooldowns["hover_item"] = now_ts
                ok, err = self._run_input([
                    "move", "--window-id", str(window_id),
                    "--nx", f"{ITEM_X:.4f}", "--ny", f"{hover_y:.4f}",
                ])
                if ok:
                    self._hover_pending = {"slot_y": hover_y, "t": now_ts}
                return None

            # 4. Economy action: level (Mua XP) or roll (Đổi lại).
            econ = extras.get("econ") or {}
            action = econ.get("action")
            if action in ("level", "roll") and not (state.hp_fresh and state.gold_fresh):
                return self._record("Chờ đọc lại máu và vàng trước khi mua XP hoặc roll", False)
            result = self._spend(state, econ, full_lines, window_id, now_ts, image_path,
                                 in_combat, urgent, bench_full, critical, roll_limit)
            if result:
                return result

            # 5. Done preparing: start the fight early with the "Chiến Đấu" button.
            ready_to_fight = action not in ("level", "roll") or (action == "roll" and (econ.get("rolls") or 0) <= 0)
            if ready_to_fight and fight_btn and not (in_combat or self._pending_place or self._craft or self._hover_pending):
                key = f"fight:{state.stage}"
                if self._ready(key, now_ts, 12.0):
                    return self._click(window_id, fight_btn[0], fight_btn[1], "Bấm Chiến Đấu", key, now_ts)
            return None

        if mode in ("tutorial", "opening"):
            cfg = load_json(CONFIG_PATH, {}) or {}
            if not self.detect_combat(image_path) and self._orb_budget.get(state.stage, 0) < 20:
                orbs = self.safe_treasure_orbs(image_path)
                orb_keys = {f"{round(x * 33) / 33:.2f}:{round(y * 33) / 33:.2f}": (x, y) for x, y in orbs}
                tgt = self._orb_target
                if tgt is None:
                    for qkey, (nx, ny) in orb_keys.items():
                        if self._orb_tries.get(qkey, 0) >= 2:
                            continue
                        self._orb_target = {"key": qkey, "xy": (nx, ny), "t": now_ts}
                        self._orb_budget[state.stage] = self._orb_budget.get(state.stage, 0) + 1
                        res = self._click(window_id, nx, ny, "HD: nhặt báu vật/vàng", f"torb:{qkey}", now_ts)
                        if not res["ok"]:
                            self._orb_target = None
                        return res
                elif tgt["key"] not in orb_keys or now_ts - tgt["t"] >= 5.0:
                    if tgt["key"] in orb_keys:
                        self._orb_tries[tgt["key"]] = self._orb_tries.get(tgt["key"], 0) + 1
                    self._orb_target = None
                    return None
            if mode == "opening":
                return None
            drags = cfg.get("tutorial_drags") or DEFAULT_TUTORIAL_DRAGS
            btn = self._find_button(full_lines, TUTORIAL_BUTTONS)
            self._tut_tick += 1
            prefer_drag = (not btn) or (self._tut_tick % 2 == 1)
            if prefer_drag:
                idx = (self._tut_tick // 2) % len(drags)
                key = f"tutdrag:{idx}"
                if self._ready(key, now_ts, 0.6):
                    self.cooldowns[key] = now_ts
                    (bx, by), (hx, hy) = drags[idx]
                    ok, err = self._run_input([
                        "drag", "--window-id", str(window_id),
                        "--x1", f"{bx:.4f}", "--y1", f"{by:.4f}",
                        "--x2", f"{hx:.4f}", "--y2", f"{hy:.4f}",
                    ])
                    if not ok and not self._transient(err):
                        self.attempts[key] = self.attempts.get(key, 0) + 1
                    return self._record("HD: kéo tướng vào sân", ok, err)
            if btn and self._ready(f"tut:{btn[2]}", now_ts, 1.0):
                return self._click(window_id, btn[0], btn[1], f"HD: bấm '{btn[3].upper()}'", f"tut:{btn[2]}", now_ts)
            return None

        if mode == "carousel":
            key = f"carousel:{self._carousel_idx % len(CAROUSEL_CLICKS)}"
            if self._ready(key, now_ts, 1.5):
                nx, ny = CAROUSEL_CLICKS[self._carousel_idx % len(CAROUSEL_CLICKS)]
                self._carousel_idx += 1
                self.cooldowns[key] = now_ts
                ok, err = self._right_click(window_id, (nx, ny))
                return self._record("Di chuyển ở vòng đi chợ", ok, err)
            return None

        if mode == "non_match_or_uncertain" and full_lines:
            if any(k in joined for k in ("tu choi", "hang cho", "da bi dua ve", "thong bao")):
                if self._ready("modal:ok", now_ts, 1.5):
                    return self._click(window_id, 0.502, 0.536, "Bấm xác nhận thông báo", "modal:ok", now_ts)
            btn = self._find_button(full_lines, QUEUE_BUTTONS)
            if btn and self._ready(f"queue:{btn[2]}", now_ts, 4.0):
                label = f"Bấm nút '{btn[3].upper()}'"
                return self._click(window_id, btn[0], btn[1], label, f"queue:{btn[2]}", now_ts)
        return None
