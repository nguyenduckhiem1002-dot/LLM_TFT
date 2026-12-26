"""Read visible opponent units. Unknown players and unseen copies stay unknown."""
from collections import Counter
import re
import time
from difflib import SequenceMatcher
import numpy as np
from PIL import Image


def pixels(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def away_screen(a):
    h,w = a.shape[:2]
    # Home button replaces the entire shop while spectating.
    strip = a[int(.891*h):int(.935*h),int(.445*w):int(.555*w)].astype(float)
    r,g,b = strip.transpose(2,0,1)
    return bool(((r<58)&(b>68)&(b<110)&(b-g>12)&(g-r>8)).mean()>.74)


def self_row(a):
    h,w = a.shape[:2]
    gold = []
    for i in range(8):
        y = .218+.072*i
        r,g,b = a[int((y-.027)*h):int((y+.027)*h),int(.920*w):int(.960*w)].transpose(2,0,1)
        gold.append(((r>150)&(g>110)&(b<110)).mean())
    first,second = sorted(gold,reverse=True)[:2]
    return int(np.argmax(gold)) if first>.010 and first>second*1.45 else None


def players(lines, me):
    out = {}
    for line in lines:
        b = line.get("box", [])
        if len(b)!=4 or not (.865 < b[0] < .956 and .18 < b[1] < .75):
            continue
        y = b[1]+b[3]/2
        row = round((y-.218)/.072)
        label = re.sub(r"[^\w]", "", line.get("text","")).lower()
        if (0<=row<8 and row!=me and abs(y-(.218+.072*row))<.024
                and len(label)>=3 and not label.isdigit()):
            out[row] = label
    return out


class Scout:
    def __init__(self, return_marker=None):
        self.reports = {}
        self.samples = {}
        self.visited = set()
        self.stage = ""
        self._marker = return_marker
        self._returning = False
        if return_marker is not None:
            try:
                self._returning = 0 <= time.time()-return_marker.stat().st_mtime < 90
            except OSError:
                pass

    @property
    def returning(self):
        return self._returning

    @returning.setter
    def returning(self, value):
        if self._returning == value:
            return
        self._returning = value
        if self._marker is not None:
            try:
                if value:
                    self._marker.touch()
                else:
                    self._marker.unlink(missing_ok=True)
            except OSError:
                pass

    def update(self, player, stage, seen):
        # OCR may vary by a single letter between rounds for the same opponent.
        player = next((known for known in self.reports if len(player)>=5 and
                       SequenceMatcher(None,player,known).ratio()>=.8),player)
        self.samples[player] = stage
        if seen:
            self.reports[player] = (stage, dict(seen))

    def counts(self, stage):
        def index(s):
            return int(s[0])*7 + int(s[-1]) if re.fullmatch(r"[1-9]-[1-7]",s or "") else -100
        copies, rivals = Counter(), Counter()
        for last, units in self.reports.values():
            if 0 <= index(stage)-index(last) <= 6:
                copies.update(units)
                rivals.update(units.keys())
        return copies, rivals


def targets(comps):
    if not comps:
        return set()
    active = comps[:1] if comps[0].get("is_locked") else comps[:3]
    result = set()
    for c in active:
        # Some teams list a primary tank first, with their damage dealers in alt_carries.
        carries = set(c.get("alt_carries", [])) & set(c.get("core_items", {}))
        important = {c.get("carry"), *carries, *c.get("three_star", []), *c.get("front", [])}
        result.update(important.intersection(c.get("units", [])))
    return result


def sample(scout, bot, state, extras, lines, wid, path, capture, ocr, preferred=()):
    """Inspect one enemy during combat. Always return home."""
    wanted = targets(extras.get("top_comps", []))
    if (not wanted or not re.fullmatch(r"[2-4]-[12356]",state.stage or "")
            or state.stage==scout.stage or (state.hp or 100)<=35
            or state.screen_mode!="planning_or_combat" or not state.shop
            or bot._craft or bot._pending_place or bot._pending_buys or bot._slot_check
            or bot._inspect or bot._hover_pending or bot._panel_name(lines)):
        return
    if bot.planning_frame or not bot.detect_combat(path):
        return
    home = pixels(path)
    me = self_row(home)
    if me is None or away_screen(home):
        return
    names = players(lines,me)
    if not names:
        return
    preferred_set = set(preferred or ())
    row = min(names, key=lambda i: (names[i] in scout.visited, names[i] not in preferred_set, i))
    player = names[row]
    if player in scout.visited:
        scout.visited.clear()
    if not bot._click(wid,.977,.218+.072*row,"Soi đối thủ", "scout",0)["ok"]:
        return
    scout.stage = state.stage
    scout.returning = True
    seen = Counter()
    read = 0
    try:
        away = capture()
        if not away_screen(away):
            return
        scout.visited.add(player)
        r,g,b = away.transpose(2,0,1)
        bars = [(x,y) for x,y in bot._bar_centers((r>105)&(g<70)&(b<64),.019)
                if .25<x<.75 and .13<y<.38]
        if not bars:
            return
        for x,y in bars[:1]:
            if not bot.enabled or not bot._right_click(wid,(x,y+.041))[0]:
                break
            panel = capture()
            if not away_screen(panel):
                break
            name = bot._panel_name(ocr())
            read += int(bool(name))
            if name in wanted:
                # A moving unit might have been inspected twice. Count a lower bound.
                seen[name] = 1
        if read:
            scout.update(player,state.stage,seen)
        bot.log.appendleft(f"Soi meta · đọc được {read} vị trí · " + (", ".join(seen) or "chưa thấy mục tiêu"))
    finally:
        if away_screen(capture()) and bot.enabled:
            bot._click(wid,.5,.912,"Về sân nhà","home",0)
