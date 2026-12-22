"""Decisions over observed slots, separate from accumulated purchase history."""
from collections import Counter

import numpy as np
from PIL import Image


def bare_one_star(path, offset=0.):
    """Require the bronze centre star and three visibly empty equipment squares."""
    if not path:
        return False
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    h, w = a.shape[:2]
    def patch(x, y, dx, dy):
        return a[int((y-dy)*h):int((y+dy)*h),int((x-dx)*w):int((x+dx)*w)]
    star = patch(.9375, .205 + offset, .005, .006).astype(float)
    r, g, b = star.transpose(2,0,1)
    if ((r > 100) & (r-g > 30) & (g-b > 20)).mean() < .10:
        return False
    for x in (.900, .9375, .975):
        box = patch(x, .541 + offset, .012, .019)
        if box.mean() > 42 or box.std() > 8:
            return False
    return True


def sale_candidate(bench, board, comp, costs, copies, shop, excluded):
    core = set(comp.get("units", []))
    locked = bool(core and comp.get("is_locked"))
    if locked:
        # The caller verifies identity, star and equipment before selling.
        # Extra copies of temporary holders cannot upgrade via the locked shop.
        choices = [(name in board.values(), costs[name], i, name)
                   for i, name in bench.items() if name and name not in core
                   and name not in excluded and costs.get(name) in (1,2,3,4,5)]
        return min(choices)[2:] if choices else None
    protected = core | set(board.values())
    counts = Counter(bench.values())
    options = []
    for i, name in bench.items():
        if (not name or name in protected or name in excluded or counts[name] > 1
                or copies.get(name, 0) >= 2 or name in shop):
            continue
        cost = costs.get(name)
        if cost in (1,2,3):
            options.append((cost, i, name))
    return min(options)[1:] if options else None


def upgrade(bench, board, comp, phase, roles, costs, copies, rejected=()):
    """Prefer role-preserving swaps and eliminate redundant one-star bodies first."""
    counts = Counter(board.values())
    core = set(comp.get("units", []))
    carry = comp.get("carry")
    options = []
    for i, incoming in bench.items():
        if not incoming or incoming in counts or (comp.get("is_locked") and incoming not in core):
            continue
        for pos, outgoing in board.items():
            if not outgoing or outgoing == carry or (incoming, outgoing) in rejected:
                continue
            front = pos[1] < .49
            role = roles.get(incoming)
            if not role:
                continue
            if (role=="front") != front:
                # Allow the first missing ranged carry to replace a surplus tank.
                # Placement pass will move the new unit to a vacant back hex.
                surplus = sum(y < .49 for _,y in board) > (len(board)+1)//2
                # A locked core can displace a temporary backliner, then reposition.
                if not (phase>=3 and incoming in core and outgoing not in core
                        and ((front and surplus) or (not front and comp.get("is_locked")))):
                    continue
            duplicate = counts[outgoing] > 1
            early_upgrade = (phase <= 2 and copies.get(incoming,0)>=3
                             and copies.get(outgoing,0)<3 and costs.get(outgoing,1)<=2)
            if not duplicate and not early_upgrade and (phase < 3 or outgoing in core or incoming not in core):
                continue
            # Upgraded or equipped incumbents are also protected by a live panel check.
            score = (4 * early_upgrade + 5 * duplicate + 4 * (incoming == carry) + 3 * (incoming in core)
                     + 2 * (copies.get(incoming, 0) >= 3)
                     + min(4, costs.get(incoming, 1)) - costs.get(outgoing, 1))
            if score >= 3:
                options.append((score, i, pos, incoming, outgoing))
    return max(options)[1:] if options else None


def package_icon(path, idx):
    """The silver top and brown base only nominate a slot for tooltip inspection."""
    if not path:
        return False
    try:
        with Image.open(path) as im:
            w, h = im.size
            if (w, h) != (1280, 752):
                return False
            x = 906 + (idx - 8) * 80
            top = np.asarray(im.crop((x-4,527,x+6,532)).convert("RGB")).mean(axis=(0,1))
            base = np.asarray(im.crop((x-4,556,x+6,561)).convert("RGB")).mean(axis=(0,1))
    except OSError:
        return False
    return bool(top[2] > 150 and top[2]-top[0] > 38 and base[0] > base[1]+8 and base[2] < 95)


def package_tooltip(lines, idx):
    """Require the game's explicit instruction to open an item package at this slot."""
    from coach.vi_en_map import strip_accents
    x = .215 + idx * .0625
    nearby = []
    for line in lines:
        box = line.get("box") or []
        if len(box) != 4 or not .53 < box[1] < .82:
            continue
        if abs(box[0]+box[2]/2-x) <= .23:
            nearby.append(strip_accents(line.get("text", "")))
    text = " ".join(nearby)
    return ("keo vao cua hang" in text and "mo" in text
            and ("goi trang bi" in text or "de trang bi" in text or "de tao tac" in text))
