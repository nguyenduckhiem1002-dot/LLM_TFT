"""Score one inventory against each team without spending an item twice."""
from collections import Counter
from coach.emblems import buffed_traits, emblem_name, granted_traits, holder_count, trait_key
from coach.item_advisor import COMPONENTS, RECIPES
from coach.vi_en_map import strip_accents

_ITEMS = {strip_accents(label): strip_accents(row["en"]) for row in COMPONENTS for label in row.values()}
_ITEMS.update({strip_accents(vi): strip_accents(en) for en, vi in RECIPES.values()})
ARTIFACT_NAMES = {"bao to luden": "luden's tempest", "luden's tempest": "luden's tempest"}
_ITEMS.update(ARTIFACT_NAMES)
_PARTS = {strip_accents(en): Counter(map(strip_accents, parts)) for parts,(en,vi) in RECIPES.items()}


def item_key(label):
    trait = emblem_name(label)
    if trait:
        return strip_accents(trait) + " emblem"
    key = strip_accents(label)
    return _ITEMS.get(key, key)


class Resources:
    def __init__(self, items, equipped, augments):
        self.loose = Counter(map(item_key, items))
        self.worn = {strip_accents(h): set(map(item_key, gear)) for h,gear in equipped.items()}
        self.reroll = any(any(keyword in strip_accents(card) for keyword in
                              ("khu giao dich", "trade sector", "free reroll", "doi lai mien phi"))
                          for card in augments)
        self.grants = {trait_key(t) for card in augments for t in granted_traits(card)}
        self.buffs = {trait_key(t) for card in augments for t in buffed_traits(card)}
        self.emblems = {trait_key(t) for i in self.loose if (t := emblem_name(i))}
        self.holders = [(h, trait_key(t)) for h,gear in self.worn.items() for i in gear if (t := emblem_name(i))]
        self.last_augment_points = 0
        self.last_item_points = 0.0

    def fit(self, comp, active, field=()):
        units = comp.get("units", [])
        names = set(map(strip_accents, units))
        traits = {trait_key(t):t for t in comp.get("traits", [])}
        worn = {t for h,t in self.holders if h in names}
        evidence = self.grants | self.emblems | worn
        reasons = []
        points = 0
        for key,trait in traits.items():
            if key not in evidence:
                if key in self.buffs:
                    points += 4
                    reasons.append(f"Lõi hỗ trợ {trait}")
                continue
            eligible = [h for h in units if holder_count(trait,h) and h != comp.get("carry")
                        and (strip_accents(h), key) not in self.holders
                        and len(self.worn.get(strip_accents(h), ())) < 3]
            ready = [h for h in eligible if strip_accents(h) in field]
            viable = key in worn or eligible
            primary = key in trait_key(comp["name"])
            points += (6 if viable else 3) + 2 * primary + 2 * (key in active)
            source = "Ấn" if key in self.emblems or key in worn else "Lõi"
            suggestion = ""
            if key in self.emblems and ready:
                points += 2
                suggestion = " → " + max(ready, key=lambda h: holder_count(trait,h))
            reasons.append(f"{source} {trait}{suggestion}")
        style = strip_accents(comp.get("playstyle", ""))
        if self.reroll and ("reroll" in style or "lvl 6" in style or "lvl 7" in style):
            points += 3
            reasons.append("Lõi đổi cửa hàng hợp bài reroll")
        points = min(points, 15)
        spare = self.loose.copy()
        gear_score = 0
        missing = []
        capacity = {}
        carry = comp.get("carry")
        builds = comp.get("core_items", {})
        for holder in sorted(builds, key=lambda h: (strip_accents(h) not in field, h != carry)):
            if holder not in units:
                continue
            worn_items = self.worn.get(strip_accents(holder), set())
            free = max(0, 3 - len(worn_items))
            for label in builds[holder]:
                k = item_key(label)
                if emblem_name(k):
                    continue
                weight = 3 if holder == carry else 2
                if k in worn_items:
                    gear_score += weight + 1
                    reasons.append(f"{holder} đang cầm {label}")
                elif free and spare[k]:
                    spare[k] -= 1
                    free -= 1
                    gear_score += weight
                    reasons.append(f"{label} → {holder}")
                elif k in _PARTS:
                    missing.append((holder,label,k,weight))
            # Reserve only genuinely free sockets for crafting.
            capacity[holder] = free
        for holder,label,k,weight in missing:
            if capacity[holder] and _PARTS[k] <= spare:
                spare.subtract(_PARTS[k])
                capacity[holder] -= 1
                gear_score += weight / (4 if field and strip_accents(holder) not in field else 2)
                reasons.append(f"Ghép {label} → {holder}")
        self.last_augment_points = points
        self.last_item_points = float(min(gear_score, 14))
        return points + min(gear_score, 14), reasons
