"""Recognize complete emblem names separately from text on augment cards."""
import re
from coach.config import MAPPING_PATH, load_json
from coach.vi_en_map import strip_accents


def trait_key(name):
    key = re.sub(r"[^a-z0-9]", "", strip_accents(name))
    return {"rnb": "rb"}.get(key, key)


_mapping = load_json(MAPPING_PATH, {}).get("traits", {})
_names = set(_mapping.values()) | {"Ocean Song", "Demon Vision", "Virtuosos", "Glitter Bomb", "K D A", "E D M"}
_aliases = {strip_accents(n): n for n in _names}
_aliases.update({strip_accents(k): v for k, v in _mapping.items()})
_aliases.update({"kda": "K/DA", "k d a": "K/DA", "e d m": "EDM"})
_pattern = "|".join(map(re.escape, sorted(_aliases, key=len, reverse=True)))
_card = re.compile(rf"\b(?:(?:an|huy hieu|vuong mien) ({_pattern})|({_pattern}) (?:emblem|crest|crown))\b")


def emblem_name(title):
    s = " ".join(strip_accents(title).split())
    if s.startswith("an "):
        return _aliases.get(s[3:])
    if s.endswith(" emblem"):
        return _aliases.get(s[:-7])
    return None


def granted_traits(card):
    return {_aliases[a or b] for a,b in _card.findall(" ".join(strip_accents(card).split()))}


def holder_key(name):
    return re.sub("[^a-z]", "", strip_accents(name))


_HOLDERS = load_json(MAPPING_PATH.parent / "emblem_holders.json", {}).get("holders", {})


def holder_count(trait, champion):
    return _HOLDERS.get(trait_key(trait), {}).get(holder_key(champion), 0)


# Only match explicit references to trait units. A generic effect such as
# "deal true damage" is not evidence for a True Damage composition.
_trait_units = re.compile(rf"\b(?:tuong (?:toc |he )?({_pattern})|({_pattern}) (?:units|champions))\b")


def buffed_traits(card):
    return {_aliases[a or b] for a,b in _trait_units.findall(" ".join(strip_accents(card).split()))}
