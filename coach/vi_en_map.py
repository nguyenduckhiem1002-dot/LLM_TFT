"""Vietnamese <-> English mapping and accent-insensitive fuzzy lookup."""

import difflib
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, Optional, Tuple

from coach.config import DATA_DIR, MAPPING_PATH, META_COMPS_PATH, load_json


EXTRA_CHAMPIONS = [
    "Aatrox", "Ahri", "Akali", "Alistar", "Alune", "Ambessa", "Amumu", "Anivia",
    "Annie", "Aphelios", "Ashe", "Aurelion Sol", "Aurora", "Azir", "Bard",
    "Bel'Veth", "Blitzcrank", "Brand", "Braum", "Briar", "Caitlyn", "Camille",
    "Cassiopeia", "Cho'Gath", "Corki", "Darius", "Diana", "Dr. Mundo", "Draven",
    "Ekko", "Elise", "Evelynn", "Ezreal", "Fiddlesticks", "Fiora", "Fizz",
    "Galio", "Gangplank", "Garen", "Gnar", "Gragas", "Graves", "Gwen",
    "Hecarim", "Heimerdinger", "Hwei", "Illaoi", "Irelia", "Ivern", "Janna",
    "Jarvan IV", "Jax", "Jayce", "Jhin", "Jinx", "K'Sante", "Kai'Sa",
    "Kalista", "Karma", "Karthus", "Kassadin", "Katarina", "Kayle", "Kayn",
    "Kennen", "Kha'Zix", "Kindred", "Kled", "Kobuko", "Kog'Maw", "LeBlanc",
    "Lee Sin", "Leona", "Lillia", "Lissandra", "Locke", "Lucian", "Lulu",
    "Lux", "Malphite", "Malzahar", "Maokai", "Master Yi", "Mel", "Milio",
    "Miss Fortune", "Mordekaiser", "Morgana", "Naafiri", "Nami", "Nasus",
    "Nautilus", "Neeko", "Nidalee", "Nilah", "Nocturne", "Norra", "Nunu",
    "Olaf", "Orianna", "Ornn", "Pantheon", "Poppy", "Pyke", "Qiyana",
    "Quinn", "Rakan", "Rammus", "Rek'Sai", "Rell", "Renata Glasc", "Renekton",
    "Rengar", "Riven", "Rumble", "Ryze", "Samira", "Sejuani", "Senna",
    "Seraphine", "Sett", "Shaco", "Shen", "Shyvana", "Singed", "Sion",
    "Sivir", "Skarner", "Smeech", "Smolder", "Sona", "Soraka", "Swain",
    "Sylas", "Syndra", "Tahm Kench", "Taliyah", "Talon", "Taric", "Teemo",
    "Thresh", "Tibbers", "Tristana", "Trundle", "Tryndamere", "Twisted Fate",
    "Twitch", "Udyr", "Urgot", "Varus", "Vayne", "Veigar", "Vel'Koz", "Vex",
    "Vi", "Viego", "Viktor", "Vladimir", "Volibear", "Warwick", "Wukong",
    "Xayah", "Xerath", "Xin Zhao", "Yasuo", "Yone", "Yorick", "Yunara", "Yuumi", "Zac",
    "Zed", "Zeri", "Ziggs", "Zilean", "Zoe", "Zyra",
]


def strip_accents(text: str) -> str:
    """Normalize Vietnamese text to lowercase ASCII for fuzzy matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    text = re.sub(r"[’‘`´]", "'", text)
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c))
    return " ".join(ascii_str.lower().strip().split())


def _compact_key(norm_text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", norm_text)


class ViEnMapper:
    """Translates Vietnamese TFT terms (traits, items, augments, champions) to English."""

    def __init__(self) -> None:
        self._raw: Dict[str, Dict[str, str]] = {}
        self._norm_tables: Dict[str, Dict[str, str]] = {}
        self._champions: Dict[str, str] = {}
        self._champions_compact: Dict[str, str] = {}
        self._last_reload_check: float = 0.0
        self._sigs: Dict[Path, Optional[Tuple[int, int]]] = {}
        self.reload()

    @staticmethod
    def _file_sig(path: Path) -> Optional[Tuple[int, int]]:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def maybe_reload(self, min_interval: float = 2.0) -> bool:
        now = time.monotonic()
        if now - self._last_reload_check < min_interval:
            return False
        self._last_reload_check = now
        paths = (MAPPING_PATH, META_COMPS_PATH, DATA_DIR / "game_data.json")
        new_sigs = {p: self._file_sig(p) for p in paths}
        if new_sigs != self._sigs:
            self.reload()
            return True
        return False

    def reload(self) -> None:
        gd_path = DATA_DIR / "game_data.json"
        self._sigs = {p: self._file_sig(p) for p in (MAPPING_PATH, META_COMPS_PATH, gd_path)}
        self._raw = load_json(MAPPING_PATH, {}) or {}
        self._norm_tables = {}
        for category, mapping in self._raw.items():
            table: Dict[str, str] = {}
            for vi_name, en_name in mapping.items():
                table[strip_accents(vi_name)] = en_name
                table[strip_accents(en_name)] = en_name
            self._norm_tables[category] = table

        champ_table: Dict[str, str] = {}
        compact_table: Dict[str, str] = {}
        for name in EXTRA_CHAMPIONS:
            norm = strip_accents(name)
            champ_table[norm] = name
            compact_table[_compact_key(norm)] = name
        comps = load_json(META_COMPS_PATH, []) or []
        for comp in comps:
            for name in comp.get("units", []):
                norm = strip_accents(name)
                champ_table[norm] = name
                compact_table[_compact_key(norm)] = name
        gd = load_json(gd_path, {}) or {}
        if isinstance(gd, dict) and isinstance(gd.get("champions"), dict):
            for name in gd["champions"]:
                if isinstance(name, str) and name.strip():
                    norm = strip_accents(name)
                    champ_table[norm] = name
                    compact_table[_compact_key(norm)] = name
        self._champions = champ_table
        self._champions_compact = compact_table

    def lookup(self, category: str, text: str, cutoff: float = 0.78) -> str:
        """Return English name if matched, otherwise return cleaned original text."""
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return cleaned
        table = self._norm_tables.get(category, {})
        norm = strip_accents(cleaned)
        if norm in table:
            return table[norm]
        matches = difflib.get_close_matches(norm, table.keys(), n=1, cutoff=cutoff)
        if matches:
            return table[matches[0]]
        return cleaned

    def translate_trait(self, name: str) -> str:
        return self.lookup("traits", name)

    def translate_trait_strict(self, name: str) -> Optional[str]:
        """Return matched English trait using cutoff 0.68, or None if not a known trait."""
        cleaned = " ".join(name.strip().split())
        if not cleaned:
            return None
        table = self._norm_tables.get("traits", {})
        norm = strip_accents(cleaned)
        if norm in table:
            return table[norm]
        matches = difflib.get_close_matches(norm, table.keys(), n=1, cutoff=0.68)
        return table[matches[0]] if matches else None

    def is_known_trait(self, name: str) -> bool:
        return self.translate_trait_strict(name) is not None

    def translate_item(self, name: str) -> str:
        return self.lookup("items", name)

    def translate_augment(self, name: str) -> str:
        return self.lookup("augments", name)

    def match_champion_strict(self, name: str) -> Optional[str]:
        """Match OCR champion name strictly against Set 19 / League roster."""
        cleaned = re.sub(r"[’‘`´]", "'", name.strip())
        cleaned = re.sub(r"^[^\w']+|[^\w']+$", "", cleaned)
        cleaned = re.sub(r"^\d+\s+|\s+\d+$", "", cleaned).strip()
        if not cleaned:
            return None
        norm = strip_accents(cleaned)
        if not norm or norm.isdigit():
            return None
        if norm in self._champions:
            return self._champions[norm]
        comp_k = _compact_key(norm)
        if comp_k and comp_k in self._champions_compact:
            return self._champions_compact[comp_k]
        if len(norm) <= 3:
            return None
        matches = difflib.get_close_matches(norm, self._champions.keys(), n=1, cutoff=0.75)
        return self._champions[matches[0]] if matches else None

    def translate_item_strict(self, name: str) -> Optional[str]:
        """Return matched English item name if known, else None."""
        cleaned = " ".join(name.strip().split())
        if not cleaned:
            return None
        table = self._norm_tables.get("items", {})
        norm = strip_accents(cleaned)
        if norm in table:
            return table[norm]
        matches = difflib.get_close_matches(norm, table.keys(), n=1, cutoff=0.78)
        return table[matches[0]] if matches else None

    def normalize_champion(self, name: str) -> str:
        """Normalize OCR champion name, falling back to cleaned input."""
        matched = self.match_champion_strict(name)
        if matched:
            return matched
        return re.sub(r"^[^\w']+|[^\w']+$", "", name.strip())


mapper = ViEnMapper()
