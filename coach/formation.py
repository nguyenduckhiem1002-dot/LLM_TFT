"""Map MetaTFT cell_1 (back left) through cell_28 (front right) to client hexes."""
from coach.config import DATA_DIR, load_json


def layouts():
    raw = load_json(DATA_DIR / "meta_positions.json", {})
    return raw.get("teams", {}) if raw.get("set") == "TFTSet19" else {}


def row_col(cell):
    if type(cell) is not int or not 1 <= cell <= 28:
        raise ValueError("Unknown MetaTFT cell")
    return 4 - (cell - 1) // 7, 1 + (cell - 1) % 7


def board_map(targets):
    if len(targets) != 28 or len(set(map(tuple, targets))) != 28:
        return {}
    order = sorted(targets, key=lambda p: -p[1])
    return {i+j+1: xy for i in range(0,28,7)
            for j,xy in enumerate(sorted(order[i:i+7], key=lambda p:p[0]))}


def planned_hexes(comp, targets, cells_override=None):
    if not comp.get("is_locked"):
        return {}
    coords = board_map(targets)
    cells = cells_override if cells_override is not None else comp.get("cells", {})
    return {unit: coords[cell] for unit, cell in cells.items()
            if unit in comp.get("units", []) and cell in coords}


def verified_examples(teams, comps):
    for comp in comps:
        name = comp["name"]
        if name not in teams:
            continue
        team = teams[name]
        cells = team["cells"]
        if (set(comp["units"]) != set(cells) or len(set(cells.values())) != len(cells)
                or any(team["samples"][u] < 100 for u in cells)):
            raise ValueError(f"Check roster or cell evidence for {name}")
        lines = []
        for row in range(1,5):
            entries = [f"{u} cột {row_col(cell)[1]}" for u,cell in sorted(cells.items(),key=lambda x:x[1])
                       if row_col(cell)[0] == row]
            if entries:
                lines.append(f"Hàng {row} gồm " + ", ".join(entries) + ".")
        yield (f"Theo MetaTFT, xếp đội hình {name} vào các ô nào?",
               "Đếm hàng từ trước ra sau và cột từ trái sang phải. " + " ".join(lines))
