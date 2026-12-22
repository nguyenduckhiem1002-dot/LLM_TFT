"""Local evidence for post-match strategy reviews. Never trust teacher-supplied actions."""
from coach.item_advisor import COMPONENTS, RECIPES

RECIPES_BY_NAME = {en: (parts, vi) for parts, (en, vi) in RECIPES.items()}
PARTS = {part["en"]: part["vi"] for part in COMPONENTS}

RULES = {
    "spend": ("Máu thấp, vẫn định tích vàng qua nhiều lần quét",
              "Đánh giá nguy cơ bị loại ngay. Mua nâng cấp có sẵn trước, so chi phí lên cấp với roll ở cấp hiện tại. Giữ tiền nếu sân đã ổn."),
    "roll": ("Đã lên kế hoạch roll giữ máu nhưng vàng còn nguyên",
             "Nếu sân yếu, kiểm tra cửa hàng và chỗ trống rồi roll từng lần. Mua nâng cấp trước khi roll tiếp, dừng khi sân ổn hoặc chạm mốc dự trữ."),
    "reserve": ("Roll làm tụt dưới mức dự trữ khi còn khỏe",
                "Kiểm tra giá làm mới và mốc lãi trước khi roll. Nếu chưa cần ổn định gấp, giữ vàng chờ vòng sau."),
    "level": ("Đủ vàng lên cấp và có tướng dự bị nhưng chưa tăng cấp",
              "Đọc lại thanh XP và kiểm tra tướng có thể bổ sung. Nếu lên cấp giúp mạnh ngay, mua vừa đủ XP, xác nhận cấp mới rồi đưa tướng vào sân."),
    "bench_space": ("Dự bị đầy kéo dài khi có mục tiêu mua vừa túi tiền",
                    "Kiểm tra ghép sao, gói đồ và ô trống trên sân. Giữ cặp, chủ lực và tướng mang đồ. Chỉ bán quân lẻ ngoài bài đã xác minh rồi đọc lại ô trống trước khi mua."),
    "craft": ("Có công thức phù hợp và người cầm trên sân, chưa hoàn tất ghép đồ",
              "Xác nhận lại người cầm, ô đồ trống và từng mảnh trong kho. Nếu mảnh đầu đã gắn, chỉ kéo mảnh còn thiếu. Kiểm tra món hoàn chỉnh trước khi ghép tiếp."),
}

GUIDE = """
Phân tích chiến thuật TỪNG vòng có dữ liệu, kể cả khi kế hoạch gốc có thể sai.
So sánh giữ lãi, mua nâng cấp sẵn có, roll và lên cấp theo máu, vàng, chi phí XP, cấp và sức ép giao tranh.
Xét chỗ dự bị, nguy cơ mất cặp hoặc bán nhầm, cơ hội ghép đồ và thứ tự thao tác.
details cùng chỉ số với plans: t=giây, slots=số ô dự bị có quân, urgent=có mục tiêu mua đủ vàng,
full_board=đã đủ quân trên sân, role=vai trò người cầm, xp=giá lên cấp, reserve=mốc giữ vàng, busy=đang chờ xác nhận, recipe=công thức cho người cầm phù hợp,
expired=quá hạn ghép mảnh thứ hai. Thiếu trường là chưa biết. Xem cả ảnh sau để loại lỗi đã khắc phục.
Mã chiến thuật: spend=giữ tiền rủi ro, roll=chậm roll, reserve=roll thủng dự trữ,
level=bỏ cơ hội lên cấp, bench_space=kẹt dự bị khi muốn mua, craft=chậm ghép món phù hợp.
Với từng lỗi hãy nêu số liệu, hành động đã chọn, phương án thay thế và điều kiện dừng.
Chỉ high khi có bằng chứng rõ. Có thể bác bỏ gợi ý signals. Nếu thiếu dữ liệu dùng medium/low.
Không suy ra sức mạnh sân từ máu, không mặc định phải tiêu sạch vàng khi thua. Timeout là OCR cũ, không phải hết giờ vòng.
"""


def clean_details(raw):
    if not isinstance(raw, dict):
        return {}
    limits = {"t": 10**11, "slots": 9, "xp": 120, "reserve": 200, "urgent": 1,
              "busy": 1, "expired": 1, "full_board": 1}
    out = {k: raw[k] for k, limit in limits.items()
           if type(raw.get(k)) is int and 0 <= raw[k] <= limit}
    if isinstance(raw.get("recipe"), str) and raw["recipe"] in RECIPES_BY_NAME:
        out["recipe"] = raw["recipe"]
        if raw.get("role") in ("carry", "front", "other"):
            out["role"] = raw["role"]
    return out


def signals(row):
    """Return auditable candidate situations, not labels of optimal play."""
    plans, details = row["plans"], row.get("details", [])
    if not plans or len(plans) != len(details) or row["stage"][0] == "1":
        return {}
    if any(row["events"].get(k) for k in ("timeout", "focus")):
        return {}
    found = {}
    for i, ((h,g,l,goal,act), d) in enumerate(zip(plans, details)):
        if not (0 < h <= 100 and 0 <= g <= 200 and 1 <= l <= 11):
            continue
        base = dict(hp=h, gold=g, level=l)
        if (act == "roll" and goal == "roll" and h >= 60 and 0 < d.get("reserve",0) <= g
                and g-2 < d["reserve"] and i+1 < len(plans)
                and plans[i+1][:3] == [h,g-2,l]):
            found["reserve"] = dict(base, reserve=d["reserve"])
        if (d.get("expired") and d.get("recipe") and act != "equip"
                and not any(p[4]=="equip" for p in plans[i+1:])
                and not row["events"].get("equipped")):
            found["craft"] = dict(base, recipe=d["recipe"], role=d.get("role", "other"))

    # Require a sustained opportunity, filtering out empty placeholder frames.
    pairs = [(p, d) for p, d in zip(plans, details) if d]
    if len(pairs) < 4:
        return found

    def _valid_window(win):
        tail = [p for p, _ in win]
        info = [d for _, d in win]
        times = [d.get("t", 0) for d in info]
        h, g, l, _, _ = tail[-1]
        return (
            0 < h <= 100 and 0 <= g <= 200 and 1 <= l <= 11
            and all(0 < b - a <= 12 for a, b in zip(times, times[1:]))
            and times[-1] - times[0] >= 4
            and all(p[:4] == tail[-1][:4] and p[4] in ("idle", "other", "loot") for p in tail)
            and all(d.get("busy") == 0 for d in info)
        )

    for start in range(len(pairs) - 4, -1, -1):
        win = pairs[start:start + 4]
        if _valid_window(win) and all(d.get("slots") == 9 and d.get("urgent") == 1 for _, d in win):
            h, g, l, _, _ = win[-1][0]
            found["bench_space"] = dict(hp=h, gold=g, level=l, slots=9)
            break

    win = pairs[-4:]
    if not _valid_window(win):
        return found
    tail = [p for p, _ in win]
    info = [d for _, d in win]
    h, g, l, goal, _ = tail[-1]
    base = dict(hp=h, gold=g, level=l)
    if (row.get("blocked") or not all(0 <= d.get("slots",10) < 9 and d.get("urgent")==0
                                      and d.get("full_board")==1 for d in info)):
        return found
    if goal == "level" and 0 < info[-1].get("xp",0) <= g and all(
            d.get("slots") and d.get("xp")==info[-1]["xp"] for d in info):
        found["level"] = dict(base, xp=info[-1]["xp"])
    # Exclude PvE, carousel and stages without credible subsequent HP loss.
    if (row["stage"][2] not in "12356" or not 0 <= row.get("hp",101) < h
            or h > 35 or g < 10 or row.get("gold",-1) < g):
        return found
    if goal=="save" and g >= 30:
        found["spend"] = base
    if goal=="roll" and all(d.get("reserve",201) <= g-2 for d in info):
        found["roll"] = dict(base, reserve=info[-1]["reserve"])
    return found


def example(stage, code, evidence):
    situation, answer = RULES[code]
    fields = [f"{evidence['hp']} máu", f"{evidence['gold']} vàng", f"cấp {evidence['level']}"]
    for key, label in (("xp","giá lên cấp"), ("reserve","dự trữ"), ("slots","ô dự bị đã dùng")):
        if key in evidence:
            fields.append(f"{label} {evidence[key]}")
    if "recipe" in evidence:
        parts, item = RECIPES_BY_NAME[evidence["recipe"]]
        if evidence.get("role") in ("carry", "front"):
            fields.append("cho chủ lực" if evidence["role"] == "carry" else "cho tuyến trước")
        fields.append(f"{item} từ " + " + ".join(PARTS.get(p,p) for p in parts))
    return f"Vòng {stage}, {', '.join(fields)}. {situation}. Nên xử lý thế nào?", answer
