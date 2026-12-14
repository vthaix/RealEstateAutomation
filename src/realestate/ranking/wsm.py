"""Trọng số & điểm điều kiện WSM (mục 12.2, 12.4, 12.5).

Mọi tiêu chí người dùng nêu (HARD lẫn SOFT) đều được chấm điểm:
  r_i = 5 nếu HARD (mọi HARD ngang nhau); SOFT theo 4 mức ưu tiên: ƯT1 = 4, ƯT2 = 3, ƯT3 = 2, ƯT4 = 1
        (không có tín hiệu mức độ -> ƯT3). Cấu hình: query_rules.json > scoring.
  w_i = r_i / Σ r_j               (priority)   |   w_i = 1/n   (equal — mọi tiêu chí ngang nhau)
  S_explicit = Σ w_i · s_i(p)     s_i = 1 khi đạt vừa đủ, > 1 khi vượt yêu cầu, < 1 khi chưa đạt;
                                  thiếu dữ liệu -> điểm trung tính (mặc định 0.5)
  => S_explicit = 1 nghĩa là thỏa 100% các tiêu chí; có thể > 1 (vd 1.2 = 120%) khi vượt yêu cầu.
  Coverage   = Σ_{i có dữ liệu} w_i
  S_total    = (1-λ)·S_explicit + λ·S_aux   (λ = 0 là mô hình chính)

Điểm cộng (cột riêng, không nằm trong WSM):
  Bonus = min(max_total, Σ điểm mục) với thuộc tính số: giá trị × điểm/đơn vị (có trần);
  thuộc tính danh mục (ban công, mặt tiền, sổ hồng...): 1 × điểm của mục. Chỉ tính thuộc tính/mục
  người dùng KHÔNG nhắc tới. Xếp hạng theo total = S_total + Bonus.
"""
from __future__ import annotations

from typing import Optional

from ..rules.loader import lexicon_labels, load_query_rules
from ..schemas import BonusItem, Criterion, CriterionScore, Group, PropertyRecord
from .utility import hard_utility, utility

# Thuộc tính dùng cho S_aux (độ đầy đủ dữ liệu) — công bố rõ, không mang ý nghĩa "tốt/xấu"
AUX_ATTRIBUTES = ["price", "area", "bedrooms", "bathrooms", "floors", "frontage", "direction", "legal_status"]


def criterion_rank(c: Criterion) -> float:
    """Hạng r của tiêu chí: HARD = hard_rank; SOFT theo mức ưu tiên (gộp 5 mức thành ƯT1..ƯT4)."""
    cfg = load_query_rules()["scoring"]
    if c.group == Group.HARD:
        return float(cfg["hard_rank"])
    if c.preference_level is None:
        return float(cfg["soft_rank_default"])
    return float(cfg["soft_rank"][c.preference_level.value])


def compute_weights(criteria: list[Criterion], mode: str = "priority") -> tuple[list[float], str]:
    """`criteria` = mọi tiêu chí được chấm điểm (HARD + SOFT). Tổng trọng số = 1."""
    n = len(criteria)
    if n == 0:
        return [], "none"
    if mode == "equal":
        return [1 / n] * n, "equal"
    ranks = [criterion_rank(c) for c in criteria]
    total = sum(ranks)
    return [r / total for r in ranks], "priority"


def aux_score(rec: PropertyRecord, mentioned: set[str]) -> float:
    attrs = [a for a in AUX_ATTRIBUTES if a not in mentioned]
    if not attrs:
        return 0.0
    known = sum(1 for a in attrs if rec.get(a) not in (None, [], ""))
    return known / len(attrs)


BONUS_LEXICON = {"feature": "FEATURE", "position": "POSITION", "legal_status": "LEGAL_STATUS"}
BONUS_LABEL = {"bedrooms": "Phòng ngủ", "bathrooms": "Phòng tắm/WC", "floors": "Số tầng", "frontage": "Chiều ngang (m)"}


def bonus_score(rec: PropertyRecord, criteria: list[Criterion]) -> tuple[float, list[BonusItem]]:
    """Cột điểm cộng cho thuộc tính người dùng không nhắc tới. Điểm trong luật tính trên thang 100,
    trả về cùng thang với score (0..1)."""
    cfg = load_query_rules().get("bonus_points") or {}
    if not cfg:
        return 0.0, []
    default = float(cfg.get("default_points", 1.0))
    mentioned = {c.attribute for c in criteria}
    # mục danh mục người dùng đã nhắc ('ưu tiên ban công') được chấm trong điều kiện, không cộng lại lần nữa
    mentioned_codes: dict[str, set[str]] = {}
    for c in criteria:
        vals = c.target_value if isinstance(c.target_value, list) else [c.target_value]
        mentioned_codes.setdefault(c.attribute, set()).update(str(v) for v in vals if v is not None)

    items: list[BonusItem] = []
    for attr, spec in (cfg.get("numeric") or {}).items():
        v = rec.get(attr)
        if attr in mentioned or isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            continue
        per = float(spec.get("per_unit", default))
        raw = v * per
        cap = spec.get("max")
        pts = min(raw, float(cap)) if cap is not None else raw
        if pts > 0:
            items.append(BonusItem(attribute=attr, label=BONUS_LABEL.get(attr, attr), quantity=v,
                                   unit_points=round(per / 100, 4), points=round(pts / 100, 4), capped=pts < raw))

    for attr, spec in (cfg.get("categorical") or {}).items():
        v = rec.get(attr)
        if not v or (not isinstance(v, list) and attr in mentioned):  # thuộc tính 1 giá trị đã nhắc -> bỏ
            continue
        labels = lexicon_labels(BONUS_LEXICON[attr]) if attr in BONUS_LEXICON else {}
        fallback = float(spec["default"]) if spec.get("default") is not None else default
        for code in (v if isinstance(v, list) else [v]):
            if code in mentioned_codes.get(attr, ()):
                continue
            per = float((spec.get("points") or {}).get(code, fallback))
            if per > 0:
                items.append(BonusItem(attribute=attr, code=code, label=labels.get(code, code), quantity=1,
                                       unit_points=round(per / 100, 4), points=round(per / 100, 4)))

    total = sum(i.points for i in items)
    cap_total = cfg.get("max_total")
    if cap_total is not None:
        total = min(total, float(cap_total) / 100)
    return round(total, 4), items


def _display_value(rec: PropertyRecord, attr: str):
    if attr == "location":  # PropertyRecord không có trường 'location' -> ghép từ địa chỉ hành chính
        return ", ".join(x for x in (rec.ward, rec.district, rec.province) if x) or None
    return rec.get(attr)


def score_property(rec: PropertyRecord, criteria: list[Criterion], weights: list[float],
                   missing_score: float = 0.5, lambda_aux: float = 0.0,
                   mentioned: Optional[set[str]] = None) -> dict:
    breakdown: list[CriterionScore] = []
    s_explicit = 0.0
    coverage = 0.0
    for c, w in zip(criteria, weights):
        s = hard_utility(c, rec) if c.group == Group.HARD else utility(c, rec)
        contrib = w * (s if s is not None else missing_score)
        s_explicit += contrib
        if s is not None:
            coverage += w
        target = c.target_value if c.target_value is not None else [c.target_min, c.target_max]
        breakdown.append(CriterionScore(attribute=c.attribute, group=c.group.value, weight=round(w, 4),
                                        utility=None if s is None else round(s, 4), contribution=round(contrib, 4),
                                        property_value=_display_value(rec, c.attribute), target=target,
                                        operator=c.operator.value))
    s_aux = aux_score(rec, mentioned or set())
    total = (1 - lambda_aux) * s_explicit + lambda_aux * s_aux
    return {"score": round(total, 4), "explicit": round(s_explicit, 4), "aux": round(s_aux, 4),
            "coverage": round(coverage, 4), "breakdown": breakdown}
