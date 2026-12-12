"""Trọng số & điểm WSM (mục 12.2, 12.4, 12.5).

  w_i = 1/n                       (equal — không có tín hiệu ưu tiên)
  w_i = r_i / Σ r_j               (priority — r_i ∈ {1..5} từ preference_level)
  S_explicit = Σ w_i · s_i(p)     (thiếu dữ liệu -> điểm trung tính, mặc định 0.5)
  Coverage   = Σ_{i có dữ liệu} w_i
  S_total    = (1-λ)·S_explicit + λ·S_aux   (λ = 0 là mô hình chính)
  HARD số (giá, diện tích...) đã qua bộ lọc vẫn được chấm điểm theo mức vượt ngưỡng, nhưng hạng r bị nhân
  HARD_WEIGHT_FACTOR = 0.5 ở MỌI chế độ (kể cả 'equal'): 'equal' nghĩa là các *sở thích* ngang nhau,
  còn ràng buộc bắt buộc luôn nhẹ hơn một sở thích.

Điểm cộng (cột riêng, không nằm trong WSM):
  Bonus = min(max_total, Σ điểm mục) với thuộc tính số: giá trị × điểm/đơn vị (có trần);
  thuộc tính danh mục (ban công, mặt tiền, sổ hồng...): 1 × điểm của mục. Chỉ tính thuộc tính/mục
  người dùng KHÔNG nhắc tới. Xếp hạng theo total = S_total + Bonus.
"""
from __future__ import annotations

from typing import Optional

from ..rules.loader import lexicon_labels, load_query_rules
from ..schemas import PREFERENCE_RANK, BonusItem, Criterion, CriterionScore, Group, PreferenceLevel, PropertyRecord
from .utility import hard_utility, utility

DEFAULT_RANK_WHEN_MISSING = PREFERENCE_RANK[PreferenceLevel.MEDIUM]

# Thuộc tính dùng cho S_aux (độ đầy đủ dữ liệu) — công bố rõ, không mang ý nghĩa "tốt/xấu"
AUX_ATTRIBUTES = ["price", "area", "bedrooms", "bathrooms", "floors", "frontage", "direction", "legal_status"]


HARD_WEIGHT_FACTOR = 0.5  # HARD có giá trị số tham gia tính điểm nhưng nhẹ hơn sở thích SOFT


def compute_weights(soft: list[Criterion], mode: str = "priority") -> tuple[list[float], str]:
    """`soft` = tiêu chí được chấm điểm (SOFT + HARD số). HARD không có preference_level nên lấy mức
    mặc định rồi nhân HARD_WEIGHT_FACTOR."""
    n = len(soft)
    if n == 0:
        return [], "none"
    levels = [c.preference_level for c in soft]
    uniform = mode == "equal" or all(lv is None for lv in levels) or len({lv for lv in levels}) == 1
    ranks = [1.0 if uniform else (PREFERENCE_RANK[lv] if lv else DEFAULT_RANK_WHEN_MISSING) for lv in levels]
    ranks = [r * HARD_WEIGHT_FACTOR if c.group == Group.HARD else r for r, c in zip(ranks, soft)]
    total = sum(ranks)
    return [r / total for r in ranks], "equal" if uniform else "priority"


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


def score_property(rec: PropertyRecord, soft: list[Criterion], weights: list[float],
                   missing_score: float = 0.5, lambda_aux: float = 0.0,
                   mentioned: Optional[set[str]] = None) -> dict:
    breakdown: list[CriterionScore] = []
    s_explicit = 0.0
    coverage = 0.0
    for c, w in zip(soft, weights):
        s = hard_utility(c, rec) if c.group == Group.HARD else utility(c, rec)
        contrib = w * (s if s is not None else missing_score)
        s_explicit += contrib
        if s is not None:
            coverage += w
        target = c.target_value if c.target_value is not None else [c.target_min, c.target_max]
        breakdown.append(CriterionScore(attribute=c.attribute, weight=round(w, 4), utility=None if s is None else round(s, 4),
                                        contribution=round(contrib, 4), property_value=rec.get(c.attribute),
                                        target=target, operator=c.operator.value))
    s_aux = aux_score(rec, mentioned or set())
    total = (1 - lambda_aux) * s_explicit + lambda_aux * s_aux
    return {"score": round(total, 4), "explicit": round(s_explicit, 4), "aux": round(s_aux, 4),
            "coverage": round(coverage, 4), "breakdown": breakdown}
