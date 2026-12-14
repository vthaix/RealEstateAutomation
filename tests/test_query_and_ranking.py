"""Kiểm thử phân tích yêu cầu (luật), trọng số, hàm tiện ích, WSM và luồng gợi ý end-to-end."""
import pytest

from realestate.kg.store import KnowledgeGraph
from realestate.query import QueryParser, RuleQueryParser, validate_parsed_query
from realestate.ranking.recommender import Recommender
from realestate.ranking.utility import check_hard, hard_utility, utility
from realestate.ranking.wsm import bonus_score, compute_weights
from realestate.schemas import (Criterion, ExtractedField, FieldStatus, Group, Operator, PreferenceLevel,
                                PropertyRecord)
from realestate.evaluation.metrics import ndcg_at_k, precision_at_k, span_prf


def crit(pq, attr):
    return next(c for c in pq.criteria if c.attribute == attr)


def test_doc_example_11_5():
    """Ví dụ mục 11.5 đề cương."""
    pq = validate_parsed_query(RuleQueryParser().parse(
        "Tôi cần một căn nhà ở Quận 3, diện tích 60 m2 thì càng tốt, phòng tắm có thể 2"))
    loc, area, bath = crit(pq, "location"), crit(pq, "area"), crit(pq, "bathrooms")
    assert loc.group == Group.HARD and loc.operator == Operator.IN_AREA and loc.target_value == "Quận 3"
    assert area.group == Group.SOFT and area.operator == Operator.APPROX and area.target_value == 60
    assert bath.group == Group.SOFT and bath.operator == Operator.UNRESOLVED and bath.needs_confirmation
    assert "property_type" not in pq.mentioned_attributes  # 'căn nhà' chung chung không phải ràng buộc


def test_hard_limits_and_priority():
    pq = validate_parsed_query(RuleQueryParser().parse(
        "căn hộ chung cư ở Hà Nội, tối đa 4 tỷ, 2 phòng ngủ, ưu tiên có ban công, hướng Đông Nam rất quan trọng"))
    price = crit(pq, "price")
    assert price.operator == Operator.LTE and price.group == Group.HARD and price.target_value == pytest.approx(4e9)
    assert crit(pq, "location").target_value == "Hà Nội"
    assert crit(pq, "property_type").target_value == ["apartment"]
    assert crit(pq, "bedrooms").group == Group.SOFT  # nêu số nhưng không có từ bắt buộc
    assert crit(pq, "feature").preference_level == PreferenceLevel.HIGH
    assert crit(pq, "direction").preference_level == PreferenceLevel.VERY_HIGH


def test_priority_level_prefers_longest_phrase():
    """'quan trọng' nằm trong 'không quan trọng lắm' không được kéo mức lên HIGH; 'bắt buộc' trong
    'không bắt buộc' không phải tín hiệu HARD."""
    p = RuleQueryParser()
    f = crit(p.parse("nhà Quận 3, có ban công không quan trọng lắm"), "feature")
    assert f.group == Group.SOFT and f.preference_level == PreferenceLevel.VERY_LOW
    f = crit(p.parse("nhà Quận 3, thang máy không bắt buộc"), "feature")
    assert f.group == Group.SOFT and f.preference_level == PreferenceLevel.VERY_LOW
    f = crit(p.parse("nhà Quận 3, ban công rất quan trọng"), "feature")
    assert f.preference_level == PreferenceLevel.VERY_HIGH


def test_bonus_points_for_unmentioned_attributes():
    rec = PropertyRecord(id="x", url="", source="t", bedrooms=6, floors=3, features=["ban_cong", "thang_may"],
                         positions=["hem"], legal_status="so_hong_rieng")
    mentioned = [Criterion(attribute="bedrooms", target_value=3, operator=Operator.GTE),
                 Criterion(attribute="feature", target_value="ban_cong", operator=Operator.HAS)]
    total, items = bonus_score(rec, mentioned)
    got = {(i.code or i.attribute): i.points for i in items}
    # phòng ngủ & ban công đã nhắc -> không cộng; hẻm = 0 điểm; số tầng 3 × 1; thang máy, sổ hồng riêng 1 × 1
    assert got == {"floors": pytest.approx(0.03), "thang_may": pytest.approx(0.01),
                   "so_hong_rieng": pytest.approx(0.01)}
    assert total == pytest.approx(0.05)
    _, items = bonus_score(rec, [])
    bed = next(i for i in items if i.attribute == "bedrooms")
    assert bed.points == pytest.approx(0.04) and bed.capped              # 6 phòng × 1, trần 4
    many = PropertyRecord(id="y", url="", source="t", bedrooms=5, bathrooms=5, floors=5, frontage=10,
                          features=["gara", "thang_may", "ho_boi", "noi_that", "san_thuong", "ban_cong"])
    assert bonus_score(many, [])[0] == pytest.approx(0.15)                # trần tổng 15 điểm


def test_bonus_breaks_ties_in_ranking():
    recs = [PropertyRecord(id="plain", url="", source="t", district="Quận 3", province="Hồ Chí Minh", area_m2=60),
            PropertyRecord(id="rich", url="", source="t", district="Quận 3", province="Hồ Chí Minh", area_m2=60,
                           floors=3, features=["ban_cong"])]
    kg = KnowledgeGraph()
    kg.add_many(recs)
    res = Recommender(kg, QueryParser(mode="rule", gazetteer=kg.gazetteer())).recommend(
        "nhà ở Quận 3, diện tích 60 m2 thì càng tốt")
    top, second = res.results
    assert top.property["id"] == "rich" and top.score == second.score
    assert top.bonus_score == pytest.approx(0.04) and top.total_score == pytest.approx(top.score + 0.04)


def test_range():
    pq = RuleQueryParser().parse("nhà Gò Vấp từ 3 đến 5 tỷ, 60-80m2")
    p = crit(pq, "price")
    assert p.operator == Operator.RANGE and p.target_min == 3e9 and p.target_max == 5e9
    a = crit(pq, "area")
    assert a.operator == Operator.RANGE and (a.target_min, a.target_max) == (60, 80)


def test_weights():
    soft = [Criterion(attribute="area", group=Group.SOFT), Criterion(attribute="bathrooms", group=Group.SOFT)]
    assert compute_weights(soft, "priority")[0] == [0.5, 0.5]  # không có tín hiệu -> cùng ƯT3
    soft[0].preference_level = PreferenceLevel.HIGH      # ƯT2 = 3
    soft[1].preference_level = PreferenceLevel.LOW       # ƯT4 = 1
    w, mode = compute_weights(soft, "priority")
    assert mode == "priority" and w == pytest.approx([3 / 4, 1 / 4])
    assert compute_weights(soft, "equal")[0] == [0.5, 0.5]


def test_hard_weights_dominate_soft():
    """'căn hộ chung cư ở Hà Nội, tối đa 4 tỷ, 2 phòng ngủ, ưu tiên có ban công' — mọi HARD cùng trọng số 5,
    ban công (SOFT, quan trọng = ƯT2) = 3 -> HARD 5/23 mỗi tiêu chí, ban công 3/23 (~13%)."""
    crits = [Criterion(attribute=a, group=Group.HARD) for a in ("location", "price", "bedrooms", "property_type")]
    crits.append(Criterion(attribute="feature", group=Group.SOFT, preference_level=PreferenceLevel.HIGH))
    w, _ = compute_weights(crits, "priority")
    assert w == pytest.approx([5 / 23] * 4 + [3 / 23])
    vh = Criterion(attribute="area", group=Group.SOFT, preference_level=PreferenceLevel.VERY_HIGH)
    assert compute_weights([crits[0], vh], "priority")[0] == pytest.approx([5 / 9, 4 / 9])  # HARD > ƯT1


def test_meeting_requirement_is_full_weight_and_exceeding_is_more():
    rec = PropertyRecord(id="x", url="", source="t", bedrooms=3, price_vnd=3.2e9, province="Hà Nội")
    need2 = Criterion(attribute="bedrooms", target_value=2, operator=Operator.GTE, group=Group.HARD)
    need3 = Criterion(attribute="bedrooms", target_value=3, operator=Operator.GTE, group=Group.HARD)
    max4 = Criterion(attribute="price", target_value=4e9, operator=Operator.LTE, group=Group.HARD)
    loc = Criterion(attribute="location", target_value="Hà Nội", operator=Operator.IN_AREA, group=Group.HARD)
    assert hard_utility(need3, rec) == 1.0                                # vừa đủ = 1× trọng số
    assert hard_utility(need2, rec) == pytest.approx(1.25)                # dư 50% × 0.5
    assert hard_utility(max4, rec) == pytest.approx(1.10)                 # rẻ hơn 20% × 0.5
    assert hard_utility(loc, rec) == 1.0                                  # HARD danh mục đạt = trọn trọng số
    big = PropertyRecord(id="y", url="", source="t", bedrooms=10)
    assert hard_utility(need2, big) == pytest.approx(1.5)                 # trần +50%
    soft = Criterion(attribute="bedrooms", target_value=2, operator=Operator.GTE)
    assert utility(soft, rec) == pytest.approx(1.25)                      # SOFT tính như HARD khi vượt
    shaky = PropertyRecord(id="z", url="", source="t", price_vnd=1.6e8,
                           fields={"price_vnd": ExtractedField(name="price_vnd", value=1.6e8,
                                                               status=FieldStatus.CONFLICT)})
    assert hard_utility(max4, shaky) == 1.0                               # dữ liệu mâu thuẫn -> không thưởng vượt


def test_utility_functions():
    rec = PropertyRecord(id="x", url="", source="t", area_m2=55, bedrooms=3, price_vnd=6e9, district="Quận 3",
                         province="Hồ Chí Minh", direction="Đông Nam")
    approx = Criterion(attribute="area", target_value=60, operator=Operator.APPROX)
    assert utility(approx, rec) == pytest.approx(1 - 5 / 12)        # δ = max(5, 0.2*60) = 12
    gte = Criterion(attribute="bedrooms", target_value=4, operator=Operator.GTE)
    assert utility(gte, rec) == pytest.approx(0.75)                 # min(1, x/t)
    lte = Criterion(attribute="price", target_value=5e9, operator=Operator.LTE)
    assert check_hard(lte, rec) is False
    near_dir = Criterion(attribute="direction", target_value=["Đông"], operator=Operator.IN_SET)
    assert utility(near_dir, rec) == 0.5                            # hướng kề nhau
    loc = Criterion(attribute="location", target_value="Q.3", operator=Operator.IN_AREA, group=Group.HARD)
    assert check_hard(loc, rec) is True
    missing = Criterion(attribute="bathrooms", target_value=2, operator=Operator.GTE)
    assert utility(missing, rec) is None and check_hard(missing, rec) is None


def _kg():
    recs = [
        PropertyRecord(id="a", url="", source="t", province="Hồ Chí Minh", district="Quận 3", area_m2=60, bathrooms=2,
                       price_vnd=9e9, property_type="house"),
        PropertyRecord(id="b", url="", source="t", province="Hồ Chí Minh", district="Quận 3", area_m2=90, bathrooms=1,
                       price_vnd=12e9, property_type="house"),
        PropertyRecord(id="c", url="", source="t", province="Hồ Chí Minh", district="Quận 3", area_m2=None,
                       price_vnd=8e9, property_type="house"),
        PropertyRecord(id="d", url="", source="t", province="Hồ Chí Minh", district="Quận 7", area_m2=60, bathrooms=2,
                       price_vnd=7e9, property_type="house"),
        PropertyRecord(id="e", url="", source="t", province="Hồ Chí Minh", district=None, area_m2=60, price_vnd=7e9),
    ]
    kg = KnowledgeGraph()
    kg.add_many(recs)
    return kg


def test_end_to_end_recommend():
    kg = _kg()
    assert kg.candidate_ids_for_locations(["Quận 3"]) == {"a", "b", "c"}
    rec = Recommender(kg, QueryParser(mode="rule", gazetteer=kg.gazetteer()))
    res = rec.recommend("Tôi cần một căn nhà ở Quận 3, diện tích 60 m2 thì càng tốt, phòng tắm 2 thì tốt")
    ids = [r.property["id"] for r in res.results]
    assert ids[0] == "a" and "d" not in ids                       # d vi phạm HARD (Quận 7)
    c = next(r for r in res.results if r.property["id"] == "c")
    assert c.coverage < 1.0                                        # thiếu diện tích/WC -> độ bao phủ thấp
    assert sum(res.weights.values()) == pytest.approx(1.0)
    assert any("Thỏa điều kiện bắt buộc" in line for line in res.results[0].explanation)


def test_only_hard_constraints_score_full():
    kg = _kg()
    res = Recommender(kg, QueryParser(mode="rule", gazetteer=kg.gazetteer())).recommend("nhà ở Quận 3")
    assert res.ranking_mode == "wsm" and all(r.score == pytest.approx(1.0) for r in res.results)  # thỏa 100%


def test_metrics():
    assert span_prf([["B-PRICE", "I-PRICE", "O"]], [["B-PRICE", "I-PRICE", "O"]])["micro"]["f1"] == 1.0
    rel = {"a": 3, "b": 0, "c": 2}
    assert precision_at_k(["a", "b", "c"], rel, 2) == 0.5
    assert ndcg_at_k(["a", "c", "b"], rel, 3) == pytest.approx(1.0)
