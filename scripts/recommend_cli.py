"""Gợi ý từ dòng lệnh.

    python scripts/recommend_cli.py "Tôi cần một căn nhà ở Quận 3, diện tích 60 m2 thì càng tốt, phòng tắm có thể 2"
    python scripts/recommend_cli.py --parser rule --weighting equal "căn hộ Hà Nội tối đa 4 tỷ, 2 phòng ngủ"
"""
import argparse
import json

import _bootstrap  # noqa: F401

from realestate.ranking.explain import ATTR_VI, fmt_value, fmt_vnd
from realestate.ranking.recommender import build_recommender

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--parser", choices=["auto", "llm", "rule"], default=None)
    ap.add_argument("--weighting", choices=["equal", "priority"], default=None)
    ap.add_argument("--lambda-aux", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rec = build_recommender()
    res = rec.recommend(args.query, top_k=args.top, weighting=args.weighting, lambda_aux=args.lambda_aux,
                        parser_mode=args.parser)
    if args.json:
        print(res.model_dump_json(indent=2))
        raise SystemExit
    print(f"\n== Tiêu chí (parser={res.parsed_query.parser}, trọng số={res.weighting}) ==")
    for c in res.parsed_query.criteria:
        print(f"  [{c.group.value:4}] {c.attribute:14} {c.operator.value:10} {c.target_value!s:>20} "
              f"min={c.target_min} max={c.target_max} level={c.preference_level and c.preference_level.value} "
              f"conf={c.confidence}{'  (cần xác nhận)' if c.needs_confirmation else ''}")
    print("  weights:", json.dumps(res.weights, ensure_ascii=False))
    for n in dict.fromkeys(res.notes + res.parsed_query.warnings):
        print("  !", n)
    print(f"\n== {res.total_passed_hard}/{res.total_candidates} tin thỏa điều kiện bắt buộc ==")
    def pts(v: float) -> str:
        return f"{v * 100:.1f}"

    for i, r in enumerate(res.results, 1):
        p = r.property
        cond = "—" if r.score is None else f"{pts(r.score)}% (cov {r.coverage:.2f})"
        print(f"\n{i}. [tổng {pts(r.total_score)} = điều kiện {cond} + cộng {pts(r.bonus_score)}] {p.get('title')}"
              f"\n   {p.get('district')}, {p.get('province')} | "
              f"{fmt_vnd(p.get('price_vnd'))} | {p.get('area_m2')} m2 | {p.get('url')}")
        left = [f"[{b.group[:1]}] {ATTR_VI.get(b.attribute, b.attribute)}: {fmt_value(b.attribute, b.property_value)} "
                + ("(thiếu dữ liệu)" if b.utility is None else f"{pts(b.utility)}%")
                + f" → {pts(b.contribution)}/{pts(b.weight)}" for b in r.breakdown]
        right = [f"{b.label}: {'có' if b.code else f'{b.quantity:g}'} × {pts(b.unit_points)} = {pts(b.points)}"
                 + (" (trần)" if b.capped else "") for b in r.bonus_breakdown]
        print(f"    {'ĐIỀU KIỆN ([H]ARD/[S]OFT: mức đạt → điểm/trọng số)':<62} | ĐIỂM CỘNG")
        for k in range(max(len(left), len(right), 1)):
            a = left[k] if k < len(left) else ("(không có)" if k == 0 else "")
            b = right[k] if k < len(right) else ("(không có)" if k == 0 else "")
            print(f"    {a:<62} | {b}")
        for line in r.explanation:
            print("   ", line)
    if res.insufficient_data:
        print(f"\n(+ {len(res.insufficient_data)} tin chưa đủ dữ liệu để xác minh điều kiện bắt buộc)")
