"""Kiểm tra hợp lệ (mục 10.4-10.5). Ngưỡng lấy từ extraction_rules.json -> validation.

Giá trị bất thường KHÔNG bị sửa; chỉ đổi trạng thái sang NEEDS_REVIEW và ghi cảnh báo.
"""
from __future__ import annotations

from ..rules.loader import RuleSet, load_extraction_rules
from ..schemas import FieldStatus, PropertyRecord


def validate_record(rec: PropertyRecord, rules: RuleSet | None = None) -> PropertyRecord:
    rules = rules or load_extraction_rules()
    ranges: dict[str, list[float]] = rules["validation"]["ranges"]

    for f, (lo, hi) in ranges.items():
        key = f
        if f == "rent_price_vnd":
            if rec.transaction_type != "rent":
                continue
            key = "price_vnd"
        elif f == "price_vnd" and rec.transaction_type == "rent":
            continue
        v = getattr(rec, key, None)
        if v is None:
            continue
        if not (lo <= v <= hi):
            rec.warnings.append(f"{key}={v} ngoài miền hợp lệ [{lo}, {hi}]")
            if key in rec.fields:
                rec.fields[key].status = FieldStatus.NEEDS_REVIEW
                rec.fields[key].note = "Giá trị ngoài miền hợp lệ"

    # Diện tích theo loại hình (căn hộ 525.400 m² là sai diện tích, không phải sai giá)
    area_lo, area_hi = rules["validation"].get("area_m2_by_type", {}).get(rec.property_type, [0, float("inf")])
    if rec.area_m2 and not (area_lo <= rec.area_m2 <= area_hi):
        rec.warnings.append(f"Diện tích {rec.area_m2:g} m2 bất thường với loại hình {rec.property_type}")
        if "area_m2" in rec.fields:
            rec.fields["area_m2"].status = FieldStatus.NEEDS_REVIEW
            rec.fields["area_m2"].note = "Diện tích ngoài miền hợp lý của loại hình"

    # Nhất quán giá - diện tích (chỉ kiểm tra, không tự sửa)
    if rec.price_vnd and rec.area_m2 and rec.transaction_type != "rent":
        ppm = rec.price_vnd / rec.area_m2
        by_type = rules["validation"].get("price_per_m2_by_type", {})
        lo, hi = by_type.get(rec.property_type) or ranges.get("price_per_m2_vnd", [0, float("inf")])
        if not (lo <= ppm <= hi):
            rec.warnings.append(f"Đơn giá {ppm:,.0f} VND/m2 bất thường -> cần kiểm tra giá hoặc diện tích")
            pair = [rec.fields.get(k) for k in ("price_vnd", "area_m2")]
            # Đã biết trường nào sai (vượt miền ở trên) -> chỉ trường đó chịu; chưa biết -> nghi cả hai.
            # Kể cả trường đang CONFLICT (vd header ghi 160 triệu, nội dung ghi 12,9 tỷ): giá trị đang giữ đã vô lý
            # thì không được coi là thỏa điều kiện giá bắt buộc. Phương án khác vẫn nằm trong `alternatives`.
            if not any(f is not None and f.status == FieldStatus.NEEDS_REVIEW for f in pair):
                for f in pair:
                    if f is None:
                        continue
                    if f.status == FieldStatus.CONFLICT:
                        f.note = ((f.note or "") + " Xung đột + đơn giá/m² bất thường.").strip()
                    f.status = FieldStatus.NEEDS_REVIEW
        if rec.price_per_m2_vnd is None:
            rec.price_per_m2_vnd = round(ppm)

    if rec.bathrooms and rec.bedrooms and rec.bathrooms > rec.bedrooms * 3:
        rec.warnings.append("Số WC lớn bất thường so với số phòng ngủ")
    if rec.frontage_m and rec.length_m and rec.area_m2:
        prod = rec.frontage_m * rec.length_m
        if prod > rec.area_m2 * 3 or prod < rec.area_m2 / 10:
            rec.warnings.append("Kích thước ngang x dài không khớp diện tích")
    for f in rec.fields.values():
        if f.status == FieldStatus.CONFLICT:
            rec.warnings.append(f"Xung đột giá trị ở trường {f.name}: giữ {f.value}, phương án khác {[a.get('value') for a in f.alternatives]}")
    return rec
