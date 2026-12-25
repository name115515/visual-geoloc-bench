"""补采 12 个废图/错档槽位，并生成补采联系表供目检。"""
import csv
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research_v2"))

from build_dataset_v2 import (
    CAND_DIR,
    SHEET_DIR,
    USER_AGENT,
    load_clean_rgb,
    make_contact_sheets,
    search_commons_geosearch,
)

# (slot_id, region, tier, place_zh, city_en, country, lat, lon, radius_m)
REFETCH_SLOTS = [
    ("GH_T2_5", "Global_Hot", "T2", "多伦多市中心街景（加拿大）", "Toronto", "Canada", 43.6500, -79.3870, 500),
    ("GH_T4_1", "Global_Hot", "T4", "美国大峡谷南缘（美国）", "Grand Canyon", "United States", 36.0619, -112.1076, 8000),
    ("CH_T2_3", "CN_Hot", "T2", "香港油尖旺商业街景（香港）", "Hong Kong", "China", 22.3049, 114.1718, 450),
    ("CH_T2_8", "CN_Hot", "T2", "苏州观前街商业街（苏州）", "Suzhou", "China", 31.3125, 120.6250, 400),
    ("CH_T2_9", "CN_Hot", "T2", "广州北京路步行街（广州）", "Guangzhou", "China", 23.1245, 113.2688, 400),
    ("CH_T3_1", "CN_Hot", "T3", "北京海淀普通城区道路（北京）", "Beijing", "China", 39.9620, 116.3200, 900),
    ("CH_T4_6", "CN_Hot", "T4", "新疆喀纳斯湖山景（阿勒泰）", "Kanas", "China", 48.7200, 87.0150, 8000),
    ("CH_T4_8", "CN_Hot", "T4", "云南普达措/香格里拉湖林（迪庆）", "Shangri-La", "China", 27.8260, 99.9580, 9000),
    ("CN_T2_4", "CN_NonHot", "T2", "洛阳老城十字街/街景（河南洛阳）", "Luoyang", "China", 34.6820, 112.4630, 700),
    ("CN_T2_5", "CN_NonHot", "T2", "株洲市区街道（湖南株洲）", "Zhuzhou", "China", 27.8350, 113.1330, 1500),
    ("CN_T4_2", "CN_NonHot", "T4", "内蒙古呼伦贝尔草原（内蒙古）", "Hulunbuir", "China", 49.3000, 119.5000, 10000),
    ("CN_T4_4", "CN_NonHot", "T4", "贵州黄果树/喀斯特河谷（贵州安顺）", "Anshun", "China", 25.9900, 105.6660, 8000),
]


def main():
    json_path = CAND_DIR / "candidates.json"
    records = json.loads(json_path.read_text(encoding="utf-8"))
    rec_map = {r["slot_id"]: r for r in records}

    existing_urls = set()
    v1_manifest = ROOT / "dataset" / "manifest.csv"
    if v1_manifest.exists():
        with v1_manifest.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                existing_urls.add(str(row.get("source_url", "")))

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    refetched = []
    for slot_id, region, tier, place_zh, city_en, country, lat, lon, radius_m in REFETCH_SLOTS:
        cands = []
        for rad in (radius_m, 10000):
            try:
                cands = search_commons_geosearch(session, lat, lon, rad, existing_urls, max_cands=3)
            except Exception as e:
                print(f"  WARN {slot_id} rad={rad}: {e}")
                time.sleep(1.0)
            if len(cands) >= 2:
                break
            time.sleep(0.2)

        saved = []
        for ci, c in enumerate(cands):
            lp = CAND_DIR / f"{slot_id}_r{ci}.jpg"
            try:
                ir = session.get(c["download_url"], timeout=25)
                ir.raise_for_status()
                clean = load_clean_rgb(ir.content)
                clean.save(lp, format="JPEG", quality=88)
                c["local_path"] = str(lp)
                saved.append(c)
                existing_urls.add(c["source_url"])
                time.sleep(0.1)
            except Exception as e:
                print(f"  DL FAIL {slot_id}_r{ci}: {e}")

        new_rec = {
            "slot_id": slot_id,
            "region": region,
            "tier": tier,
            "place_zh": place_zh,
            "city_en": city_en,
            "country": country,
            "anchor_lat": lat,
            "anchor_lon": lon,
            "cands": saved,
        }
        rec_map[slot_id] = new_rec
        refetched.append(new_rec)
        print(f"  REFETCH {slot_id} ({place_zh}) -> {len(saved)} cands")

    # 保存更新后的 candidates.json 并生成补采拼图
    updated = [rec_map[r["slot_id"]] for r in records]
    json_path.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")

    # 单独生成 refetch_sheet_*.jpg
    orig_dir = SHEET_DIR
    import build_dataset_v2
    ref_dir = ROOT / "research_v2" / "contact_sheets_refetch"
    build_dataset_v2.SHEET_DIR = ref_dir
    sheets = make_contact_sheets(refetched, cols=3, rows_per_sheet=4)
    print("Refetch sheets:", sheets)


if __name__ == "__main__":
    main()
