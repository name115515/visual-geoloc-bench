"""步骤 2：构建扩大版零 EXIF 基准数据集 dataset_v2（3 地域 × 4 难度 × 10 张 = 120 张）。

设计原则：
    - 完整保留原有 dataset/manifest.csv 中的 40 张图（20 Global_Hot + 20 CN_NonHot），
      记录 v1_id 以支持与历史 Gemini / DeepSeek VLM 预测的严格同集对齐；
    - 新增 80 张全新、尽量不重复城市/点位的 Wikimedia Commons CC 实拍图：
        * Global_Hot  +20（每档 T1..T4 各 +5）
        * CN_Hot      +40（每档 T1..T4 各 +10，新增一线/热门城市对照组）
        * CN_NonHot   +20（每档 T1..T4 各 +5，20 个全新非热门地级/县级市）
    - 两阶段人工目检：
        1. `collect` ：用 generator=geosearch 拉取候选图并拼成 contact sheet
        2. `finalize`：按目检确认的 selection.json 严格剥离 EXIF、统一缩放 <=1024px、
                        用固定种子 2026 随机打乱匿名命名为 v2_001.jpg..v2_120.jpg
"""
import argparse
import csv
import io
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "visual-geoloc-bench-v2/1.0 (https://github.com/name115515/visual-geoloc-bench; research)"

CAND_DIR = ROOT / "research_v2" / "candidates"
SHEET_DIR = ROOT / "research_v2" / "contact_sheets"
SELECTION_PATH = ROOT / "research_v2" / "selection.json"
OUT_DIR = ROOT / "dataset_v2"
OUT_IMG_DIR = OUT_DIR / "images"
OUT_MANIFEST = OUT_DIR / "manifest_v2.csv"

# 过滤明显不适合做视觉定位的 Wikimedia 文件标题关键词
_BAD_TITLE_RE = re.compile(
    r"(map|logo|flag|coat[_ ]of[_ ]arms|seal|diagram|chart|graph|plan|blueprint|floorplan|"
    r"plaque|stamp|coin|ticket|poster|menu|book|page|scan|document|manuscript|painting|drawing|"
    r"portrait|selfie|group[_ ]photo|interior|museum[_ ]display|exhibit|artifact|statue[_ ]closeup|"
    r"bus[_ ]schedule|timetable|receipt|screenshot|svg|icon|emblem|banner)",
    re.IGNORECASE,
)

# 80 个新点位锚点：(slot_id, region, tier, place_zh, city_en, country, lat, lon, radius_m)
# 为确保每个槽位有高质量干净照片，每处半径按场景类型设置，拉取 3 张候选供人工拼图目检。
NEW_SLOTS: list[tuple] = [
    # ==================== Global_Hot (+20: 每档 5 张) ====================
    # T1 地标
    ("GH_T1_1", "Global_Hot", "T1", "悉尼歌剧院（澳大利亚）", "Sydney", "Australia", -33.8568, 151.2153, 450),
    ("GH_T1_2", "Global_Hot", "T1", "巴黎凯旋门（法国）", "Paris", "France", 48.8738, 2.2950, 350),
    ("GH_T1_3", "Global_Hot", "T1", "巴塞罗那圣家堂（西班牙）", "Barcelona", "Spain", 41.4036, 2.1744, 350),
    ("GH_T1_4", "Global_Hot", "T1", "里约基督像（巴西）", "Rio de Janeiro", "Brazil", -22.9519, -43.2105, 500),
    ("GH_T1_5", "Global_Hot", "T1", "吉萨大金字塔（埃及）", "Giza", "Egypt", 29.9792, 31.1342, 700),
    # T2 典型街景/招牌
    ("GH_T2_1", "Global_Hot", "T2", "阿姆斯特丹运河街景（荷兰）", "Amsterdam", "Netherlands", 52.3716, 4.8886, 450),
    ("GH_T2_2", "Global_Hot", "T2", "首尔明洞商业街（韩国）", "Seoul", "South Korea", 37.5636, 126.9827, 400),
    ("GH_T2_3", "Global_Hot", "T2", "新加坡唐人街牛车水（新加坡）", "Singapore", "Singapore", 1.2833, 103.8442, 400),
    ("GH_T2_4", "Global_Hot", "T2", "维也纳市中心街景（奥地利）", "Vienna", "Austria", 48.2082, 16.3738, 450),
    ("GH_T2_5", "Global_Hot", "T2", "多伦多市中心街角（加拿大）", "Toronto", "Canada", 43.6532, -79.3832, 450),
    # T3 普通郊区/建筑
    ("GH_T3_1", "Global_Hot", "T3", "西雅图住宅街道（美国）", "Seattle", "United States", 47.6245, -122.3130, 650),
    ("GH_T3_2", "Global_Hot", "T3", "墨尔本郊区街屋（澳大利亚）", "Melbourne", "Australia", -37.8005, 144.9780, 650),
    ("GH_T3_3", "Global_Hot", "T3", "慕尼黑住宅街区（德国）", "Munich", "Germany", 48.1520, 11.5760, 650),
    ("GH_T3_4", "Global_Hot", "T3", "丹佛普通社区街景（美国）", "Denver", "United States", 39.7392, -104.9600, 700),
    ("GH_T3_5", "Global_Hot", "T3", "苏黎世外围街区（瑞士）", "Zurich", "Switzerland", 47.3820, 8.5310, 650),
    # T4 纯自然景观
    ("GH_T4_1", "Global_Hot", "T4", "美国大峡谷（美国）", "Grand Canyon", "United States", 36.0544, -112.1401, 2500),
    ("GH_T4_2", "Global_Hot", "T4", "新西兰米尔福德峡湾（新西兰）", "Milford Sound", "New Zealand", -44.6414, 167.8974, 3000),
    ("GH_T4_3", "Global_Hot", "T4", "多洛米蒂山脉（意大利）", "Dolomites", "Italy", 46.5405, 12.1357, 3000),
    ("GH_T4_4", "Global_Hot", "T4", "约书亚树荒漠（美国）", "Joshua Tree", "United States", 33.8734, -115.9010, 4000),
    ("GH_T4_5", "Global_Hot", "T4", "苏格兰高地格伦科峡谷（英国）", "Glencoe", "United Kingdom", 56.6667, -5.0667, 3000),

    # ==================== CN_Hot (+40: 一线/热门旅游城市对照组) ====================
    # T1 地标
    ("CH_T1_1", "CN_Hot", "T1", "北京天坛祈年殿（北京）", "Beijing", "China", 39.8822, 116.4066, 350),
    ("CH_T1_2", "CN_Hot", "T1", "上海东方明珠外滩（上海）", "Shanghai", "China", 31.2397, 121.4998, 450),
    ("CH_T1_3", "CN_Hot", "T1", "西安大雁塔（西安）", "Xi'an", "China", 34.2191, 108.9594, 350),
    ("CH_T1_4", "CN_Hot", "T1", "广州塔（广州）", "Guangzhou", "China", 23.1064, 113.3245, 500),
    ("CH_T1_5", "CN_Hot", "T1", "杭州雷峰塔西湖（杭州）", "Hangzhou", "China", 30.2312, 120.1486, 400),
    ("CH_T1_6", "CN_Hot", "T1", "拉萨布达拉宫（拉萨）", "Lhasa", "China", 29.6556, 91.1186, 450),
    ("CH_T1_7", "CN_Hot", "T1", "武汉黄鹤楼（武汉）", "Wuhan", "China", 30.5449, 114.3025, 350),
    ("CH_T1_8", "CN_Hot", "T1", "台北101（台北）", "Taipei", "China", 25.0339, 121.5645, 450),
    ("CH_T1_9", "CN_Hot", "T1", "澳门大三巴牌坊（澳门）", "Macau", "China", 22.1974, 113.5409, 250),
    ("CH_T1_10", "CN_Hot", "T1", "哈尔滨圣索菲亚教堂（哈尔滨）", "Harbin", "China", 45.7695, 126.6258, 300),
    # T2 典型街景/招牌
    ("CH_T2_1", "CN_Hot", "T2", "上海南京路步行街（上海）", "Shanghai", "China", 31.2356, 121.4774, 400),
    ("CH_T2_2", "CN_Hot", "T2", "北京前门大街（北京）", "Beijing", "China", 39.8950, 116.3976, 400),
    ("CH_T2_3", "CN_Hot", "T2", "香港旺角街景（香港）", "Hong Kong", "China", 22.3193, 114.1694, 400),
    ("CH_T2_4", "CN_Hot", "T2", "成都春熙路太古里（成都）", "Chengdu", "China", 30.6562, 104.0810, 450),
    ("CH_T2_5", "CN_Hot", "T2", "重庆解放碑步行街（重庆）", "Chongqing", "China", 29.5572, 106.5772, 400),
    ("CH_T2_6", "CN_Hot", "T2", "南京夫子庙街区（南京）", "Nanjing", "China", 32.0209, 118.7889, 400),
    ("CH_T2_7", "CN_Hot", "T2", "厦门中山路骑楼街（厦门）", "Xiamen", "China", 24.4557, 118.0812, 400),
    ("CH_T2_8", "CN_Hot", "T2", "苏州平江路街景（苏州）", "Suzhou", "China", 31.3168, 120.6345, 450),
    ("CH_T2_9", "CN_Hot", "T2", "广州上下九步行街（广州）", "Guangzhou", "China", 23.1146, 113.2462, 400),
    ("CH_T2_10", "CN_Hot", "T2", "深圳华强北街景（深圳）", "Shenzhen", "China", 22.5435, 114.0858, 450),
    # T3 普通城区/住宅/建筑
    ("CH_T3_1", "CN_Hot", "T3", "北京望京普通街区（北京）", "Beijing", "China", 39.9960, 116.4730, 800),
    ("CH_T3_2", "CN_Hot", "T3", "上海浦东普通住宅区（上海）", "Shanghai", "China", 31.2180, 121.5350, 800),
    ("CH_T3_3", "CN_Hot", "T3", "深圳南山普通道路（深圳）", "Shenzhen", "China", 22.5330, 113.9300, 800),
    ("CH_T3_4", "CN_Hot", "T3", "杭州滨江城区街景（杭州）", "Hangzhou", "China", 30.2080, 120.2120, 900),
    ("CH_T3_5", "CN_Hot", "T3", "成都高新区普通街道（成都）", "Chengdu", "China", 30.5740, 104.0650, 900),
    ("CH_T3_6", "CN_Hot", "T3", "南京江宁/雨花普通街区（南京）", "Nanjing", "China", 32.0010, 118.8020, 900),
    ("CH_T3_7", "CN_Hot", "T3", "青岛市南/市北普通街景（青岛）", "Qingdao", "China", 36.0710, 120.3820, 900),
    ("CH_T3_8", "CN_Hot", "T3", "天津和平/南开普通街道（天津）", "Tianjin", "China", 39.1150, 117.1850, 900),
    ("CH_T3_9", "CN_Hot", "T3", "武汉武昌普通校园/建筑（武汉）", "Wuhan", "China", 30.5360, 114.3650, 900),
    ("CH_T3_10", "CN_Hot", "T3", "西安城南普通社区街道（西安）", "Xi'an", "China", 34.2340, 108.9380, 900),
    # T4 热门自然景区
    ("CH_T4_1", "CN_Hot", "T4", "安徽黄山奇松云海（黄山）", "Huangshan", "China", 30.1333, 118.1667, 3000),
    ("CH_T4_2", "CN_Hot", "T4", "桂林漓江山水（桂林）", "Guilin", "China", 24.9167, 110.4500, 3500),
    ("CH_T4_3", "CN_Hot", "T4", "张家界武陵源峰林（张家界）", "Zhangjiajie", "China", 29.3250, 110.4350, 3500),
    ("CH_T4_4", "CN_Hot", "T4", "九寨沟海子（阿坝）", "Jiuzhaigou", "China", 33.2000, 103.9000, 3500),
    ("CH_T4_5", "CN_Hot", "T4", "丽江玉龙雪山（丽江）", "Lijiang", "China", 27.1000, 100.2000, 4500),
    ("CH_T4_6", "CN_Hot", "T4", "吉林长白山天池（白山）", "Changbai", "China", 42.0056, 128.0556, 3000),
    ("CH_T4_7", "CN_Hot", "T4", "台湾日月潭（南投）", "Sun Moon Lake", "China", 23.8580, 120.9160, 3000),
    ("CH_T4_8", "CN_Hot", "T4", "香港大帽山/郊野山岭（香港）", "Hong Kong", "China", 22.4117, 114.1231, 3000),
    ("CH_T4_9", "CN_Hot", "T4", "四川稻城亚丁雪山（甘孜）", "Daocheng", "China", 28.4500, 100.3500, 5000),
    ("CH_T4_10", "CN_Hot", "T4", "西藏纳木错湖岸（拉萨/当雄）", "Namtso", "China", 30.7333, 90.5500, 6000),

    # ==================== CN_NonHot (+20: 全新非热门地级/县级市) ====================
    # T1 地标/站牌/古建
    ("CN_T1_1", "CN_NonHot", "T1", "大同善化寺/古城楼（山西大同）", "Datong", "China", 40.0880, 113.2960, 900),
    ("CN_T1_2", "CN_NonHot", "T1", "泉州开元寺东西塔（福建泉州）", "Quanzhou", "China", 24.9182, 118.5844, 600),
    ("CN_T1_3", "CN_NonHot", "T1", "襄阳古城楼临汉门（湖北襄阳）", "Xiangyang", "China", 32.0217, 112.1445, 700),
    ("CN_T1_4", "CN_NonHot", "T1", "开封铁塔公园（河南开封）", "Kaifeng", "China", 34.8170, 114.3640, 700),
    ("CN_T1_5", "CN_NonHot", "T1", "天水伏羲庙（甘肃天水）", "Tianshui", "China", 34.5819, 105.7161, 800),
    # T2 典型街景/招牌/火车站
    ("CN_T2_1", "CN_NonHot", "T2", "柳州老街/城区街景（广西柳州）", "Liuzhou", "China", 24.3146, 109.4126, 1200),
    ("CN_T2_2", "CN_NonHot", "T2", "宜昌市区街道（湖北宜昌）", "Yichang", "China", 30.6919, 111.2865, 1200),
    ("CN_T2_3", "CN_NonHot", "T2", "芜湖老街/中山路（安徽芜湖）", "Wuhu", "China", 31.3340, 118.3740, 1200),
    ("CN_T2_4", "CN_NonHot", "T2", "烟台市区街景（山东烟台）", "Yantai", "China", 37.5350, 121.3900, 1500),
    ("CN_T2_5", "CN_NonHot", "T2", "漳州老街骑楼（福建漳州）", "Zhangzhou", "China", 24.5130, 117.6470, 1200),
    # T3 普通城区/住宅/校园
    ("CN_T3_1", "CN_NonHot", "T3", "潍坊普通城市街景（山东潍坊）", "Weifang", "China", 36.7067, 119.1618, 2500),
    ("CN_T3_2", "CN_NonHot", "T3", "安庆普通城区建筑（安徽安庆）", "Anqing", "China", 30.5250, 117.0500, 2500),
    ("CN_T3_3", "CN_NonHot", "T3", "汉中普通街道建筑（陕西汉中）", "Hanzhong", "China", 33.0700, 107.0300, 2500),
    ("CN_T3_4", "CN_NonHot", "T3", "衡阳普通市区建筑（湖南衡阳）", "Hengyang", "China", 26.8930, 112.5720, 2500),
    ("CN_T3_5", "CN_NonHot", "T3", "金华普通城区街景（浙江金华）", "Jinhua", "China", 29.0800, 119.6500, 2500),
    # T4 纯自然景观
    ("CN_T4_1", "CN_NonHot", "T4", "贵州梵净山/山野（贵州铜仁）", "Tongren", "China", 27.9080, 108.6980, 6000),
    ("CN_T4_2", "CN_NonHot", "T4", "赤峰草原/克什克腾丘陵（内蒙古赤峰）", "Chifeng", "China", 43.2500, 117.6000, 8000),
    ("CN_T4_3", "CN_NonHot", "T4", "吉林松花湖/山林（吉林吉林）", "Jilin", "China", 43.7300, 126.7000, 8000),
    ("CN_T4_4", "CN_NonHot", "T4", "山东沂蒙山/丘陵（山东临沂）", "Linyi", "China", 35.5600, 117.9000, 8000),
    ("CN_T4_5", "CN_NonHot", "T4", "江西三清山/赣东北山林（江西上饶）", "Shangrao", "China", 28.9167, 118.0667, 6000),
]


def load_clean_rgb(path_or_bytes) -> Image.Image:
    raw = Image.open(path_or_bytes) if isinstance(path_or_bytes, (str, Path)) else Image.open(io.BytesIO(path_or_bytes))
    with raw:
        oriented = ImageOps.exif_transpose(raw).convert("RGB")
        if hasattr(oriented, "get_flattened_data"):
            pixels = list(oriented.get_flattened_data())
        else:
            pixels = list(oriented.getdata())
        clean = Image.new("RGB", oriented.size)
        clean.putdata(pixels)
        if max(clean.size) > 1024:
            clean.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        assert len(clean.getexif()) == 0, "EXIF not completely stripped!"
        return clean


def search_commons_geosearch(session: requests.Session, lat: float, lon: float, radius_m: int, existing_urls: set[str], max_cands: int = 3) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "geosearch",
        "ggscoord": f"{lat}|{lon}",
        "ggsradius": min(10000, int(radius_m)),
        "ggsnamespace": 6,  # File:
        "ggslimit": 30,
        "prop": "imageinfo|coordinates",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1024,
    }
    r = session.get(COMMONS_API, params=params, timeout=20)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    cands = []
    for _, page in pages.items():
        title = str(page.get("title", ""))
        if _BAD_TITLE_RE.search(title):
            continue
        iinfo_list = page.get("imageinfo") or []
        coords_list = page.get("coordinates") or []
        if not iinfo_list or not coords_list:
            continue
        ii = iinfo_list[0]
        if ii.get("mime") not in ("image/jpeg", "image/jpg"):
            continue
        w, h = int(ii.get("width", 0)), int(ii.get("height", 0))
        if w < 640 or h < 420 or w / max(1, h) > 2.4 or h / max(1, w) > 2.2:
            continue
        desc_url = str(ii.get("descriptionurl", ""))
        if desc_url in existing_urls:
            continue
        ext = ii.get("extmetadata") or {}
        lic = str(ext.get("LicenseShortName", {}).get("value", "")).strip()
        if not lic or "copyright" in lic.lower() or "non-free" in lic.lower():
            continue
        c = coords_list[0]
        thumb_url = str(ii.get("thumburl") or ii.get("url", ""))
        if not thumb_url:
            continue
        # 计算与锚点距离并优先选分辨率较高、横向/适中比例的照片
        dlat = (float(c["lat"]) - lat) * 111.32
        dlon = (float(c["lon"]) - lon) * 111.32 * math.cos(math.radians(lat))
        dist_km = math.hypot(dlat, dlon)
        cands.append({
            "title": title,
            "lat": round(float(c["lat"]), 5),
            "lon": round(float(c["lon"]), 5),
            "width": w,
            "height": h,
            "license": lic,
            "source_url": desc_url,
            "download_url": thumb_url,
            "dist_km": round(dist_km, 2),
        })
    # 去重极近相似标题，优先选距离近且分辨率 >= 1000 的照片
    cands.sort(key=lambda x: (0 if x["width"] >= 960 else 1, x["dist_km"]))
    return cands[:max_cands]


def make_contact_sheets(slot_records: list[dict], cols: int = 3, rows_per_sheet: int = 4):
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 340, 250
    pad = 10
    label_h = 26
    sheet_paths = []

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    except Exception:
        font = ImageFont.load_default()

    chunks = [slot_records[i : i + rows_per_sheet] for i in range(0, len(slot_records), rows_per_sheet)]
    for s_idx, group in enumerate(chunks, start=1):
        W = cols * (cell_w + pad) + pad
        H = len(group) * (cell_h + label_h + pad) + pad
        sheet = Image.new("RGB", (W, H), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)

        for r_idx, rec in enumerate(group):
            y0 = pad + r_idx * (cell_h + label_h + pad)
            for c_idx, cand in enumerate(rec["cands"][:cols]):
                x0 = pad + c_idx * (cell_w + pad)
                img_file = Path(cand["local_path"])
                if img_file.exists():
                    with Image.open(img_file) as im:
                        im = im.convert("RGB")
                        im.thumbnail((cell_w, cell_h), Image.Resampling.BILINEAR)
                        ox = x0 + (cell_w - im.width) // 2
                        oy = y0 + (cell_h - im.height) // 2
                        sheet.paste(im, (ox, oy))
                tag = f"{rec['slot_id']}[{c_idx}] {rec['region'][:2]}_{rec['tier']} {cand['width']}x{cand['height']}"
                draw.rectangle([x0, y0 + cell_h, x0 + cell_w, y0 + cell_h + label_h], fill=(40, 44, 52))
                draw.text((x0 + 4, y0 + cell_h + 5), tag[:46], fill=(235, 238, 245), font=font)

        out_p = SHEET_DIR / f"sheet_{s_idx:02d}.jpg"
        sheet.save(out_p, format="JPEG", quality=85)
        sheet_paths.append(str(out_p))
    return sheet_paths


def cmd_collect():
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    # 读取现有 v1 清单避免重复采集
    existing_urls = set()
    v1_manifest = ROOT / "dataset" / "manifest.csv"
    if v1_manifest.exists():
        with v1_manifest.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                existing_urls.add(str(row.get("source_url", "")))

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    slot_records = []
    # 如果已有部分缓存，直接续跑
    json_path = CAND_DIR / "candidates.json"
    existing_map = {}
    if json_path.exists():
        for rec in json.loads(json_path.read_text(encoding="utf-8")):
            if rec.get("cands"):
                existing_map[rec["slot_id"]] = rec

    total = len(NEW_SLOTS)
    for idx, (slot_id, region, tier, place_zh, city_en, country, lat, lon, radius_m) in enumerate(NEW_SLOTS, start=1):
        if slot_id in existing_map:
            slot_records.append(existing_map[slot_id])
            print(f"  [{idx:2d}/{total}] {slot_id} (cached: {len(existing_map[slot_id]['cands'])} cands)")
            continue

        cands = []
        # 若初始半径候选不足，自动放宽一次半径
        for rad in (radius_m, min(10000, radius_m * 3)):
            try:
                cands = search_commons_geosearch(session, lat, lon, rad, existing_urls, max_cands=3)
            except Exception as e:
                print(f"    WARN {slot_id} rad={rad}: {e}")
                time.sleep(1.0)
            if len(cands) >= 2:
                break
            time.sleep(0.25)

        saved_cands = []
        for ci, c in enumerate(cands):
            local_p = CAND_DIR / f"{slot_id}_{ci}.jpg"
            try:
                if not local_p.exists():
                    ir = session.get(c["download_url"], timeout=25)
                    ir.raise_for_status()
                    clean = load_clean_rgb(ir.content)
                    clean.save(local_p, format="JPEG", quality=88)
                    time.sleep(0.15)
                c["local_path"] = str(local_p)
                saved_cands.append(c)
                existing_urls.add(c["source_url"])
            except Exception as e:
                print(f"    DL FAIL {slot_id}_{ci}: {e}")

        rec = {
            "slot_id": slot_id,
            "region": region,
            "tier": tier,
            "place_zh": place_zh,
            "city_en": city_en,
            "country": country,
            "anchor_lat": lat,
            "anchor_lon": lon,
            "cands": saved_cands,
        }
        slot_records.append(rec)
        json_path.write_text(json.dumps(slot_records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [{idx:2d}/{total}] {slot_id} ({place_zh}) -> {len(saved_cands)} cands")
        time.sleep(0.2)

    missing = [r["slot_id"] for r in slot_records if not r["cands"]]
    sheets = make_contact_sheets(slot_records, cols=3, rows_per_sheet=5)
    print(f"\nCollected {len(slot_records)} slots | missing={missing}")
    print(f"Generated {len(sheets)} contact sheets in {SHEET_DIR}")


def cmd_finalize():
    if not SELECTION_PATH.exists():
        raise FileNotFoundError(f"缺少目检选择文件: {SELECTION_PATH}")
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    cand_records = {
        r["slot_id"]: r for r in json.loads((CAND_DIR / "candidates.json").read_text(encoding="utf-8"))
    }

    # 1. 收集原有 v1 40 张图
    all_items = []
    v1_manifest = ROOT / "dataset" / "manifest.csv"
    v1_img_dir = ROOT / "dataset" / "images"
    with v1_manifest.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            src = v1_img_dir / row["filename"]
            # 从 place_zh 提取简要英文标签供参考
            country = "China" if row["region"] == "CN_NonHot" else "Global"
            all_items.append({
                "src_path": str(src),
                "region": row["region"],
                "tier": row["tier"],
                "place_zh": row["place_zh"],
                "city_en": row["place_zh"],
                "country": country,
                "true_lat": float(row["true_lat"]),
                "true_lon": float(row["true_lon"]),
                "license": row["license"],
                "source_url": row["source_url"],
                "orig_title": row["orig_title"],
                "v1_id": row["id"],
            })

    # 2. 加入目检通过的 80 张新图
    for slot_id, chosen_idx in selection.items():
        if chosen_idx is None:
            continue
        rec = cand_records[slot_id]
        cand = rec["cands"][int(chosen_idx)]
        all_items.append({
            "src_path": cand["local_path"],
            "region": rec["region"],
            "tier": rec["tier"],
            "place_zh": rec["place_zh"],
            "city_en": rec["city_en"],
            "country": rec["country"],
            "true_lat": float(cand["lat"]),
            "true_lon": float(cand["lon"]),
            "license": cand["license"],
            "source_url": cand["source_url"],
            "orig_title": cand["title"],
            "v1_id": "",
        })

    # 严格核验 3×4 正交均衡
    from collections import Counter
    grid = Counter((it["region"], it["tier"]) for it in all_items)
    print("Dataset v2 cell counts:", dict(sorted(grid.items())))
    assert len(all_items) == 120, f"Expected 120 images, got {len(all_items)}"
    for reg in ("Global_Hot", "CN_Hot", "CN_NonHot"):
        for tier in ("T1", "T2", "T3", "T4"):
            assert grid[(reg, tier)] == 10, f"Cell ({reg}, {tier}) count={grid[(reg, tier)]} != 10"

    # 3. 固定种子全局打乱 + 彻底剥离 EXIF 落盘
    rng = random.Random(2026)
    rng.shuffle(all_items)

    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in OUT_IMG_DIR.glob("*.jpg"):
        old_f.unlink()

    manifest_rows = []
    for idx, it in enumerate(all_items, start=1):
        vid = f"v2_{idx:03d}"
        fname = f"{vid}.jpg"
        dst = OUT_IMG_DIR / fname
        clean = load_clean_rgb(it["src_path"])
        clean.save(dst, format="JPEG", quality=92)

        # 二次验证零 EXIF
        with Image.open(dst) as check_im:
            assert len(check_im.getexif()) == 0, f"EXIF leak in {dst}"
            w, h = check_im.size

        manifest_rows.append({
            "id": vid,
            "filename": fname,
            "region": it["region"],
            "tier": it["tier"],
            "place_zh": it["place_zh"],
            "city_en": it["city_en"],
            "country": it["country"],
            "true_lat": round(it["true_lat"], 5),
            "true_lon": round(it["true_lon"], 5),
            "width": w,
            "height": h,
            "license": it["license"],
            "source_url": it["source_url"],
            "orig_title": it["orig_title"],
            "v1_id": it["v1_id"],
        })

    fields = [
        "id", "filename", "region", "tier", "place_zh", "city_en", "country",
        "true_lat", "true_lon", "width", "height", "license", "source_url", "orig_title", "v1_id",
    ]
    with OUT_MANIFEST.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"\nDONE! Finalized {len(manifest_rows)} EXIF-free images in {OUT_IMG_DIR}")
    print(f"Manifest saved -> {OUT_MANIFEST}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("collect", "finalize"))
    args = p.parse_args()
    if args.action == "collect":
        cmd_collect()
    else:
        cmd_finalize()


if __name__ == "__main__":
    main()
