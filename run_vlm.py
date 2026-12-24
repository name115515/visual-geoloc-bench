import base64
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SYSTEM_PROMPT = (
    "You are an expert visual geo-localization assistant. "
    "Given ONLY the image pixels, estimate the most likely capture location on Earth. "
    "Reply with a SINGLE JSON object and nothing else, using this exact schema:\n"
    '{"lat": <float>, "lon": <float>, "place": "<city/landmark, country>", '
    '"confidence": <float between 0.0 and 1.0 representing P(error <= 25km)>, '
    '"reason": "<brief visual clues under 25 words>"}'
)


def encode_image_data_url(img_path: Path) -> str:
    raw = img_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def parse_json_reply(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError(f"无法从回复中提取 JSON: {text[:160]}")
        return json.loads(m.group(0))


def call_vlm(base_url: str, api_key: str, model: str, img_path: Path, timeout: int = 60) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Where was this photo taken? Return JSON only."},
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}},
                ],
            },
        ],
    }
    r = requests.post(url, headers=headers, json=payload, timeout=(15, timeout))
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    content = r.json()["choices"][0]["message"]["content"]
    obj = parse_json_reply(content)
    lat = float(obj["lat"])
    lon = float(obj["lon"])
    conf = max(0.0, min(1.0, float(obj.get("confidence", 0.5))))
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"经纬度越界: ({lat}, {lon})")
    return {
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "confidence": round(conf, 4),
        "place": str(obj.get("place", "")),
        "reason": str(obj.get("reason", "")),
    }


def call_vlm_with_retry(base_url: str, api_key: str, model: str, img_path: Path, max_attempts: int = 3) -> dict:
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            return call_vlm(base_url, api_key, model, img_path, timeout=60)
        except Exception as e:
            last_err = e
            if attempt < max_attempts:
                wait_s = 3 * attempt
                print(f"    [重试 {attempt}/{max_attempts - 1}] 原因: {str(e)[:120]} -> 等待 {wait_s}s...")
                time.sleep(wait_s)
    raise last_err


def main():
    api_key = os.environ.get("VLM_API_KEY", "").strip()
    base_url = os.environ.get("VLM_BASE_URL", "https://api.openai.com/v1").strip()
    model = os.environ.get("VLM_MODEL", "").strip()

    if not api_key or not model:
        print("请先在终端设置环境变量（不要发到聊天里）：")
        print('  $env:VLM_API_KEY  = "你的API密钥"')
        print('  $env:VLM_MODEL    = "支持看图的模型名"')
        print('  $env:VLM_BASE_URL = "https://api.openai.com/v1"')
        sys.exit(1)

    if not base_url.rstrip("/").endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"

    safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)
    img_dir = Path("dataset/images")
    geo_path = Path("results/geoclip_raw.jsonl")
    legacy_cache_path = Path("results/vlm_cache.jsonl")
    cache_path = Path(f"results/vlm_cache_{safe_model}.jsonl")
    out_zero = Path(f"results/vlm_{safe_model}_zero_raw.jsonl")
    out_routed = Path(f"results/vlm_{safe_model}_routed_raw.jsonl")

    geo_records = [json.loads(l) for l in open(geo_path, encoding="utf-8") if l.strip()]

    cache = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                cache[obj["id"]] = obj
    elif legacy_cache_path.exists():
        migrated = 0
        with open(cache_path, "w", encoding="utf-8") as fm:
            for line in open(legacy_cache_path, encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("model") == model and obj["id"] not in cache:
                    cache[obj["id"]] = obj
                    fm.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    migrated += 1
        if migrated:
            print(f"已从旧混合缓存迁移 {migrated} 条属于 {model} 的记录到 {cache_path}")

    workers = max(1, int(os.environ.get("VLM_WORKERS", "4")))
    todo = [rec for rec in geo_records if rec["id"] not in cache]
    print(
        f"接口: {base_url} | 模型: {model} | 专属缓存: {len(cache)}/{len(geo_records)} "
        f"| 待跑: {len(todo)} | 并发线程: {workers}"
    )

    skipped = []
    lock = threading.Lock()
    done_cnt = 0

    def process_one(rec):
        img_id = rec["id"]
        img_path = img_dir / rec["filename"]
        try:
            ans = call_vlm_with_retry(base_url, api_key, model, img_path, max_attempts=3)
            return img_id, {"id": img_id, "model": model, **ans}, None
        except Exception as e:
            return img_id, None, str(e)[:160]

    with open(cache_path, "a", encoding="utf-8") as fcache:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(process_one, rec) for rec in todo]
            for fut in as_completed(futures):
                img_id, row, err = fut.result()
                with lock:
                    done_cnt += 1
                    if row is not None:
                        cache[img_id] = row
                        fcache.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fcache.flush()
                        print(
                            f"  [{done_cnt:2d}/{len(todo)}] {img_id} -> "
                            f"({row['lat']:8.4f}, {row['lon']:9.4f}) | "
                            f"conf={row['confidence']:.2f} | {row['place'][:36]}"
                        )
                    else:
                        skipped.append((img_id, err[:120]))
                        print(f"  [{done_cnt:2d}/{len(todo)}] {img_id} [已跳过] 连续失败: {err}")

    fast_cnt = 0
    written = 0
    with open(out_zero, "w", encoding="utf-8") as fz, open(out_routed, "w", encoding="utf-8") as fr:
        for rec in geo_records:
            img_id = rec["id"]
            if img_id not in cache:
                continue
            v = cache[img_id]
            written += 1

            zrec = {
                "id": img_id,
                "filename": rec["filename"],
                "model": f"vlm:{model}",
                "top1_lat": v["lat"],
                "top1_lon": v["lon"],
                "top1_prob": v["confidence"],
                "top1_logit": 0.0,
                "region_prob_25km": v["confidence"],
                "region_prob_200km": v["confidence"],
                "pred_density_1km": 0,
                "pred_density_25km": 0,
                "logit_scale": 1.0,
                "top10": [{"lat": v["lat"], "lon": v["lon"], "prob": v["confidence"]}],
                "vlm_place": v["place"],
                "vlm_reason": v["reason"],
            }
            fz.write(json.dumps(zrec, ensure_ascii=False) + "\n")

            if rec["region_prob_25km"] >= 0.80:
                rrec = dict(rec)
                rrec["model"] = f"routed:geoclip+{model}"
                rrec["source"] = "geoclip_fastpath"
                fast_cnt += 1
            else:
                rrec = dict(zrec)
                rrec["model"] = f"routed:geoclip+{model}"
                rrec["source"] = "vlm"
            fr.write(json.dumps(rrec, ensure_ascii=False) + "\n")

    print(f"\n完成！成功写入 {written}/{len(geo_records)} 条 | 快路径省下 {fast_cnt} 次 VLM 调用")
    if skipped:
        print(f"本次跳过 {len(skipped)} 条（之后重跑本脚本只会自动补跑这些）：")
        for sid, err in skipped:
            print(f"  - {sid}: {err}")
    print(f"已保存: {out_zero}")
    print(f"已保存: {out_routed}")


if __name__ == "__main__":
    main()
