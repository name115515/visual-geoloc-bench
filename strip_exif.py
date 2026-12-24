from pathlib import Path
import sys
from PIL import Image, ImageOps


def strip_dir(src_dir: Path, dst_dir: Path, max_side: int = 1280) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)

    for src in files:
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

            clean = Image.new("RGB", img.size)
            clean.putdata(list(img.getdata()))

            out_path = dst_dir / (src.stem + ".jpg")
            clean.save(out_path, format="JPEG", quality=92)
            assert len(clean.getexif()) == 0, f"EXIF 未完全剥离: {out_path}"

    return len(files)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python strip_exif.py <输入目录> <输出目录>")
        sys.exit(1)
    n = strip_dir(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"完成：共处理 {n} 张图片，EXIF 已全部剥离。")
