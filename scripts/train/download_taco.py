"""
下載 TACO（Trash Annotations in Context）真實垃圾影像並轉成 YOLO 分割格式
=========================================================================
TACO：1500 張實拍垃圾照片、4784 個逐物體分割標註、60 類（CC BY 4.0）
      https://github.com/pedropro/TACO   http://tacodataset.org
另有社群標註的 unofficial 版（約 3700 張，品質較不一致），可用 --unofficial 一併下載。

    python download_taco.py                 # → datasets/trash_tw/（臺灣 7 類）
    python download_taco.py --unofficial    # 加入社群標註
    python download_taco.py --full-res      # 下載原圖（較大、較慢，預設用 640 px 版本）

影像存在 Flickr；已下載的會略過，可中斷後重跑續傳。類別對應見 trash_classes.py。
"""
import argparse
import io
import json
import os
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

from eco_robot.paths import ROOT as PROJECT_ROOT
from eco_robot.vision.trash_classes import CLASSES, DATASET_DIR, TACO_MAP, coco_polygon_to_yolo, split_of, write_data_yaml, yolo_line

ANN_URLS = {
    "official": "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json",
    "unofficial": "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations_unofficial.json",
}
CACHE = os.path.join(PROJECT_ROOT, "datasets", "_cache", "taco")
UA = {"User-Agent": "Mozilla/5.0 (eco-robot dataset downloader)"}


def http_get(url, retries=3, timeout=30):
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def load_annotations(kind):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"annotations_{kind}.json")
    if not os.path.exists(path):
        print(f"下載標註 ({kind}) ...")
        with open(path, "wb") as fh:
            fh.write(http_get(ANN_URLS[kind], timeout=120))
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fetch_image(img, full_res):
    """下載並轉正（EXIF），確保尺寸方向與標註一致。失敗回傳 None。"""
    urls = [img.get("flickr_url")] if full_res else [img.get("flickr_640_url"), img.get("flickr_url")]
    for url in filter(None, urls):
        try:
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(http_get(url)))).convert("RGB")
        except Exception:
            continue
        # 標註座標在「寬 × 高 = width × height」的影像上；直橫方向不符就換下一個來源
        if (im.width >= im.height) == (img["width"] >= img["height"]):
            if max(im.size) > 1280:
                im.thumbnail((1280, 1280))
            return im
    return None


def main(a):
    out = DATASET_DIR
    kinds = ["official"] + (["unofficial"] if a.unofficial else [])
    stats, skipped, failed = Counter(), Counter(), 0
    for kind in kinds:
        coco = load_annotations(kind)
        cat_name = {c["id"]: c["name"] for c in coco["categories"]}
        by_img = {}
        for ann in coco["annotations"]:
            name = cat_name[ann["category_id"]]
            cls = TACO_MAP.get(name)
            if cls is None:
                skipped[name] += 1
                continue
            by_img.setdefault(ann["image_id"], []).append((CLASSES.index(cls), ann))
        images = [im for im in coco["images"] if im["id"] in by_img]
        print(f"[{kind}] {len(images)} 張含可用標註的影像")

        def work(img):
            stem = f"taco_{kind[0]}_{img['id']:05d}"
            split = split_of(stem)
            ip = os.path.join(out, "images", split, stem + ".jpg")
            lp = os.path.join(out, "labels", split, stem + ".txt")
            lines = []
            for ci, ann in by_img[img["id"]]:
                poly = coco_polygon_to_yolo(ann.get("segmentation"), img["width"], img["height"])
                if poly is not None:
                    lines.append((ci, yolo_line(ci, poly)))
            if not lines:
                return None
            if not os.path.exists(ip):
                im = fetch_image(img, a.full_res)
                if im is None:
                    return False
                im.save(ip, quality=92)
            with open(lp, "w") as fh:
                fh.write("\n".join(l for _, l in lines))
            return [ci for ci, _ in lines]

        for split in ("train", "val"):
            os.makedirs(os.path.join(out, "images", split), exist_ok=True)
            os.makedirs(os.path.join(out, "labels", split), exist_ok=True)
        with ThreadPoolExecutor(a.workers) as ex:
            for i, res in enumerate(ex.map(work, images), 1):
                if res is False:
                    failed += 1
                elif res:
                    stats.update(CLASSES[c] for c in res)
                if i % 100 == 0:
                    print(f"  {i}/{len(images)}（失敗 {failed}）", flush=True)
    write_data_yaml(out)
    print("\n各類標註數：")
    for c in CLASSES:
        print(f"  {c:16s} {stats[c]}")
    print(f"下載失敗 {failed} 張（Flickr 已移除的影像，可忽略）")
    print("略過的 TACO 類別：", dict(skipped))
    print("完成 →", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unofficial", action="store_true", help="一併下載社群標註版")
    ap.add_argument("--full-res", action="store_true", help="下載原始解析度")
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args())
