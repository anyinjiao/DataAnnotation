from pathlib import Path
from flask import Flask, jsonify, send_file, abort, request, Response
import json
import numpy as np
import re
from datetime import datetime
import cv2
# ====== 1) 配置：网页静态文件目录 ======
WEB_DIR = Path(__file__).parent / "web"
INDEX_HTML = WEB_DIR / "index.html"

# ====== 2) 配置：数据目录 ======
DATA_ROOT = Path(r"D:\web_annotator\DATA_ROOT")
IMG_DIR   = DATA_ROOT / "images"
LBL_DIR   = DATA_ROOT / "labels"     # 这里是 superpixel labels (sp map)
OUT_DIR   = DATA_ROOT / "outputs"

LBL_SUFFIX = "_labels.npy"
CURRENT_ID = None

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")

# -------------------------------------------------
# utils
# -------------------------------------------------
def list_items():
    items = []
    for img_path in IMG_DIR.glob("*.png"):
        stem = img_path.stem
        lbl_path = LBL_DIR / f"{stem}{LBL_SUFFIX}"
        if lbl_path.exists():
            items.append(stem)
    items.sort()
    return items


def _next_version_tag(id: str) -> str:

    tag0 = ""
    labels0, vmap0, _sp0 = _paths_for_id_and_tag(id, tag0)

    if (not labels0.exists()) and (not vmap0.exists()):
        return tag0
    v = 1
    while True:
        tag = f"_v{v:03d}"
        labels_json_path, vmap_path, _sp_cache_path = _paths_for_id_and_tag(id, tag)

        if (not labels_json_path.exists()) and (not vmap_path.exists()):
            return tag

        v += 1
        if v > 9999:
            raise RuntimeError(f"Too many versions for id={id}")

def value_to_color_bgr(v: float) -> tuple:
    """
    v in [0,1], visibility
    0.00 -> 紫
    0.25 -> 红
    0.50 -> 橙
    0.75 -> 黄
    1.00 -> 绿
    return BGR tuple (OpenCV style)
    """
    v = float(max(0.0, min(1.0, v)))

    anchors = [
        (0.00, (128,   0, 128)),  # 紫
        (0.25, (  0,   0, 255)),  # 红
        (0.50, (  0, 165, 255)),  # 橙
        (0.75, (  0, 255, 255)),  # 黄
        (1.00, (  0, 255,   0)),  # 绿
    ]

    for i in range(len(anchors) - 1):
        v_i, c_i = anchors[i]
        v_j, c_j = anchors[i + 1]
        if v <= v_j:
            t = 0.0 if v_j == v_i else (v - v_i) / (v_j - v_i)
            b = int(c_i[0] + (c_j[0] - c_i[0]) * t)
            g = int(c_i[1] + (c_j[1] - c_i[1]) * t)
            r = int(c_i[2] + (c_j[2] - c_i[2]) * t)
            return (b, g, r)

    return anchors[-1][1]



def _paths_for_id_and_tag(id: str, tag: str):
    """
    给定 id + tag，生成三类输出路径（保证 tag 一致）：
      labels json: outputs/labels/{id}_labels{tag}.json
      visibility : outputs/maps/{id}_visibility{tag}.npy
      sp_cache   : outputs/sp_cache/{id}_sp{tag}.npy
    """
    labels_dir = OUT_DIR / "labels"
    maps_dir   = OUT_DIR / "maps"
    spc_dir    = OUT_DIR / "sp_cache"
    labels_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    spc_dir.mkdir(parents=True, exist_ok=True)

    labels_json_path = labels_dir / f"{id}_labels{tag}.json"
    vmap_path        = maps_dir   / f"{id}_visibility{tag}.npy"
    sp_cache_path    = spc_dir    / f"{id}_sp{tag}.npy"
    return labels_json_path, vmap_path, sp_cache_path


def _append_annot_log(id: str, time_sec):
    log_path = OUT_DIR / "annot_time_log.txt"
    now = datetime.now().strftime("%Y/%m/%d %H:%M:%S")

    # None -> 0.00（不再用 -1）
    if time_sec is None:
        time_sec = 0.0

    line = f"{id}.png time: {float(time_sec):.2f} s date: {now}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)



def _safe_float(x):
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None
    
def _load_sp_labels(id: str) -> np.ndarray:
    """
    读取 superpixel labels (HxW int array)

    数据来源：
      DATA_ROOT/labels/{id}_labels.npy

    这是原始的 superpixel 分割结果，
    每次保存 visibility / sp_cache 都应基于这份“只读”的 labels。
    """
    p = LBL_DIR / f"{id}{LBL_SUFFIX}"
    if not p.exists():
        raise FileNotFoundError(f"Superpixel labels not found: {p}")

    sp = np.load(p)
    if sp.ndim != 2:
        raise ValueError(f"Invalid sp labels shape {sp.shape}, expected HxW")

    return sp

def render_visibility_preview(rgb_path, sp, value_map, alpha=0.45):
    img = cv2.imread(str(rgb_path))  # BGR
    h, w = img.shape[:2]

    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    for k, v in value_map.items():
        overlay[sp == int(k)] = value_to_color_bgr(float(v))

    preview = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)
    return preview
# -------------------------------------------------
# routes
# -------------------------------------------------
@app.get("/")
def home():
    if not INDEX_HTML.exists():
        return f"Missing {INDEX_HTML}", 500
    return send_file(INDEX_HTML)


@app.get("/api/list")
def api_list():
    return jsonify({"items": list_items()})


@app.get("/api/image/<id>")
def api_image(id):
    p = IMG_DIR / f"{id}.png"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/png")


@app.get("/api/labels/<id>")
def api_labels(id):
    # 注意：这是 superpixel labels (sp map)，文件名仍叫 _labels.npy
    p = LBL_DIR / f"{id}{LBL_SUFFIX}"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="application/octet-stream")


@app.post("/api/save/<id>")
def api_save(id):
    payload = request.get_json(force=True) or {}
    value_map = payload.get("value_map", {})   # {"123": 0.42, ...}
    meta = payload.get("meta", {}) or {}

    # 0) 计算本次保存使用的版本 tag（保证不覆盖）
    tag = _next_version_tag(id)
    labels_json_path, vmap_path, sp_cache_path = _paths_for_id_and_tag(id, tag)

    # 1) 读取 superpixel labels（HxW int）
    sp = _load_sp_labels(id)

    # 2) 保存本次标注结果（value_map + meta） => 每次保存一份，不覆盖
    out = {
        "id": id,
        "version": tag,
        "value_map": value_map,
        "meta": meta,
    }
    with open(labels_json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 3) 保存 labels（sp map）到 outputs/sp_cache => 不覆盖
    if not sp_cache_path.exists():
        np.save(sp_cache_path, sp)


    # 4) 生成像素级 visibility.npy（HxW float32） => 每次保存一份，不覆盖
    vmap = np.zeros(sp.shape, dtype=np.float32)
    for k, v in value_map.items():
        vmap[sp == int(k)] = float(v)
    np.save(vmap_path, vmap)

    # 5) 追加日志（保持你原逻辑）
    time_sec = _safe_float(meta.get("time_sec"))
    _append_annot_log(id, time_sec)
    # 6) 导出可视化 PNG
    preview_dir = OUT_DIR / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    preview_img = render_visibility_preview(
        IMG_DIR / f"{id}.png",
        sp,
        value_map
    )

    preview_path = preview_dir / f"{id}_preview{tag}.png"
    cv2.imwrite(str(preview_path), preview_img)

    return jsonify({"ok": True, "id": id, "version": tag})

@app.post("/api/save_sp/<id>")
def api_save_sp(id):
    f = request.files.get("sp_npy")
    if f is None:
        return jsonify({"ok": True, "id": id, "skipped": True})

    (OUT_DIR / "sp_cache").mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "sp_cache" / f"{id}_sp.npy"

    if out_path.exists():
        return jsonify({"ok": True, "id": id, "exists": True})

    f.save(str(out_path))
    return jsonify({"ok": True, "id": id, "path": str(out_path)})


@app.get("/api/current")
def api_current():
    return jsonify({"id": CURRENT_ID})


@app.post("/api/set_current")
def api_set_current():
    global CURRENT_ID
    payload = request.get_json(force=True) or {}
    new_id = payload.get("id", None)
    if not new_id:
        return jsonify({"ok": False, "error": "missing id"}), 400
    CURRENT_ID = new_id
    return jsonify({"ok": True, "id": CURRENT_ID})


@app.get("/viewer")
def viewer():
    html = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,height=device-height,initial-scale=1.0,maximum-scale=1.0,user-scalable=no">
  <title>Viewer</title>
  <style>
    html, body { margin:0; width:100%; height:100%; overflow:hidden; background:#000; }
    #wrap { width:100%; height:100%; display:flex; align-items:center; justify-content:center; }
    img { width:100%; height:100%; object-fit:contain; }
  </style>
</head>
<body>
  <div id="wrap"><img id="img" alt=""></div>
  <script>
    let current = null;
    const img = document.getElementById("img");

    async function poll(){
      try{
        const r = await fetch("/api/current", {cache:"no-store"});
        const j = await r.json();
        const id = j.id;
        if (id && id !== current){
          current = id;
          img.src = "/api/image/" + encodeURIComponent(id) + "?t=" + Date.now();
          document.title = "Viewer - " + id;
        }
      }catch(e){}
    }
    setInterval(poll, 200);
    poll();
  </script>
</body>
</html>"""
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
