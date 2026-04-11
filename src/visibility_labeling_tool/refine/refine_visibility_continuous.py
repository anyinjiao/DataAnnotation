import argparse, os, json, yaml, sys, glob
import numpy as np
import cv2
from collections import defaultdict

# ------------------------------
# utils
# ------------------------------

def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def load_classes_yaml(path):
    if not path:
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    value_by_cls = {}
    for it in data.get('classes', []):
        cid = int(it['id'])
        value_by_cls[cid] = float(it.get('value', 0.0))
    return value_by_cls


def load_sparse_labels(json_path):
    """Compatible with both structures：
    1) {"value_map": {sp_id: v in [0,1]}}
    2) {"class_map": {sp_id: class_id}}
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    value_map = data.get('value_map')
    class_map = data.get('class_map')
    if value_map is not None:
        value_map = {int(k): float(v) for k, v in value_map.items()}
    if class_map is not None:
        class_map = {int(k): int(v) for k, v in class_map.items()}
    return value_map, class_map


def build_obs_conf(sp_labels, value_map=None, class_map=None, class_values=None):
    H, W = sp_labels.shape
    obs = np.zeros((H, W), np.float32)
    conf = np.zeros((H, W), np.float32)
    if value_map:  # 直接使用 value_map（0-1 概率）
        for sp_id, v in value_map.items():
            m = (sp_labels == int(sp_id))
            obs[m] = float(v)
            conf[m] = 1.0
        return obs, conf
    if class_map and class_values:
        for sp_id, cls in class_map.items():
            if cls not in class_values:
                continue
            v = float(class_values[cls])
            m = (sp_labels == int(sp_id))
            obs[m] = v
            conf[m] = 1.0
        return obs, conf
    return obs, conf  # 全零（未标）


def edge_aware_interpolate(image_bgr, obs, conf, method='fgs', domain='prob', lam=300, sigma_color=3.0, radius=8, eps=1e-4):
    """
    Perform continuity enhancement for sparse supervision.
    Compute num = T(obs) * conf and den = conf; then apply an isomorphic filter to num and den, and divide the results.

    method:
      - 'fgs'          : FastGlobalSmoother (edge-preserving but limited diffusion for extremely sparse inputs)
      - 'guided'       : Guided Filter
      - 'gauss'        : Normalized Gaussian smoothing (best diffusion for sparse points, not edge-preserving), can be used as a prior
      - 'gauss_guided' : First apply normalized Gaussian diffusion, then refine edges with a guided filter

    domain:
      - 'prob'  : Probability domain [0, 1]
      - 'logit' : Logit domain, apply sigmoid at the end to map back to [0, 1]
      - 'log'   : log1p domain, apply expm1 at the end
    """

    img = image_bgr
    obs = obs.astype(np.float32)
    conf = conf.astype(np.float32)

    if domain == 'prob':
        obs_n = np.clip(obs, 0, 1)
        inv = lambda x: np.clip(x, 0, 1)
    elif domain == 'logit':
        obs_n = logit(obs)
        inv = sigmoid
    elif domain == 'log':
        obs_n = np.log1p(np.maximum(obs, 0.0))
        inv = lambda x: np.expm1(np.maximum(x, 0.0))
    else:
        raise ValueError("domain must be one of {'prob','logit','log'}")

    num = obs_n * conf
    den = conf

    m = method.lower()
    if m == 'fgs':
        fgs = cv2.ximgproc.createFastGlobalSmootherFilter(img, lam, sigma_color)
        num_f = fgs.filter(num)
        den_f = fgs.filter(den)
    elif m == 'guided':
        num_f = cv2.ximgproc.guidedFilter(img, num, radius, eps)
        den_f = cv2.ximgproc.guidedFilter(img, den, radius, eps)
    elif m == 'gauss':
        # 归一化高斯：适合从极稀疏点“铺开”
        k = int(max(3, 2*round(3*sigma_color)+1))
        num_f = cv2.GaussianBlur(num, (k, k), sigma_color)
        den_f = cv2.GaussianBlur(den, (k, k), sigma_color)
    elif m == 'gauss_guided':
        k = int(max(3, 2*round(3*sigma_color)+1))
        num_g = cv2.GaussianBlur(num, (k, k), sigma_color)
        den_g = cv2.GaussianBlur(den, (k, k), sigma_color)
        base = num_g / (den_g + 1e-6)
        num_f = cv2.ximgproc.guidedFilter(img, base, radius, eps)
        den_f = np.ones_like(num_f)
    else:
        raise ValueError("method must be 'fgs','guided','gauss','gauss_guided'")

    out_n = num_f / (den_f + 1e-6)
    out = inv(out_n)
    return out.astype(np.float32)


def colorize(vmap, vmax=None, cmap=cv2.COLORMAP_INFERNO):
    v = vmap.copy()
    if vmax is None:
        vmax = np.percentile(v[v>0], 99) if np.any(v>0) else 1.0
    v = np.clip(v / max(vmax, 1e-6), 0, 1)
    v8 = (v * 255.0 + 0.5).astype(np.uint8)
    color = cv2.applyColorMap(v8, cmap)
    return color, vmax

# ------------------------------
# helpers for file matching (batch)
# ------------------------------

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _scan_dir_with_pattern(root, patterns):
    paths = []
    pats = (patterns if isinstance(patterns, (list, tuple)) else [patterns])
    
    for pat in pats:
        recursive = ("**" in pat)
        paths.extend(glob.glob(os.path.join(root, pat), recursive=recursive))
    return sorted([p for p in paths if os.path.isfile(p)])


def _normalize_stem(stem: str, prefix: str = "", suffix: str = "") -> str:
    s = stem
    if prefix and s.startswith(prefix):
        s = s[len(prefix):]
    if suffix and s.endswith(suffix):
        s = s[: -len(suffix)]
    return s


def _index_by_stem(paths, allow_exts=None, prefix: str = "", suffix: str = ""):
    m = {}
    for p in paths:
        ext = os.path.splitext(p)[1].lower()
        if (allow_exts is not None) and (ext not in allow_exts):
            continue
        s = _normalize_stem(_stem(p), prefix=prefix, suffix=suffix)
        if s not in m:
            m[s] = p
    return m

# ------------------------------
# single-sample processing
# ------------------------------

def process_one(image_path, sp_path, label_json, classes_path, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] cannot read image: {image_path}")
        return 1
    sp = np.load(sp_path)

    value_map, class_map = load_sparse_labels(label_json)
    class_values = load_classes_yaml(classes_path) if (class_map and classes_path) else None

    def _stat_map(m):
        if not m:
            return 0, set()
        return len(m), set(int(k) for k in m.keys())

    n_v, set_v = _stat_map(value_map)
    n_c, set_c = _stat_map(class_map)
    sp_ids = set(np.unique(sp).tolist())
    inter_v = len(sp_ids & set_v) if n_v else 0
    inter_c = len(sp_ids & set_c) if n_c else 0
    print(f"[info] sp: {os.path.basename(sp_path)} | sp_count={len(sp_ids)} | value_map={n_v} (inter {inter_v}) | class_map={n_c} (inter {inter_c})")

    obs, conf = build_obs_conf(sp, value_map=value_map, class_map=class_map, class_values=class_values)

    if (conf>0).sum() == 0:
        msg = (
            "[ERROR] No labeled superpixels matched this sp map.\n"
            "Possible reasons: (1) label_json has empty value_map/class_map; "
            "(2) using a different superpixel map than the one used during annotation; "
            "(3) class_map provided but classes.yaml missing 'value' for classes.\n"
            "Fix: use the SAME sp_labels.npy saved at annotation time, or export it from the GUI and pass via --sp."
        )
        print(msg)
        cv2.imwrite(os.path.join(out_dir, 'sp_ids_preview.png'), ((sp.astype(np.float32)/max(sp.max(),1))*255).astype(np.uint8))
        with open(os.path.join(out_dir, 'debug_stats.txt'), 'w', encoding='utf-8') as f:
            f.write(f'sp count={len(sp_ids)}\nvalue_map n={n_v}, intersect={inter_v}\nclass_map n={n_c}, intersect={inter_c}\n')
        return 2

    vis = edge_aware_interpolate(
        img, obs, conf, method=args.method, domain=args.domain,
        lam=args.lam, sigma_color=args.sigma_color, radius=args.radius, eps=args.eps
    )

    if args.debug:
        def to8(x):
            x = x.astype(np.float32)
            x = (x - x.min()) / (x.max() - x.min() + 1e-6)
            return (x*255+0.5).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, 'obs.png'), to8(obs))
        cv2.imwrite(os.path.join(out_dir, 'conf.png'), to8(conf))
        cv2.imwrite(os.path.join(out_dir, 'num.png'), to8(obs*conf))
        cv2.imwrite(os.path.join(out_dir, 'den.png'), to8(conf))
        nz = int((conf>0).sum())
        print(f'[debug] nonzero conf pixels: {nz}')

    np.save(os.path.join(out_dir, 'visibility.npy'), vis)
    if args.domain in ('prob','logit'):
        gray8 = (np.clip(vis, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, 'visibility_0_1.png'), gray8)
    color, vmax = colorize(vis)
    overlay = cv2.addWeighted(img, 1.0, color, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, 'visibility_color.png'), color)
    cv2.imwrite(os.path.join(out_dir, 'visibility_overlay.png'), overlay)
    print(f"[OK] saved to {out_dir} | domain={args.domain} | vmax~{vmax:.4f}")
    return 0

# ------------------------------
# CLI
# ------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description='Continuous visibility refinement (edge-aware) | Single sample + batch compatible')

    # Single sample mode parameters (maintained for backward compatibility)
    ap.add_argument('--image', help='input RGB/BGR image path')
    ap.add_argument('--sp', help='superpixel labels .npy (H,W) int32')
    ap.add_argument('--label_json', help='JSON with value_map or class_map')
    ap.add_argument('--out', help='output directory (single-sample)')

    
    ap.add_argument('--batch', action='store_true', help='Enable batch mode (used with *_dir parameters)')
    ap.add_argument('--image_dir', help='Directory containing images')
    ap.add_argument('--sp_dir', help='Directory containing superpixel .npy files')
    ap.add_argument('--label_dir', help='Directory containing label JSON files')
    ap.add_argument('--out_dir', help='Root directory for batch output')
    ap.add_argument('--image_glob', default='*',
                    help='Image matching pattern (default: *, use **/* for recursive matching)')
    ap.add_argument('--sp_glob', default='*.npy',
                    help='SP matching pattern (default: *.npy, use **/*.npy for recursive matching)')
    ap.add_argument('--label_glob', default='*.json',
                    help='Label matching pattern (default: *.json, use **/*.json for recursive matching)')

    # Optional: name normalization rules for batch matching — supports removing prefixes/suffixes before matching
    ap.add_argument('--image_prefix', default='', help='Image filename prefix to remove before matching')
    ap.add_argument('--image_suffix', default='', help='Image filename suffix to remove before matching')
    ap.add_argument('--sp_prefix', default='', help='SP filename prefix to remove before matching')
    ap.add_argument('--sp_suffix', default='', help='SP filename suffix to remove before matching')
    ap.add_argument('--label_prefix', default='', help='Label filename prefix to remove before matching')
    ap.add_argument('--label_suffix', default='', help='Label filename suffix to remove before matching')

    
    ap.add_argument('--classes', default=None, help='classes.yaml (optional, when using class_map)')
    ap.add_argument('--domain', default='prob', choices=['prob','logit','log'], help='smoothing domain')
    ap.add_argument('--method', default='fgs', choices=['fgs','guided','gauss','gauss_guided'])
    ap.add_argument('--lam', type=float, default=300.0)
    ap.add_argument('--sigma_color', type=float, default=3.0)
    ap.add_argument('--radius', type=int, default=8)
    ap.add_argument('--eps', type=float, default=1e-4)
    ap.add_argument('--debug', action='store_true', help='save obs/conf/num/den debug images')
    ap.add_argument('--dry_list', action='store_true', help='Print only the first few files that match each directory, making it easier to troubleshoot glob/path issues')

    return ap.parse_args()


def run_single(args):
    required = ['image', 'sp', 'label_json', 'out']
    miss = [k for k in required if getattr(args, k) in (None, '')]
    if miss:
        print(f"[ERROR] single-sample mode missing args: {miss}")
        sys.exit(2)
    os.makedirs(args.out, exist_ok=True)
    ret = process_one(args.image, args.sp, args.label_json, args.classes, args, args.out)
    sys.exit(ret)


def run_batch(args):
    for k in ['image_dir', 'sp_dir', 'label_dir', 'out_dir']:
        if getattr(args, k) in (None, ''):
            print(f"[ERROR] batch mode missing --{k}")
            sys.exit(2)

    os.makedirs(args.out_dir, exist_ok=True)

    img_paths = _scan_dir_with_pattern(args.image_dir, args.image_glob)
    sp_paths  = _scan_dir_with_pattern(args.sp_dir, args.sp_glob)
    lb_paths  = _scan_dir_with_pattern(args.label_dir, args.label_glob)

    if getattr(args, 'dry_list', False):
        print('[dry_list] images:')
        for p in img_paths[:20]:
            print('  -', p)
        print('[dry_list] sps:')
        for p in sp_paths[:20]:
            print('  -', p)
        print('[dry_list] labels:')
        for p in lb_paths[:20]:
            print('  -', p)

    idx_img = _index_by_stem(img_paths, allow_exts=IMG_EXTS, prefix=args.image_prefix, suffix=args.image_suffix)
    idx_sp  = _index_by_stem(sp_paths, allow_exts={'.npy'}, prefix=args.sp_prefix, suffix=args.sp_suffix)
    idx_lb  = _index_by_stem(lb_paths, allow_exts={'.json'}, prefix=args.label_prefix, suffix=args.label_suffix)

    common = sorted(set(idx_img.keys()) & set(idx_sp.keys()) & set(idx_lb.keys()))
    only_img = sorted(set(idx_img.keys()) - set(common))
    only_sp  = sorted(set(idx_sp.keys())  - set(common))
    only_lb  = sorted(set(idx_lb.keys())  - set(common))

    print(f"[batch] found: images={len(idx_img)} | sps={len(idx_sp)} | labels={len(idx_lb)} | matched triplets={len(common)}")
    if only_img:
        print(f"[warn] have images without match (ignored): {only_img[:5]}{' ...' if len(only_img)>5 else ''}")
    if only_sp:
        print(f"[warn] have sps without match (ignored): {only_sp[:5]}{' ...' if len(only_sp)>5 else ''}")
    if only_lb:
        print(f"[warn] have labels without match (ignored): {only_lb[:5]}{' ...' if len(only_lb)>5 else ''}")

    n_ok, n_err = 0, 0
    for i, stem in enumerate(common, 1):
        img_p = idx_img[stem]
        sp_p  = idx_sp[stem]
        lb_p  = idx_lb[stem]
        out_p = os.path.join(args.out_dir, stem)
        print(f"[{i}/{len(common)}] processing: {stem}")
        code = process_one(img_p, sp_p, lb_p, args.classes, args, out_p)
        if code == 0:
            n_ok += 1
        else:
            n_err += 1

    print(f"[batch] done. ok={n_ok}, err={n_err}, total={len(common)}")
    sys.exit(0 if n_err == 0 else 3)


if __name__ == '__main__':
    args = parse_args()

    # Determine the run mode:
    # 1) Explicitly specifying --batch will result in batch processing;
    # 2) If *_dir / out_dir is provided, batch processing is also considered;
    # 3) Otherwise, single-sample compatibility mode is used.
    is_batch = bool(args.batch or args.image_dir or args.sp_dir or args.label_dir or args.out_dir)

    if is_batch:
        run_batch(args)
    else:
        run_single(args)
