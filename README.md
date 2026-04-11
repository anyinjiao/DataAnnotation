## Annotation Tools

This project provides **two superpixel-based annotation tools** for continuous night-time visibility labeling:

- **Desktop Tool (PyQt)** – precise mouse–keyboard interaction for offline annotation on calibrated displays  
- **Web Tool (HTML5 / JS)** – touch-optimised interface for tablet (iPad) annotation via a local server

Both tools follow the same annotation logic and output format.
<p align="center">
  <img src="figure1.png" width="600"/><br/>
  <b>Local communication-based annotation tools</b><br/><br/>
<p align="center">
  <img src="Video_Project_2_V1.gif" width="600"/><br/>
  <b>Mobile annotation tool based on server communication</b>
</p>
### Run the Labeling Tool(Desktop)
```
cd scripts 
python visibility-labeling-tool-gui.py
```

### Run the Labeling Tool(Tablet)
Open the server
```
cd web_annotator
python server.py
```
Open the Labeling Web
```
http://<host-ip>:5000/
```
Open reference Web
```
http://<host-ip>:8000/viewer
```
### Superpixel calculation and 


### Output

Each annotated image produces:
```
outputs/
├── labels/ # superpixel-level visibility values (json)
├── maps/ # pixel-level dense visibility maps (.npy)
├── sp_cache/ # superpixel label maps (.npy)
└── logs/ # annotation time statistics
```

## Superpixel

### Functionality Overview

Given an RGB image (or optionally a corresponding luminance image), the script will:

- First, perform global superpixelation: FH → SSIM affinity → global watershed → intersection blending → small fragment merging.

- Then, perform instance constraints: obtain instance masks using YOLOv8-seg (optionally using SAM with bounding boxes for further refinement), confining superpixels within instances to prevent pedestrians/vehicles from being "cut" by the background or merged across instances.

- Provide an optional snap band: snap a narrow band of superpixel fragments outside the instance boundary, where "most pixels are within the instance," into the instance to reduce boundary breakage.

- Finally, the "night sky" can be merged into a single piece (avoiding large black areas at the top being fragmented into many pieces).

**output:**
- *_labels.npy: An int32 label map (0..K-1)

- *_vis.png: A visualization with random coloring

- *_overlay.png: The original image plus a red border overlay

### Fast start
```
cd src\visibility_labeling_tool\core
```
**Single Image**
```
python minimal_global_merge_yolo_sam.py \
  --image /path/to/xxx_color_rgb_clip.png \
  --luminance /path/to/xxx_luminance.tiff \
  --outdir outputs
```
***Batch Processing***
```
python minimal_global_merge_yolo_sam.py \
  --input_dir /path/to/rgb_images \
  --luminance_dir /path/to/luminance_tiffs \
  --outdir outputs
```
***Use SAM***
```
python minimal_global_merge_yolo_sam.py \
  --image /path/to/xxx_color_rgb_clip.png \
  --luminance /path/to/xxx_luminance.tiff \
  --use_sam \
  --sam_type h \
  --sam_checkpoint /path/to/sam_vit_h_4b8939.pth \
  --outdir outputs
```
### Parameter Description (Command Line)
***Input/Output**
```
--image: Path to a single image

--input_dir: Batch processing directory (glob: *_color_rgb_clip.png)

--luminance: Single luminance image (optional)

--luminance_dir: Luminance folder during batch processing (optional)

--outdir: Output directory (default outputs)

--seed: Random color seed for visualization (default 0)

minimal_global_merge_yolo_sam

YOLO / SAM

--yolo_weights: YOLOv8-seg weights (default ./weight/yolov8s-seg.pt)

--yolo_conf: Confidence threshold (default 0.25)

--yolo_iou: NMS IoU threshold (default 0.5)

--yolo_device: e.g., cpu / 0 / cuda:0 (default) None)

--use_sam: Enable SAM refinement

--sam_type: h|l|b (default h)

--sam_checkpoint: SAM weight path (default empty)

--snap_band_px: Width of the "snap band" extending outwards from the instance boundary (default 2)

--snap_major_frac: If a superpixel has ≥ this proportion of pixels within the instance, its portion within the snap band will be snapped into the instance (default 0.5)

--fh_scale: FH scale (default 250.0, larger values ​​tend to favor larger regions)

--fh_sigma: FH smoothing sigma (default 0.8)

--fh_min_size: FH minimum region (default 50)

--ssim_win: SSIM local window size (default) 7)

--edge_alpha: Converts (1-affinity) to the power of edge cost (default 1.4)

--bright_factor: Affects watershed marker density (higher brightness factor → fewer target superpixels → sparser marker)

--merge_min_area: Threshold for merging small fragments after intersection (pixel area; values ​​smaller than this will merge into the neighborhood with the most boundary contact)
```
## Continuous Visibility

This script, **`refine_visibility_continuous.py`**, converts **sparse superpixel-level visibility annotations** into a **dense, pixel-wise continuous visibility map** using edge-aware interpolation guided by the input image.
It is designed for night-time driving scenes, where only a small subset of regions are manually labeled.

### Overview

**Input**

1. RGB image (`--image`)
2. Superpixel label map (`--sp`, shape `(H, W)`, `int32`)
3. Sparse annotation JSON (`--label_json`)

   * Only *value-based* annotations are used (no class mapping)

**Output**

* `visibility.npy` — dense continuous visibility map (`float32`)
* `visibility_0_1.png` — grayscale visualization (for probability-like domains)
* `visibility_color.png` — pseudo-color visualization
* `visibility_overlay.png` — overlay on the original image
* (optional) intermediate debug maps

---

### Quick Start (Single Image)

**JSON format (value-based only)**

Each annotated **superpixel ID** is directly assigned a continuous value in `[0, 1]`:

```json
{
  "value_map": {
    "12": 0.15,
    "98": 0.60,
    "145": 0.90
  }
}
```
```
python refine_visibility_continuous.py \
  --image /path/to/xxx_color_rgb_clip.png \
  --sp /path/to/xxx_labels.npy \
  --label_json /path/to/xxx.json \
  --out outputs/xxx
```
### Batch Processing

For large datasets, batch mode matches **image / superpixel / label JSON** by filename stem:

```
python refine_visibility_continuous.py --batch \
  --image_dir /path/to/images \
  --sp_dir /path/to/sps \
  --label_dir /path/to/labels \
  --out_dir /path/to/outputs
```

### Supported domains

Propagation can be performed in different numerical domains for stability:

* `prob`
  Direct diffusion in `[0, 1]`
* `logit`
  Diffuse in logit space, then apply sigmoid
  (more stable near 0 / 1 extremes)
* `log`
  Diffuse in `log1p` space (for non-negative continuous quantities)

---

### Edge-Aware Methods

**`--method` options**

* **`fgs` (default)**
  Fast Global Smoother

  * Strong edge preservation
  * Limited diffusion if labels are extremely sparse

* **`guided`**
  Guided Filter

  * Fast and stable
  * Moderate edge preservation

* **`gauss`**
  Normalized Gaussian diffusion

  * Best for spreading information from very sparse labels
  * No edge preservation

* **`gauss_guided`**
  Gaussian diffusion → guided filter refinement

  * Recommended when labels are *very sparse* but edges still matter


### Example presets

**Moderate label density, strong edge preservation**

```
--method fgs --domain logit --lam 300 --sigma_color 3
```
**Extremely sparse labels**

```
--method gauss_guided --domain prob --sigma_color 5 --radius 8
```

### Command-Line Arguments

**Required (single image)**

* `--image` : input RGB/BGR image
* `--sp` : superpixel labels (`.npy`)
* `--label_json` : sparse value annotations
* `--out` : output directory

**Optional**

* `--domain` : `prob | logit | log`
* `--method` : `fgs | guided | gauss | gauss_guided`
* `--lam` : smoothing strength (FGS)
* `--sigma_color` : spatial/color scale
* `--radius` : guided filter radius
* `--eps` : numerical stability constant
* `--debug` : save intermediate maps (`obs`, `conf`, `num`, `den`)
* `--dry_list` : batch-mode file matching preview
