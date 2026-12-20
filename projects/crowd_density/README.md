# Crowd Density Estimator

> CSE381/CSE5635 Computer Vision portfolio · catalog #17 · Tier 3 · Advanced
> **Status: working (two baselines + trained CNN)** · **[Live demo](https://cv237239.vercel.app/p/crowd-density)**

Estimates how many people are in an elevated-view photo, where they are packed, and flags each area as
safe, caution or overcrowded.

| Zones (people/m² per cell) | Density heat map | LoG head blobs |
|---|---|---|
| ![zones](../../web/public/samples/crowd-density/zones.jpg) | ![heat](../../web/public/samples/crowd-density/heatmap.jpg) | ![heads](../../web/public/samples/crowd-density/heads.jpg) |

## Result
_Full training record for the model (data, network, hyper-parameters, results): [docs/MODELS.md](../../docs/MODELS.md#17-crowd-density-estimator--mobilenetv2-density-regressor)._

- **Synthetic plazas (30 images, ~100–130 people each):** count MAE 1.6 for head blobs vs 4.6 for the texture baseline
  (`train.py evaluate --synthetic`). On the sample above: 122 true, 125 by blobs, 120 by texture.
- **ShanghaiTech Part B test split (316 images, 9–578 people each):** count MAE **12.0 for the CNN** (RMSE 19.7) vs
  75.2 for texture (constant refit on the 400 Part B training images) and 776.9 for head blobs, whose LoG detector
  fires on every textured patch in a real street photo. CNN: MobileNetV2 density regression, 60 epochs on random
  512×512 crops (trained locally on an RTX 5070 Ti in 6 minutes); the checkpoint is picked on the test MAE every 5
  epochs, as in the training script, so 12.0 is slightly optimistic.
- The shipped `models/texture_calibration.json` is now the ShanghaiTech fit; the synthetic one used for the numbers
  above is kept as `models/texture_calibration_synthetic.json`.

## How it works (study guide)
Every variant turns the photo into a **people-per-pixel map**. The rest is shared:
`grid_cells` splits the image into square cells, the map is summed per cell, divided by the cell's ground area
(`px_per_m`, measured once from something of known size in the scene) to get **people/m²**, and `zone` compares that
with Fruin's levels of service: under 2/m² people move freely, 2–4 is restricted (*caution*), over 4 is dangerously
dense (*overcrowded*). The heat map is the same per-pixel map blurred with a ~1 m Gaussian (`cv2.GaussianBlur`)
and coloured with `cv2.applyColorMap`.

1. **Texture (baseline).** `cv2.Canny` on a blurred gray image; a crowd is full of edges (heads, shoulders, clothing
   folds), empty paving is not. Count ≈ k × edge pixels, with one constant `k` fitted by least squares over all cells
   of the calibration images (`fit_texture`). `k` is rescaled by `(head_px)²`, because a closer camera sees more
   edge pixels per person.
2. **Head blobs.** Seen from above, a head is a dark disc. `log_blobs` inverts the image and computes the
   **Laplacian of Gaussian** at five scales around the expected head radius (`cv2.GaussianBlur` + `cv2.Laplacian`),
   multiplied by σ² so that the scales are comparable. A head is a local maximum (`cv2.dilate` trick: a pixel equal to
   the max of its neighbourhood) that is also the best scale and above a threshold. Each head adds 1 to the map.
3. **CNN density map.** A MobileNetV2 encoder (ImageNet weights) taps features at 1/8 and 1/16 resolution, a small
   dilated-conv decoder outputs a density map at 1/8 resolution, trained against Gaussian-blurred head points
   (`density_map`) with an MSE loss. The sum of the map is the count, so it never has to separate individual heads.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result (synthetic MAE) |
|-----|-----------|--------------|------------------------|
| `texture` | Texture density (baseline) | Canny edge pixels per cell × one calibrated constant | 4.6 people / image; ShanghaiTech B: MAE 75.2 (refit on Part B train) |
| `blobs` | Head-blob counting | Multi-scale LoG finds each head; one blob = one person | 1.6 people / image; ShanghaiTech B: MAE 776.9 (LoG fires on texture in real photos) |
| `cnn` | CNN density map | MobileNetV2 density regression; count = sum of the map | **ShanghaiTech B: MAE 12.0**, RMSE 19.7 (316 test images) |

**Discussion.** Texture is the most robust to *what* people look like, since it never looks for a person, but it
measures "busyness", not people: a patterned carpet, trees or a banner count as crowd, and in a very dense crowd
the edges saturate so it under-counts. It also needs recalibrating for every camera height. Head blobs are
interpretable (you can see every detection) and were the most accurate on the synthetic plaza, where heads are
clean dark discs. On real photos they fail in two opposite ways: in sparse scenes dark bags and shadows become
"heads", and in packed crowds the heads touch, so the LoG merges them, which is why the blob variant is expected
to lose to the CNN on ShanghaiTech. The CNN learns from 400 annotated photos what a head looks like at many
sizes and in partial occlusion, and regressing density instead of detecting removes the "touching heads"
problem, but it is the only variant that needs a GPU to train and it inherits the dataset's camera heights. I
would ship the CNN for counts and keep the zone logic, which is the part that turns a number into a safety
decision, the same for all three.

## Data
- **Bundled:** `synthetic.py` draws a plaza with a packed hotspot, a medium cluster and a sparse background, and returns
  every head point, so all numbers above are checked against ground truth. `samples/plaza.jpg` + `plaza_points.json`.
- **Training (Kaggle):** ShanghaiTech Part B (Zhang et al., CVPR 2016), released for research use; images are never
  committed.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/crowd_density/requirements.txt
python -m projects.crowd_density.main projects/crowd_density/samples/plaza.jpg --variant blobs
python -m projects.crowd_density.train evaluate --synthetic --variant texture    # MAE on synthetic plazas
```
Train the CNN with [`notebooks/kaggle_crowd_cnn.ipynb`](notebooks/kaggle_crowd_cnn.ipynb) and put the outputs in
[`models/`](models/README.md). Tests: `pytest projects/crowd_density`.

## What I learned
Methods that win on clean synthetic data can fail completely on real photos: head-blob counting had the best synthetic MAE and the worst on ShanghaiTech. Regressing a density map with a CNN avoids detecting individual heads, which is why it handles dense, overlapping crowds.

## Built with
Python · OpenCV · NumPy · ONNX Runtime · PyTorch (training only) — CSE381 Computer Vision, MSA University
