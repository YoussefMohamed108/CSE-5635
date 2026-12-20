# Cairo Junction Vehicle Counter

> CSE381/CSE5635 Computer Vision portfolio · catalog #16 · Tier 3 · Advanced
> **Status: working (baseline + trained CNN)** · **[Live demo](https://cv237239.vercel.app/p/vehicle-counter)**

Detects, counts and classifies vehicles at a junction from one fixed camera, and estimates their speed.

| Detections + line crossings | MOG2 foreground | Speed variant |
|---|---|---|
| ![detections](../../web/public/samples/vehicle-counter/detections.jpg) | ![mask](../../web/public/samples/vehicle-counter/mask.jpg) | ![speed](../../web/public/samples/vehicle-counter/speed.jpg) |

## Result
_Full training record for the model (data, network, hyper-parameters, results): [docs/MODELS.md](../../docs/MODELS.md#16-cairo-junction-vehicle-counter--mobilenetv3-small)._

- **Synthetic junction (bundled, ground truth known):** 5/5 vehicles found and classed correctly from 1, 2 or 3 stills;
  line crossings exact; mean speed 56.6 km/h vs 56.7 true (within 5%); a 100-frame clip counts each of the 4 crossing vehicles once.
- **CNN crop classifier (MIO-TCD):** best validation accuracy **92.9%** on 2,097 held-out crops (5 merged classes,
  up to 3,000 per class, 85/15 split, 12 epochs, MobileNetV3-Small, trained locally on an RTX 5070 Ti).
- **Real footage:** not measured yet; try your own stills on the [live demo](https://cv237239.vercel.app/p/vehicle-counter).

## How it works (study guide)
1. **Background picture** (`estimate_background`). A large `cv2.medianBlur` of a 1/4-size copy erases every vehicle
   (a median ignores anything covering less than half its window) and keeps the road colour. For each pixel the
   code then takes whichever uploaded frame is closest to that road colour, so real texture comes back. Thin
   structures that never change (lane paint) are kept too. *Why not a plain median of 3 frames?* A slow bus covers
   the same pixels in all 3 frames, so the median would paint the bus into the background.
2. **Foreground with MOG2** (`cv2.createBackgroundSubtractorMOG2`). Each pixel is modelled as a mixture of Gaussians.
   The subtractor is primed with noisy copies of the background so it learns a realistic variance; frames are then
   applied with `learningRate=0` so stopped cars are not learned. `detectShadows=True` marks shadows as 127,
   which the threshold at 200 removes.
3. **Clean the mask** (`clean_mask`): `MORPH_OPEN` removes speckle and lane-line ghosts, `MORPH_CLOSE` joins the
   windscreen and body into one blob.
4. **Blobs** (`cv2.findContours`, `cv2.contourArea`, `cv2.moments` for the centroid). Tiny blobs are dropped.
5. **Class.** Baseline: the blob's area as a share of the frame (motorbike < 0.4% < car < 2% < bus/truck).
   CNN variant: crop each blob, resize to 96×96, run the ONNX MobileNetV3 with `onnxruntime`.
6. **Track, count, speed.** Blobs in consecutive frames are paired greedily by nearest centroid (`match`). A pair
   whose centroid moves across the magenta line is a crossing (`crossed`). Speed = displacement in pixels ×
   metres-per-pixel ÷ (frame gap ÷ fps) × 3.6.
7. **Full video (CLI only).** `count_video` lets MOG2 learn online over the whole clip and keeps short-lived tracks,
   so every vehicle is counted exactly once, when it crosses.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the synthetic junction |
|-----|-----------|--------------|--------------------------------|
| `mog2` | MOG2 + size rule (baseline) | Class from blob area only | 5/5 correct; crossings exact |
| `cnn` | CNN classifier | Each blob crop is labelled by a MobileNetV3 trained on public MIO-TCD traffic-camera crops (motorbike / car / van / bus-truck / other; "other" blobs are not counted) | **92.9% best validation accuracy** on 2,097 held-out MIO-TCD crops (5 classes, 12 epochs); on the drawn synthetic junction it rejects 4 of 5 cartoon vehicles as "other" (1/5 counted) |
| `speed` | Speed estimate | Matches blobs between frames, converts displacement to km/h with a calibrated scale | Mean 56.6 km/h vs 56.7 true; max 72.0 vs 72.0 |

**Discussion.** The size rule needs no training and is right whenever vehicle size is what separates the classes,
which holds for a fixed overhead camera. It breaks in exactly the Cairo cases that matter: a microbus and a large
SUV have the same footprint, two motorbikes riding side by side merge into one "car", and anything far from the
camera looks small. The CNN looks at appearance (windows, shape, colour) instead of area, so it can separate
a van or microbus from a car, and its extra "other" class throws away blobs that are not motor vehicles
(pedestrians, bicycles, shadows that survived the mask), which the size rule would count as motorbikes. It is
trained on MIO-TCD, 50,000 crops from North American traffic cameras, so it has never seen a Cairo microbus or a
tuk-tuk: "van" is the closest class, and a tuk-tuk will most likely come out as motorbike or car. Fine-tuning on a few
hundred crops from the target camera (`train.py crops`) would fix that. It also
still inherits MOG2's segmentation errors: if two vehicles are one blob, the crop is wrong before the CNN sees it.
The speed variant reuses the same tracking and adds the one thing a count cannot give: whether traffic is
flowing. Its accuracy depends entirely on calibration. One metres-per-pixel number is only valid for a top-down
view; for an angled camera the next step is a homography from four road points with known distances
(`cv2.getPerspectiveTransform`) before measuring. For a real deployment I would ship MOG2 + CNN for counting and
turn speed on only for cameras that have been calibrated.

## Data
- **Bundled:** `synthetic.py` draws a top-down 4-lane road with five vehicles of known class, position and speed;
  `samples/1.jpg`–`3.jpg` are three frames 4 video frames apart (use `--gap 4`).
- **CNN training data:** [MIO-TCD dataset: Vehicle classification](https://www.kaggle.com/datasets/yash88600/miotcd-dataset-50000-imagesclassification)
  on Kaggle, a 50,000-image subset of the MIO-TCD benchmark (Luo et al., IEEE TIP 2018): crops of vehicles cut out
  of real traffic-surveillance cameras, which is what our MOG2 blobs look like. Its 11 classes are merged into 5
  (`CLASS_MAP` in `train.py`): motorbike ← motorcycle; car ← car, pickup truck; van ← work van; bus/truck ← bus,
  single-unit and articulated truck; other ← background, pedestrian, bicycle, non-motorised vehicle. Capped at
  3,000 crops per class and split 85/15.
- **Optional own footage:** `train.py crops` cuts every blob out of a junction video (`*.mp4` is git-ignored) so the
  crops can be sorted by hand into the same folder layout to fine-tune on one camera.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/vehicle_counter/requirements.txt
python -m projects.vehicle_counter.main projects/vehicle_counter/samples/1.jpg projects/vehicle_counter/samples/2.jpg projects/vehicle_counter/samples/3.jpg --variant speed --gap 4
python -m projects.vehicle_counter.main my_junction.mp4 --line 0.6 --mpp 0.04     # whole video
```
Train the CNN with [`notebooks/kaggle_vehicle_cnn.ipynb`](notebooks/kaggle_vehicle_cnn.ipynb) (add the MIO-TCD dataset as input, GPU on, Run all) and put the outputs in
[`models/`](models/README.md). Tests: `pytest projects/vehicle_counter`.

## What I learned
Tracking and line crossing make counting reliable, but classifying vehicles by size alone fails in the Cairo cases that matter, such as microbuses and side-by-side motorbikes. The MIO-TCD CNN fixes most of that, but it has never seen a Cairo microbus or tuk-tuk, so fine-tuning on local footage is the obvious next step.

## Built with
Python · OpenCV · NumPy · ONNX Runtime · PyTorch (training only) — CSE381 Computer Vision, MSA University
