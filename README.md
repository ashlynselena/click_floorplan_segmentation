
# Click-to-Zone

The task at hand was to be able to click on any point on a landscape drawing and be able to get back the zone at that point. My approach was to fine tune a SAM2.1 (Hiera Tiny) model on the provided drawings, by randomizing a point within the zones as part of the input.

## Results

Average IoU against the full zone, with one random click in each zone. Each cell shows original SAM2 → **fine-tuned**.

| Zones | Test drawing | Validation drawing |
|:---|:---:|:---:|
| **All zones** | 0.400 → **0.516** | 0.386 → **0.502** |
| Fits in a 1024px crop | 0.435 → **0.545** | 0.519 → **0.582** |
| Larger than the crop | 0.230 → **0.375** | 0.162 → **0.368** |


I chose the checkpoint based on the validation results, so those numbers are slightly optimistic. The test drawing was only scored once, after that choice. Each split is a single drawing, so I wouldn't read much into small differences.

## Approach

**Why click-time segmentation.** Not every region is labelled, so a purely segmentation model would learn to treat unlabelled zones as background. Training on clicks only uses labelled zones.

**Crop first, zoom out if needed.** The drawings are about 9600px wide, but SAM2 takes a 1024px input, and shrinking a whole sheet down would to 1024px cause a loss of detail especially in the hatching and patterns, which are important to zone identification. Plotting zone areas showed that most zones are much smaller than 1024 x 1024. So I crop 1024px around the click, and if the mask reaches the edge of the crop, I retry at 2048 and then 4096, both shrunk to 1024. On the same model, this raised IoU from 0.486 to 0.502 overall, and from 0.326 to 0.368 on larger zones.

**Training clicks.** Each zone gets a new random click and crop size every epoch, which gets more out of 8 drawings. Validation clicks are fixed so epochs are comparable.

**What I trained.** I started with the image encoder frozen and trained only the mask decoder. SAM2 learned from photos, and it often picked out tree symbols and hatching instead of the zone, so I also unfroze the last encoder stage and neck, at a 10x lower learning rate. 

**Loss.** Binary cross-entropy + Dice. Cross-entropy scores each pixel, while Dice stops small zones being ignored. SAM2 uses a similar pair, with focal loss in place of cross-entropy.

## Limitations

- **Overfitting:** training IoU reached 0.81, while validation levelled off around 0.55.
- **Crop size:** the zoom-out often doesn't trigger, because the mask stops short of the crop's edge. On larger zones, always using 2048 scored 0.445, against 0.368 for the automatic version. It was worse on smaller zones (0.476 against 0.582), but the model only saw those at 1024 in training, so that isn't a fair test. Training at a fixed 2048 might be simpler and work as well or better.
- **Patchy masks:** these show up on larger zones, possibly because of the detail lost when shrinking the crop.
- **Clicks outside a zone:** the model was only trained on clicks inside labelled zones, so it doesn't know when to return nothing. The brief says not every region is labelled, but not whether those areas are non-zones or just unlabelled, so I didn't train on them as negatives.

## What I'd do next

1. **Augment and add data:** flips and rotations first, this should help combat some of the overfitting I'm seeing.
2. **Tile large zones:** when a mask reaches the crop's edge, or close to it, move the crop in that direction with some overlap, pick a point inside the overlap, and merge the masks. This covers the whole zone at full resolution, instead of shrinking a 4096px crop to 1024. The risk is that a mistake in one tile carries into the next, so I'd compare it directly with zooming out.
3. **Use `pattern_id`:** compare the model's features inside each zone, so one click could highlight every zone with the same pattern.
4. **Cleaner edges:** I tried morphological filtering on the masks, but results weren't impressive. Snapping edges to detected lines, or fitting an alpha shape, might work better.

## How to run

Install [uv](https://docs.astral.sh/uv/), then:

```
git clone --recurse-submodules https://github.com/ashlynselena/click_floorplan_segmentation
cd <repo folder>
uv sync
```

Download model weights from [google drive](https://drive.google.com/drive/u/2/folders/1QEZUuJnr_tsMhB4ZYkiwb4KDDTP2rMgS) into `best_sam2/`. Then,

```
uv run python inference.py dataset/dataset/test/3e4796b130e4.jpg
```

Click a zone to see its mask, and press Esc to quit. It uses an NVIDIA GPU if there is one, and otherwise runs more slowly on the CPU.

To retrain, run `train.ipynb` from top to bottom.
