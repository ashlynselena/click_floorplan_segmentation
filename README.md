
# Click-to-Zone

The task at hand was to be able to click on any point on a landscape drawing and be able to get back the zone at that point. My approach was to fine tune a SAM2.1 (Hiera Tiny) model on the provided drawings, by randomizing a point within the zones as part of the input.

## Results

Average IoU with one random click per zone:.

| | Original SAM2 | Fine-tuned |
|:---|:---:|:---:|
| **Test drawing** (64 zones) | 0.425 | **0.598** |
| **Validation drawing** (91 zones) | 0.418 | **0.578** |

These scores use the crop size that fits each zone, which a real click wouldn't know, so expect somewhat lower results in practice. I chose the checkpoint on the validation drawing and didn't use the test drawing for any decisions. Each split is a single drawing, so I wouldn't read much into small differences.

## Approach     

**Why click-time segmentation.** Not every region is labelled, so a purely segmentation model would learn to treat unlabelled zones as background. Training on clicks only uses labelled zones.

**Crop first, zoom out if needed.** The drawings are 9600px wide, but SAM2 takes a 1024px input. Shrinking a whole sheet to 1024px would lose detail, especially the hatching and patterns that help identify zones. 83% of zones fit within 1024px by longest side (see `EDA.ipynb`), so I crop 1024px around the click. If the mask reaches the edge of the crop, I retry at 2048 and then 4096, both shrunk to 1024.

**Training clicks.** Each zone gets a new random click and crop size every epoch, which gets more out of 8 drawings. Validation clicks are fixed so epochs are comparable.

**What I trained.** I started with the image encoder frozen and trained only the mask decoder. In the worst validation cases, the mask often followed a tree symbol or patch of hatching instead of the whole zone. SAM2 was trained mostly on photos and videos, so I suspected its features didn't suit line drawings, and unfroze the last encoder stage and neck at a 10x lower learning rate. I haven't measured how much that helped on its own.

**Loss.** Binary cross-entropy + Dice. Cross-entropy scores each pixel, while Dice stops small zones being ignored. SAM2 uses a similar pair, with focal loss in place of cross-entropy.

## Limitations

- **Overfitting:** training IoU reached 0.81, while validation levelled off around 0.55.
- **Crop size:** the zoom-out only triggers if the mask reaches the crop's edge, so it can miss zones where the mask stops short. In training, small zones were also only shown at 1024. Training at a fixed 2048 might be simpler, and I'd like to compare the two.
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
cd click_floorplan_segmentation
uv sync
```

Download model weights from [google drive](https://drive.google.com/drive/u/2/folders/1QEZUuJnr_tsMhB4ZYkiwb4KDDTP2rMgS) into `best_sam2/`. Then,

```
uv run python inference.py dataset/dataset/test/3e4796b130e4.jpg
```

Click a zone to see its mask, and press Esc to quit. It uses an NVIDIA GPU if there is one, and otherwise runs more slowly on the CPU.

To retrain, run `train.ipynb` from top to bottom.
