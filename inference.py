import argparse
import os

os.environ["USE_HUB_KERNELS"] = "NO"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Sam2Model, Sam2Processor

# Both must match training
SIZE = 1024                  # what the model sees
SCALES = (1024, 2048, 4096)  # how much of the drawing that covers


class ZonePredictor:
    def __init__(self, checkpoint="best_sam2", base="facebook/sam2.1-hiera-tiny"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = Sam2Processor.from_pretrained(base)
        self.model = Sam2Model.from_pretrained(checkpoint).to(self.device).eval()
        self.model.mask_decoder.dynamic_multimask_via_stability = False  # as in training

    @torch.no_grad()
    def predict_crop(self, image, x, y, C):
        """Predict in a C x C window. Returns the full-size mask and whether it was cut off."""
        H, W = image.shape[:2]
        x0, y0 = x - C // 2, y - C // 2
        l, t, r, b = max(x0, 0), max(y0, 0), min(x0 + C, W), min(y0 + C, H)
        window = np.s_[t - y0:b - y0, l - x0:r - x0]
        crop = np.full((C, C, 3), 255, np.uint8)  # white where it leaves the page
        crop[window] = image[t:b, l:r]
        if C != SIZE:
            crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

        s = SIZE / C
        inputs = self.processor(
            images=crop,
            input_points=[[[[(x - x0) * s, (y - y0) * s]]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        ).to(self.device)
        out = self.model(
            pixel_values=inputs["pixel_values"],
            input_points=inputs["input_points"],
            input_labels=inputs["input_labels"],
            multimask_output=False,
        )
        logits = F.interpolate(out.pred_masks[0].float(), size=(C, C),
                               mode="bilinear", align_corners=False)
        pred = (logits[0, 0] > 0).cpu().numpy()[window]

        # Does the mask reach a crop edge that isn't also the page edge?
        edges = []
        if t > 0: edges.append(pred[0])
        if b < H: edges.append(pred[-1])
        if l > 0: edges.append(pred[:, 0])
        if r < W: edges.append(pred[:, -1])
        cut_off = any(e.sum() > 0.02 * C for e in edges)

        mask = np.zeros((H, W), bool)
        mask[t:b, l:r] = pred
        return mask, cut_off

    def predict(self, image, x, y):
        """image: full RGB drawing. x, y: click in full-image pixels.
        Zooms out until the zone fits. Returns a full-size boolean mask."""
        H, W = image.shape[:2]
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"Click ({x}, {y}) is outside the {W}x{H} image")
        for C in SCALES:
            mask, cut_off = self.predict_crop(image, x, y, C)
            if not cut_off:
                break
        return mask


def draw(image, mask, x, y, alpha=0.45):
    out = image.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.array([255, 60, 60]) * alpha).astype(np.uint8)
    cv2.circle(out, (x, y), 12, (0, 80, 255), -1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", default=r"dataset\dataset\test\3e4796b130e4.jpg" )
    ap.add_argument("--checkpoint", default="best_sam2")
    ap.add_argument("--out", default="prediction.jpg")
    args = ap.parse_args()

    bgr_img = cv2.imread(args.image)
    image = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    predictor = ZonePredictor(args.checkpoint)

    scale = min(1, 1500 / image.shape[1], 850 / image.shape[0])

    def show(img):
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow("Click a zone (Esc to quit)", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            x = min(int(mx / scale), image.shape[1] - 1)
            y = min(int(my / scale), image.shape[0] - 1)
            show(draw(image, predictor.predict(image, x, y), x, y))

    show(image)
    cv2.setMouseCallback("Click a zone (Esc to quit)", on_mouse)
    while cv2.waitKey(50) != 27:
        pass
    cv2.destroyAllWindows()