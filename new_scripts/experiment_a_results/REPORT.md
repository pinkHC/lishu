# Experiment A: full-page vs sliced YOLO detection

- Model: `models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt`
- Device: `0`
- Global NMS IoU: `0.5`
- Best proxy MAE: `full_1024` (17.0619)
- Warning: OCR character counts are proxy labels, not manually verified ground truth.

| Variant | Boxes | Box/Text | MAE | Within 5 | Runtime (s) | Tiles |
|---|---:|---:|---:|---:|---:|---:|
| full_1024 | 4182 | 0.5059 | 17.0619 | 0.1684 | 5.02 | 0 |
| full_plus_tiles_1024_o20 | 57216 | 6.9210 | 173.9759 | 0.1100 | 36.86 | 2705 |
| full_plus_tiles_1536_o15 | 55536 | 6.7178 | 169.3162 | 0.1134 | 47.48 | 1368 |
