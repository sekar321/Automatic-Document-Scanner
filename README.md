# Automatic-Document-Scanner
P01 dataset annotation notes

conditions.csv:
- Filled after visual inspection of the 32 uploaded photos.
- angle labels: straight, tilted, extreme, rotated_90.
- lighting labels: normal or low (visual estimate; not measured photometrically).
- background labels: tile or wood.
- Please verify borderline labels against the original full-resolution images.

ground_truth.csv:
- Contains one row per image and the required corner columns.
- Coordinate cells are intentionally blank. They must be annotated from the original image.
- Order: top-left, top-right, bottom-right, bottom-left.
- Coordinates are in original image pixels, origin (0,0) at top-left.
- Do not use the scanner's detected corners as ground truth; that would make the evaluation circular.
