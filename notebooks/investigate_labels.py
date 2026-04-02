"""
Investigates the surprising finding that Pancreas (label 5) is the most
frequent foreground class by pixel count in both CT and MR datasets.

Analysis:
1. Centroid positions for labels 5 (Pancreas) and 1 (Liver)
2. Per-class statistics: total pixels, slices present, average area when present
3. Top 5 slices with largest label-5 area
"""

import os
import numpy as np
from collections import defaultdict

BASE = "/Users/adgodoyo/Documents/Textos y Trabajos/Academic Imperial/Medical Imaging/Final assignment/pack/processed_data"
CT_TRAIN = os.path.join(BASE, "ct_256", "train", "npz")
MR_TRAIN = os.path.join(BASE, "mr_256", "train", "npz")

LABEL_NAMES = {
    0: "Background",
    1: "Liver",
    2: "Right Kidney",
    3: "Left Kidney",
    4: "Spleen",
    5: "Pancreas",
    6: "Gallbladder",
    7: "Stomach",
}
FOREGROUND_LABELS = list(range(1, 8))


def load_npz_files(directory, max_files=None):
    """Yield (filename, label_array) for each .npz file in directory."""
    files = sorted([f for f in os.listdir(directory) if f.endswith(".npz")])
    if max_files is not None:
        files = files[:max_files]
    for fname in files:
        path = os.path.join(directory, fname)
        try:
            data = np.load(path)
            label = data["label"]
            yield fname, label
        except Exception as e:
            print(f"  [WARN] Could not load {fname}: {e}")


def analyze_dataset(directory, modality_name, max_files=None):
    print(f"\n{'='*70}")
    print(f"  ANALYZING: {modality_name}  (dir: {directory})")
    print(f"{'='*70}")

    # Per-class accumulators
    total_pixels = defaultdict(int)          # label -> total pixel count
    slices_present = defaultdict(int)        # label -> number of slices it appears in
    area_when_present = defaultdict(list)    # label -> list of areas per slice

    # Centroid accumulators (sum_x, sum_y, count)
    centroid_sum = defaultdict(lambda: np.array([0.0, 0.0]))
    centroid_count = defaultdict(int)

    # For finding top-5 slices by label-5 area
    label5_areas = []  # list of (area, filename)

    files = sorted([f for f in os.listdir(directory) if f.endswith(".npz")])
    if max_files is not None:
        files = files[:max_files]

    n_loaded = 0
    for fname in files:
        path = os.path.join(directory, fname)
        try:
            data = np.load(path)
            label = data["label"].astype(np.int32)
        except Exception as e:
            print(f"  [WARN] Could not load {fname}: {e}")
            continue

        n_loaded += 1
        h, w = label.shape

        for lbl in FOREGROUND_LABELS:
            mask = (label == lbl)
            area = int(mask.sum())
            if area > 0:
                total_pixels[lbl] += area
                slices_present[lbl] += 1
                area_when_present[lbl].append(area)

                # Centroid: mean (x=col, y=row) of pixels belonging to this label
                ys, xs = np.where(mask)
                centroid_sum[lbl] += np.array([xs.mean(), ys.mean()])
                centroid_count[lbl] += 1

                if lbl == 5:
                    label5_areas.append((area, fname))

        # Count background too
        bg_area = int((label == 0).sum())
        total_pixels[0] += bg_area

    print(f"\n  Total slices loaded: {n_loaded}")

    # ------------------------------------------------------------------ #
    #  TABLE 1: Per-class statistics                                       #
    # ------------------------------------------------------------------ #
    total_fg_pixels = sum(total_pixels[l] for l in FOREGROUND_LABELS)
    total_all_pixels = sum(total_pixels[l] for l in range(8))

    print(f"\n  --- TABLE 1: Per-class pixel statistics ---")
    print(f"  {'Label':<4} {'Name':<15} {'Total Pixels':>13} {'% of FG':>9} "
          f"{'Slices Present':>15} {'Avg Area/Slice':>15} {'Max Area':>10}")
    print(f"  {'-'*85}")

    for lbl in FOREGROUND_LABELS:
        tp = total_pixels[lbl]
        sp = slices_present[lbl]
        avg_area = np.mean(area_when_present[lbl]) if area_when_present[lbl] else 0
        max_area = max(area_when_present[lbl]) if area_when_present[lbl] else 0
        pct_fg = 100.0 * tp / total_fg_pixels if total_fg_pixels > 0 else 0
        print(f"  {lbl:<4} {LABEL_NAMES[lbl]:<15} {tp:>13,} {pct_fg:>8.2f}% "
              f"{sp:>15,} {avg_area:>15.1f} {max_area:>10,}")

    # ------------------------------------------------------------------ #
    #  TABLE 2: Centroid positions                                         #
    # ------------------------------------------------------------------ #
    print(f"\n  --- TABLE 2: Mean centroid positions (in 256x256 image coords) ---")
    print(f"  NOTE: x=0 is LEFT side of image, y=0 is TOP")
    print(f"  For standard axial CT/MR: patient's right -> image LEFT (x~64-96)")
    print(f"                             patient's left  -> image RIGHT (x~160-192)")
    print(f"  {'Label':<4} {'Name':<15} {'Mean X (col)':>14} {'Mean Y (row)':>14} "
          f"{'Slices Used':>12}")
    print(f"  {'-'*65}")

    for lbl in FOREGROUND_LABELS:
        if centroid_count[lbl] > 0:
            cx = centroid_sum[lbl][0] / centroid_count[lbl]
            cy = centroid_sum[lbl][1] / centroid_count[lbl]
            print(f"  {lbl:<4} {LABEL_NAMES[lbl]:<15} {cx:>14.2f} {cy:>14.2f} "
                  f"{centroid_count[lbl]:>12,}")
        else:
            print(f"  {lbl:<4} {LABEL_NAMES[lbl]:<15} {'N/A':>14} {'N/A':>14} {'0':>12}")

    # ------------------------------------------------------------------ #
    #  Anatomical plausibility check                                       #
    # ------------------------------------------------------------------ #
    print(f"\n  --- Anatomical plausibility interpretation ---")

    def cx(lbl):
        if centroid_count[lbl] > 0:
            return centroid_sum[lbl][0] / centroid_count[lbl]
        return None

    liver_cx = cx(1)
    rk_cx = cx(2)
    lk_cx = cx(3)
    spleen_cx = cx(4)
    pancreas_cx = cx(5)

    if liver_cx is not None:
        side = "LEFT half of image (anatomically RIGHT -- PLAUSIBLE)" if liver_cx < 128 else "RIGHT half of image (anatomically LEFT -- SUSPICIOUS)"
        print(f"  Liver centroid X = {liver_cx:.1f} -> {side}")

    if rk_cx is not None and lk_cx is not None:
        if rk_cx < lk_cx:
            print(f"  Right Kidney X={rk_cx:.1f} < Left Kidney X={lk_cx:.1f} -> PLAUSIBLE (right is image-left)")
        else:
            print(f"  Right Kidney X={rk_cx:.1f} > Left Kidney X={lk_cx:.1f} -> SUSPICIOUS (right should be image-left)")

    if spleen_cx is not None:
        side = "RIGHT half (anatomically LEFT -- PLAUSIBLE)" if spleen_cx > 128 else "LEFT half (anatomically RIGHT -- SUSPICIOUS)"
        print(f"  Spleen centroid X = {spleen_cx:.1f} -> {side}")

    if pancreas_cx is not None:
        print(f"  Pancreas centroid X = {pancreas_cx:.1f} -> "
              f"{'central (plausible -- pancreas spans midline)' if 90 < pancreas_cx < 166 else 'very off-center (suspicious)'}")

    # ------------------------------------------------------------------ #
    #  TABLE 3: Why is pancreas pixel count so high?                       #
    # ------------------------------------------------------------------ #
    print(f"\n  --- TABLE 3: Pancreas vs Liver breakdown ---")
    for lbl in [5, 1, 4, 2, 3]:
        tp = total_pixels[lbl]
        sp = slices_present[lbl]
        avg_area = np.mean(area_when_present[lbl]) if area_when_present[lbl] else 0
        pct_slices = 100.0 * sp / n_loaded if n_loaded > 0 else 0
        print(f"  {LABEL_NAMES[lbl]:<15}: total={tp:>10,}  slices={sp:>5} ({pct_slices:5.1f}%)  avg_area={avg_area:>8.1f} px")

    # ------------------------------------------------------------------ #
    #  Top-5 slices by label-5 area                                        #
    # ------------------------------------------------------------------ #
    print(f"\n  --- Top 5 slices with LARGEST label-5 area ---")
    label5_areas.sort(key=lambda x: x[0], reverse=True)
    print(f"  {'Rank':<6} {'Area (px)':>10} {'Filename'}")
    print(f"  {'-'*55}")
    for rank, (area, fname) in enumerate(label5_areas[:5], 1):
        pct_img = 100.0 * area / (256 * 256)
        print(f"  {rank:<6} {area:>10,} ({pct_img:5.2f}% of image)  {fname}")

    # Also show distribution of label-5 areas
    if label5_areas:
        areas_arr = np.array([a for a, _ in label5_areas])
        print(f"\n  Label-5 area distribution (when present, n={len(areas_arr)}):")
        print(f"    Min:    {areas_arr.min():>8,.0f} px")
        print(f"    P25:    {np.percentile(areas_arr, 25):>8,.0f} px")
        print(f"    Median: {np.percentile(areas_arr, 50):>8,.0f} px")
        print(f"    P75:    {np.percentile(areas_arr, 75):>8,.0f} px")
        print(f"    P90:    {np.percentile(areas_arr, 90):>8,.0f} px")
        print(f"    Max:    {areas_arr.max():>8,.0f} px")
        print(f"    Mean:   {areas_arr.mean():>8,.0f} px")

    return {
        "total_pixels": dict(total_pixels),
        "slices_present": dict(slices_present),
        "centroid_sum": {k: v.tolist() for k, v in centroid_sum.items()},
        "centroid_count": dict(centroid_count),
        "label5_top5": label5_areas[:5],
        "n_loaded": n_loaded,
    }


# Run analysis on full training sets
print("Starting label investigation...")
print(f"Image size: 256x256 = {256*256:,} pixels per slice")

ct_results = analyze_dataset(CT_TRAIN, "CT Training Set")
mr_results = analyze_dataset(MR_TRAIN, "MR Training Set")

# ------------------------------------------------------------------ #
#  Cross-modality comparison                                          #
# ------------------------------------------------------------------ #
print(f"\n{'='*70}")
print("  CROSS-MODALITY COMPARISON")
print(f"{'='*70}")

print(f"\n  Centroid X comparison (image width=256, midline=128):")
print(f"  {'Label':<4} {'Name':<15} {'CT centroid X':>14} {'MR centroid X':>14} {'Consistent?':>12}")
print(f"  {'-'*65}")
for lbl in FOREGROUND_LABELS:
    ct_c = ct_results["centroid_sum"].get(lbl)
    ct_n = ct_results["centroid_count"].get(lbl, 0)
    mr_c = mr_results["centroid_sum"].get(lbl)
    mr_n = mr_results["centroid_count"].get(lbl, 0)
    ct_cx = ct_c[0] / ct_n if ct_n > 0 and ct_c else None
    mr_cx = mr_c[0] / mr_n if mr_n > 0 and mr_c else None
    if ct_cx is not None and mr_cx is not None:
        consistent = "YES" if abs(ct_cx - mr_cx) < 30 else "NO (>30px diff)"
        print(f"  {lbl:<4} {LABEL_NAMES[lbl]:<15} {ct_cx:>14.1f} {mr_cx:>14.1f} {consistent:>12}")
    else:
        print(f"  {lbl:<4} {LABEL_NAMES[lbl]:<15} {'N/A':>14} {'N/A':>14} {'N/A':>12}")

print(f"\n  % of foreground pixels comparison:")
ct_fg_total = sum(ct_results["total_pixels"].get(l, 0) for l in FOREGROUND_LABELS)
mr_fg_total = sum(mr_results["total_pixels"].get(l, 0) for l in FOREGROUND_LABELS)
print(f"  {'Label':<4} {'Name':<15} {'CT % FG':>10} {'MR % FG':>10}")
print(f"  {'-'*45}")
for lbl in FOREGROUND_LABELS:
    ct_pct = 100.0 * ct_results["total_pixels"].get(lbl, 0) / ct_fg_total if ct_fg_total else 0
    mr_pct = 100.0 * mr_results["total_pixels"].get(lbl, 0) / mr_fg_total if mr_fg_total else 0
    print(f"  {lbl:<4} {LABEL_NAMES[lbl]:<15} {ct_pct:>9.2f}% {mr_pct:>9.2f}%")

print(f"\n{'='*70}")
print("  CONCLUSIONS")
print(f"{'='*70}")
print("""
  Key questions to answer:
  A) Is label 5 ('Pancreas') high in total pixels because:
     - It appears in MANY slices (spread thin)? -> check slices_present vs others
     - OR because it is genuinely LARGE per slice? -> check avg_area

  B) Are centroid positions anatomically plausible?
     - Liver (label 1) should be in LEFT half of image (patient's right)
     - Spleen (label 4) should be in RIGHT half (patient's left)
     - Kidneys: Right (label 2) should be image-left, Left (label 3) image-right
     - Pancreas (label 5) should be roughly central

  C) If label 5 has huge avg_area per slice AND appears in ALL or MOST slices,
     it is almost certainly MISLABELED -- it may actually be a large organ
     like liver, stomach, or background that was assigned label 5.
""")
