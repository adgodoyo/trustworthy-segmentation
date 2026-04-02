import os
import numpy as np
from collections import defaultdict

CT_TRAIN = "/Users/adgodoyo/Documents/Textos y Trabajos/Academic Imperial/Medical Imaging/Final assignment/pack/processed_data/ct_256/train/npz"
MR_TRAIN = "/Users/adgodoyo/Documents/Textos y Trabajos/Academic Imperial/Medical Imaging/Final assignment/pack/processed_data/mr_256/train/npz"


def get_subjects(train_dir):
    files = sorted([f for f in os.listdir(train_dir) if f.endswith(".npz")])
    subjects = defaultdict(list)
    for f in files:
        # e.g. ct_1001_slice_080.npz -> subject = ct_1001
        parts = f.split("_slice_")
        subj = parts[0]
        subjects[subj].append(f)
    # Sort slices within each subject
    for subj in subjects:
        subjects[subj] = sorted(subjects[subj])
    return subjects


def analyze_subjects(train_dir, modality, n_subjects=3):
    subjects = get_subjects(train_dir)
    subject_names = sorted(subjects.keys())[:n_subjects]

    print(f"\n{'='*70}")
    print(f"  {modality.upper()} CONSECUTIVE SLICE SIMILARITY ANALYSIS (first {n_subjects} subjects)")
    print(f"{'='*70}")

    all_mse_image = []
    all_mse_label = []
    all_label_change_frac = []
    all_pairs = []  # (mse_image, fname_a, fname_b)

    for subj in subject_names:
        slices = subjects[subj]
        n_slices = len(slices)
        print(f"\n  Subject: {subj}  ({n_slices} slices, {n_slices-1} consecutive pairs)")

        mse_images = []
        mse_labels = []
        label_change_fracs = []
        pair_records = []

        for i in range(len(slices) - 1):
            fa = os.path.join(train_dir, slices[i])
            fb = os.path.join(train_dir, slices[i + 1])

            da = np.load(fa)
            db = np.load(fb)

            img_a = da["image"].astype(np.float64)
            img_b = db["image"].astype(np.float64)
            lbl_a = da["label"]
            lbl_b = db["label"]

            mse_img = np.mean((img_a - img_b) ** 2)
            mse_lbl = np.mean((lbl_a.astype(np.float64) - lbl_b.astype(np.float64)) ** 2)
            changed_frac = np.mean(lbl_a != lbl_b)

            mse_images.append(mse_img)
            mse_labels.append(mse_lbl)
            label_change_fracs.append(changed_frac)
            pair_records.append((mse_img, slices[i], slices[i + 1]))

        all_mse_image.extend(mse_images)
        all_mse_label.extend(mse_labels)
        all_label_change_frac.extend(label_change_fracs)
        all_pairs.extend(pair_records)

        mse_arr = np.array(mse_images)
        lbl_arr = np.array(mse_labels)
        chg_arr = np.array(label_change_fracs)

        print(f"    IMAGE MSE  -> mean={mse_arr.mean():.4f}, std={mse_arr.std():.4f}, "
              f"min={mse_arr.min():.4f}, max={mse_arr.max():.4f}")
        print(f"    LABEL MSE  -> mean={lbl_arr.mean():.4f}, std={lbl_arr.std():.4f}, "
              f"min={lbl_arr.min():.4f}, max={lbl_arr.max():.4f}")
        print(f"    LABEL PIX CHANGED -> mean={chg_arr.mean():.4f}, std={chg_arr.std():.4f}, "
              f"min={chg_arr.min():.4f}, max={chg_arr.max():.4f}")

    # Overall stats across all 3 subjects
    print(f"\n  --- OVERALL ACROSS ALL {n_subjects} {modality.upper()} SUBJECTS ---")
    mse_all = np.array(all_mse_image)
    lbl_all = np.array(all_mse_label)
    chg_all = np.array(all_label_change_frac)
    print(f"    Total consecutive pairs: {len(all_pairs)}")
    print(f"    IMAGE MSE  -> mean={mse_all.mean():.4f}, std={mse_all.std():.4f}, "
          f"min={mse_all.min():.4f}, max={mse_all.max():.4f}")
    print(f"    LABEL MSE  -> mean={lbl_all.mean():.4f}, std={lbl_all.std():.4f}, "
          f"min={lbl_all.min():.4f}, max={lbl_all.max():.4f}")
    print(f"    LABEL PIX CHANGED -> mean={chg_all.mean():.4f}, std={chg_all.std():.4f}, "
          f"min={chg_all.min():.4f}, max={chg_all.max():.4f}")

    # Top 5 most similar (lowest MSE) and top 5 most different (highest MSE)
    sorted_pairs = sorted(all_pairs, key=lambda x: x[0])

    print(f"\n  --- TOP 5 MOST SIMILAR CONSECUTIVE PAIRS (lowest image MSE) ---")
    for mse, fa, fb in sorted_pairs[:5]:
        print(f"    MSE={mse:.6f}  {fa}  <->  {fb}")

    print(f"\n  --- TOP 5 MOST DIFFERENT CONSECUTIVE PAIRS (highest image MSE) ---")
    for mse, fa, fb in sorted_pairs[-5:][::-1]:
        print(f"    MSE={mse:.6f}  {fa}  <->  {fb}")

    return subjects, subject_names


def subsampling_analysis(ct_subjects, mr_subjects):
    print(f"\n{'='*70}")
    print("  SUBSAMPLING ANALYSIS: How many slices remain per modality?")
    print(f"{'='*70}")

    ct_total = sum(len(v) for v in ct_subjects.values())
    mr_total = sum(len(v) for v in mr_subjects.values())

    print(f"\n  CT total training slices: {ct_total}")
    print(f"  MR total training slices: {mr_total}")

    for step in [2, 3, 5]:
        # Per-subject subsampling (take every Nth slice from each subject)
        ct_sub = sum(len(v[::step]) for v in ct_subjects.values())
        mr_sub = sum(len(v[::step]) for v in mr_subjects.values())
        print(f"\n  Every {step}th slice:")
        print(f"    CT: {ct_sub} slices remain  ({ct_sub/ct_total*100:.1f}% of original {ct_total})")
        print(f"    MR: {mr_sub} slices remain  ({mr_sub/mr_total*100:.1f}% of original {mr_total})")


if __name__ == "__main__":
    ct_subjects, ct_names = analyze_subjects(CT_TRAIN, "CT", n_subjects=3)
    mr_subjects, mr_names = analyze_subjects(MR_TRAIN, "MR", n_subjects=3)
    subsampling_analysis(ct_subjects, mr_subjects)
    print("\nDone.")
