"""
Phase 1: FEATS Tactile Image Preprocessing & SCAMP-5 Clip Packaging
Converts 320x240 RGB frames to 256x256 padded grayscale MP4 clips and manifest.csv.
"""
import argparse, csv, os, cv2, numpy as np

def preprocess_frame_for_scamp5(img_bgr: np.ndarray) -> np.ndarray:
    """Convert 320x240 BGR frame to 256x256 padded grayscale array frame."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (256, 192), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((256, 256), dtype=np.uint8)
    canvas[32:224, :] = resized
    return canvas

def image_to_array_coords(x: float, y: float) -> tuple[float, float]:
    """Map 320x240 pixel coordinates into 256x256 SCAMP-5 array space."""
    return 0.8 * x, 0.8 * y + 32.0

def array_to_image_coords(col: float, row: float) -> tuple[float, float]:
    """Invert 256x256 SCAMP-5 array coordinates back to 320x240 image space."""
    return col / 0.8, (row - 32.0) / 0.8

def build_clips_and_manifest(feats_root: str, out_dir: str, clip_len: int = 50, fps: float = 25.0, exclude_gel: str = "gel_5") -> None:
    """Package preprocessed FEATS images into 50-frame MP4 clips and write manifest.csv."""
    labels_path = os.path.join(feats_root, "labels.csv")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Missing {labels_path}. Download FEATS or use pre-extracted CSVs in results/.")
    clips_dir = os.path.join(out_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    rows = [r for r in csv.DictReader(open(labels_path, newline="")) if not (exclude_gel and r.get("gel_id") == exclude_gel)]
    manifest_path = os.path.join(out_dir, "manifest.csv")
    with open(manifest_path, "w", newline="") as mf:
        writer = csv.writer(mf)
        writer.writerow(["global_idx", "clip_name", "local_frame", "split", "gel_id", "is_nocontact", "f_x", "f_y", "f_z", "filename"])
        clip_idx = 0
        for start in range(0, len(rows), clip_len):
            batch = rows[start : start + clip_len]
            clip_name = f"clip_{clip_idx:04d}.mp4"
            vw = cv2.VideoWriter(os.path.join(clips_dir, clip_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (256, 256), isColor=False)
            for local_f, r in enumerate(batch):
                img = cv2.imread(os.path.join(feats_root, r["filename"]))
                if img is None:
                    continue
                vw.write(preprocess_frame_for_scamp5(img))
                writer.writerow([start + local_f, clip_name, local_f, r["split"], r["gel_id"], r["is_nocontact"], r["f_x"], r["f_y"], r["f_z"], r["filename"]])
            vw.release()
            clip_idx += 1
    print(f"Created {clip_idx} clips and manifest at {manifest_path}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess FEATS images for SCAMP-5.")
    parser.add_argument("--feats-root", required=True)
    parser.add_argument("--out-dir", default="data/feats_clips")
    parser.add_argument("--clip-len", type=int, default=50)
    args = parser.parse_args()
    build_clips_and_manifest(args.feats_root, args.out_dir, clip_len=args.clip_len)

if __name__ == "__main__":
    main()
