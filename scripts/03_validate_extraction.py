"""
Phase 2 Audit: On-Chip Extraction & Readout Compression Verification
Computes recovered frame counts, median markers/frame, and payload compression vs. 256x256x8-bit.
"""
import argparse, csv, json, numpy as np

def compute_payload_compression(dets_by_frame: dict[int, list[tuple[float, float]]], raw_frame_bytes: int = 65536, bytes_per_marker: int = 4) -> dict:
    """Calculate per-frame readout byte payload and compression ratio."""
    counts = np.array([len(v) for v in dets_by_frame.values()], dtype=float)
    med_markers, mean_markers = float(np.median(counts)), float(np.mean(counts))
    med_bytes = med_markers * bytes_per_marker
    return {
        "frames_with_detections": len(dets_by_frame),
        "total_detections": int(np.sum(counts)),
        "median_markers_per_frame": round(med_markers, 1),
        "mean_markers_per_frame": round(mean_markers, 2),
        "median_payload_bytes": round(med_bytes, 1),
        "raw_frame_bytes": raw_frame_bytes,
        "compression_ratio_vs_256x256": round(raw_frame_bytes / med_bytes, 1),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SCAMP-5 on-chip centroid extraction.")
    parser.add_argument("--centroids", default="results/feats_centroids_onchip_full.csv")
    parser.add_argument("--out-json", default="results/extraction_audit.json")
    args = parser.parse_args()
    dets_by_frame = {}
    with open(args.centroids, newline="") as f:
        for r in csv.DictReader(f):
            dets_by_frame.setdefault(int(r["frame"]), []).append((float(r["col"]), float(r["row"])))
    summary = compute_payload_compression(dets_by_frame)
    with open(args.out_json, "w") as jf:
        json.dump(summary, jf, indent=2)
    print("=== ON-CHIP EXTRACTION & COMPRESSION AUDIT ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
