#!/usr/bin/env python3
"""
Visual Defect & Motion Analyzer for quick-3d Captured Frames
=============================================================
Performs post-hoc computer vision and statistical analysis on captured
rendering frames from the quick-3d interactive test session. Evaluates:
- Blank/black/white screen detection (shader/pipeline stalls)
- Contrast dynamic range (texture/material faults)
- High-frequency banding detection
- Inter-frame temporal stability and motion delta (ΔM)
- Dynamic action classification (DYNAMIC_ACTION vs STATIC_SETTLED)
- Rust panic count from app_stdout.log (renderer crash signal)
"""

import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np


def analyze_directory(capture_dir: Path, panic_count: int = 0) -> dict:
    images = sorted(list(capture_dir.glob("*.png")) + list(capture_dir.glob("*.ppm")))
    if not images:
        print(f"No PNG or PPM frames found in {capture_dir}")
        return {"status": "error", "message": "No frames found"}

    print(f"Analyzing {len(images)} frames in {capture_dir}...")
    results = []
    prev_arr = None

    for idx, img_path in enumerate(images):
        img = Image.open(img_path).convert('RGB')
        arr = np.array(img, dtype=np.float32) / 255.0
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        mean_lum = float(np.mean(lum))
        min_lum = float(np.min(lum))
        max_lum = float(np.max(lum))

        row_means = np.mean(lum, axis=1)
        row_diffs = np.abs(np.diff(row_means))
        banding_score = float(np.std(row_diffs))

        diff_from_prev = 0.0
        motion_entropy = 0.0
        if prev_arr is not None:
            delta_frame = np.abs(arr - prev_arr)
            diff_from_prev = float(np.mean(delta_frame))
            hist, _ = np.histogram(delta_frame, bins=32, range=(0.0, 1.0))
            probs = hist.astype(np.float64) / (np.sum(hist) + 1e-12)
            probs = probs[probs > 0]
            motion_entropy = float(-np.sum(probs * np.log2(probs)))
        prev_arr = arr

        delta_m = diff_from_prev
        motion_class = "DYNAMIC_ACTION" if delta_m > 0.0003 else "STATIC_SETTLED"
        kinetic_excitement = round(float(min(100.0, delta_m * 1000.0)), 2)

        results.append({
            "index": idx + 1,
            "filename": img_path.name,
            "mean_luminance": round(mean_lum, 4),
            "dynamic_range": round(max_lum - min_lum, 4),
            "banding_score": round(banding_score, 5),
            "frame_delta": round(diff_from_prev, 4),
            "motion_delta_dm": round(delta_m, 5),
            "motion_entropy": round(motion_entropy, 4),
            "kinetic_excitement": kinetic_excitement,
            "motion_classification": motion_class,
            "defect_black": bool(max_lum < 0.05),
            "defect_white": bool(min_lum > 0.95),
            "defect_banding_suspect": bool(banding_score > 0.12)
        })

    dynamic_frames = sum(1 for f in results if f["motion_classification"] == "DYNAMIC_ACTION")
    mean_kinetic = float(np.mean([f["kinetic_excitement"] for f in results])) if results else 0.0
    mean_entropy = float(np.mean([f["motion_entropy"] for f in results])) if results else 0.0
    mean_delta_m = float(np.mean([f["motion_delta_dm"] for f in results])) if results else 0.0
    dynamic_ratio = round(dynamic_frames / max(1, len(results)), 4)

    summary = {
        "directory": str(capture_dir),
        "total_frames": len(images),
        "dynamic_action_frames": dynamic_frames,
        "dynamic_action_ratio": dynamic_ratio,
        "mean_kinetic_excitement": round(mean_kinetic, 2),
        "mean_motion_entropy": round(mean_entropy, 4),
        "mean_motion_delta_dm": round(mean_delta_m, 5),
        "rust_panic_events": panic_count,
        "defect_rust_panic": bool(panic_count > 0),
        "frames": results
    }

    # quick-3d has no physics simulation; motion comes from the driven camera
    # trajectory and Torus mesh nudges. Require >= 70% DYNAMIC_ACTION frames
    # so the session is certified as actually navigating the scene.
    insufficient_dynamic_motion = bool(dynamic_ratio < 0.70)
    summary["defect_insufficient_dynamic_motion"] = insufficient_dynamic_motion

    has_fail = (any(f["defect_black"] or f["defect_white"] for f in results)
                or bool(panic_count > 0))
    has_warn = any(f["defect_banding_suspect"] for f in results)

    if has_fail or insufficient_dynamic_motion:
        overall_verdict = "FAIL"
    elif has_warn:
        overall_verdict = "WARN"
    else:
        overall_verdict = "PASS"
    summary["overall_verdict"] = overall_verdict

    report_path = capture_dir / "defect_analysis.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    visual_report_path = capture_dir / "visual_test_report.json"
    with open(visual_report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines = [
        "# Interactive Visual Testing Report (quick-3d)",
        "",
        f"- **Directory**: `{capture_dir}`",
        f"- **Total Frames**: {len(images)}",
        f"- **Dynamic Action Frames**: {dynamic_frames}/{len(images)} ({summary['dynamic_action_ratio']*100:.1f}%)",
        f"- **Mean Kinetic Excitement Score**: {mean_kinetic:.2f} / 100.0",
        f"- **Mean Motion Entropy**: {mean_entropy:.4f} bits",
        f"- **Mean Optical Motion Delta (ΔM)**: {mean_delta_m:.5f}",
        f"- **Sustained Camera/Mesh Motion (>=70% DYNAMIC_ACTION)**: **{'PASS' if not insufficient_dynamic_motion else 'FAIL'}**",
        f"- **Rust Panic Containment Check**: **{'PASS (0 panics)' if panic_count == 0 else f'FAIL ({panic_count} panic lines)'}**",
        f"- **Overall Verdict**: **{overall_verdict}**",
        "",
        "## Frame Metrics Table",
        "",
        "| Frame | Filename | Mean Lum | Dyn Range | Banding | ΔM (Motion Delta) | Entropy | Kinetic Score | Classification | Status |",
        "|-------|----------|----------|-----------|---------|-------------------|---------|---------------|----------------|--------|"
    ]

    for f in results:
        status = "FAIL" if (f["defect_black"] or f["defect_white"]) else ("WARN" if f["defect_banding_suspect"] else "PASS")
        md_lines.append(
            f"| {f['index']} | `{f['filename']}` | {f['mean_luminance']:.4f} | {f['dynamic_range']:.4f} | {f['banding_score']:.5f} | {f['motion_delta_dm']:.5f} | {f['motion_entropy']:.4f} | {f['kinetic_excitement']:.2f} | `{f['motion_classification']}` | **{status}** |"
        )

    md_lines.extend([
        "",
        "## Verdict Criteria",
        "- **PASS**: No black/white frames (`defect_black`/`defect_white` == False), banding score <= 0.12, dynamic action ratio >= 70% (>= 0.70), zero Rust panics (`defect_rust_panic` == False).",
        "- **WARN**: Banding suspect detected (score > 0.12).",
        "- **FAIL**: Blank/white frame, rendering collapse, Rust panic in `app_stdout.log`, or insufficient motion (< 70% DYNAMIC_ACTION frames).",
        "- **DYNAMIC_ACTION**: ΔM > 0.0003, camera or mesh motion actively changing the frame.",
        ""
    ])

    md_report_path = capture_dir / "test_report.md"
    with open(md_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"Dynamic Action frames: {dynamic_frames}/{len(images)} ({summary['dynamic_action_ratio']*100:.1f}%), Mean Kinetic Excitement: {mean_kinetic:.2f}, Mean Entropy: {mean_entropy:.4f}")
    print(f"Analysis saved to {report_path}")
    print(f"Visual report saved to {visual_report_path}")
    print(f"Markdown report saved to {md_report_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Analyze quick-3d visual frames for rendering defects and motion metrics")
    parser.add_argument("directory", help="Directory containing captured frames")
    parser.add_argument("--panic-count", type=int, default=None,
                        help="Explicit Rust panic count (default: parse app_stdout.log)")
    args = parser.parse_args()
    capture_dir = Path(args.directory)
    panic_count = args.panic_count
    if panic_count is None:
        import re
        panic_count = 0
        log_path = capture_dir / "app_stdout.log"
        if log_path.exists():
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "panicked at" in line:
                        panic_count += 1
    report = analyze_directory(capture_dir, panic_count=panic_count)
    if report.get("overall_verdict") == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
