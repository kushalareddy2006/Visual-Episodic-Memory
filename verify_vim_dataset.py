
from pathlib import Path
import json
import csv
import math
import cv2

# ==============================================
# 1. DATASET PATH
# ==============================================

ROOT = Path(
    r"C:\Users\kusha\OneDrive\Documents\Dataset_NLQ_Prepared"
)

CLIPS = ROOT / "clips"
ANNOTATIONS = ROOT / "annotations"

# Save reports OUTSIDE the original dataset
OUTPUT = ROOT.parent / "VIM_EXTRA_CHECKS"
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": ANNOTATIONS / "nlq_train.json",
    "val": ANNOTATIONS / "nlq_val.json"
}

video_results = []
query_results = []

# ==============================================
# 2. HELPER FUNCTIONS
# ==============================================

def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def save_csv(filename, records):
    if not records:
        return

    path = OUTPUT / filename

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    print("Saved:", path)


# ==============================================
# 3. VIDEO VERIFICATION
# ==============================================

def verify_video(path):
    result = {
        "status": "OK",
        "fps": 0,
        "frames": 0,
        "duration": 0,
        "width": 0,
        "height": 0,
        "decoded_frames": 0
    }

    if not path.exists():
        result["status"] = "MISSING_VIDEO"
        return result

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        result["status"] = "CANNOT_OPEN"
        cap.release()
        return result

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frames / fps if fps > 0 else 0

    result.update({
        "fps": round(fps, 3),
        "frames": frames,
        "duration": round(duration, 3),
        "width": width,
        "height": height
    })

    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        result["status"] = "INVALID_METADATA"

    # Decode a frame near the start, middle and end
    test_times = [
        0,
        duration / 2,
        max(0, duration - 2)
    ]

    passed = 0

    for timestamp in test_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        success, frame = cap.read()

        if success and frame is not None and frame.size > 0:
            passed += 1

    result["decoded_frames"] = passed

    if passed < 3:
        result["status"] = "FRAME_DECODE_WARNING"

    cap.release()
    return result


# ==============================================
# 4. VERIFY NLQ TRAIN AND VALIDATION
# ==============================================

for split, json_path in SPLITS.items():

    print(f"\nChecking {split.upper()} annotations...")

    if not json_path.exists():
        print("MISSING ANNOTATION FILE:", json_path)
        continue

    with open(json_path, "r", encoding="utf-8-sig") as f:
        dataset = json.load(f)

    for video in dataset.get("videos", []):

        for clip in video.get("clips", []):

            clip_uid = clip.get("clip_uid")
            if not clip_uid:
                continue

            video_path = CLIPS / f"{clip_uid}.mp4"

            video_info = verify_video(video_path)
            actual_duration = video_info["duration"]

            annotated_start = number(clip.get("video_start_sec"))
            annotated_end = number(clip.get("video_end_sec"))

            annotated_duration = None

            if annotated_start is not None and annotated_end is not None:
                annotated_duration = annotated_end - annotated_start

            duration_difference = None

            if annotated_duration is not None and actual_duration > 0:
                duration_difference = round(
                    actual_duration - annotated_duration, 3
                )

            video_results.append({
                "split": split,
                "clip_uid": clip_uid,
                "filename": video_path.name,
                "status": video_info["status"],
                "fps": video_info["fps"],
                "frames": video_info["frames"],
                "width": video_info["width"],
                "height": video_info["height"],
                "video_duration": actual_duration,
                "annotated_duration": annotated_duration,
                "duration_difference": duration_difference,
                "decoded_frames": video_info["decoded_frames"]
            })

            # Verify each NLQ question
            for annotation in clip.get("annotations", []):

                for query in annotation.get("language_queries", []):

                    question = str(query.get("query") or "").strip()
                    start = number(query.get("clip_start_sec"))
                    end = number(query.get("clip_end_sec"))

                    issues = []

                    if not question:
                        issues.append("MISSING_QUESTION")

                    if start is None or end is None:
                        issues.append("MISSING_TIMESTAMP")
                    else:
                        if start < 0 or end <= start:
                            issues.append("INVALID_INTERVAL")

                        if (annotated_duration is not None
                                and end > annotated_duration + 0.2):
                            issues.append("OUTSIDE_ANNOTATED_DURATION")

                        if (actual_duration > 0
                                and end > actual_duration + 1):
                            issues.append("OUTSIDE_VIDEO_DURATION")

                    query_results.append({
                        "split": split,
                        "clip_uid": clip_uid,
                        "question": question,
                        "start": start,
                        "end": end,
                        "status": "OK" if not issues else ";".join(issues)
                    })

            if len(video_results) % 50 == 0:
                print(f"Checked {len(video_results)} videos...")

# ==============================================
# 5. SAVE REPORTS
# ==============================================

save_csv("verified_videos.csv", video_results)
save_csv("verified_nlq_queries.csv", query_results)

# ==============================================
# 6. FINAL SUMMARY
# ==============================================

total_videos = len(video_results)
passed_videos = sum(
    r["status"] == "OK" for r in video_results
)

total_queries = len(query_results)
valid_queries = sum(
    r["status"] == "OK" for r in query_results
)

print("\n" + "=" * 55)
print("VIM DATASET VERIFICATION RESULT")
print("=" * 55)

print("Total annotated videos:", total_videos)
print("Videos passing sampled decoding:", passed_videos)
print("Videos with issues:", total_videos - passed_videos)

print("Total NLQ questions:", total_queries)
print("Queries passing checks:", valid_queries)
print("Queries with issues:", total_queries - valid_queries)

if total_videos:
    print(
        "Video pass rate:",
        f"{100 * passed_videos / total_videos:.2f}%"
    )

print("\nReports saved to:")
print(OUTPUT)

print("\nVerification complete.")
