"""
run from the master-thesis/ root: 
    python -m src.scripts.01_preprocess_all

This script simply applies labeling.decode_sync.py on all raw imu files found in metadata.

Assumptions to run:
- run from repository root master-thesis/
- constant in src/paths.py point to expected folders
- raw imu bin files exist under data/raw/imu/ and are ref. in recordings.csv 
- data/metadata/imu/recordings.csv exists and contains at least: 
    - session_id
    - bin_file
    - video_ids
    - clap_time_video
- data/metadata/videos.csv exists and contains at least:
  - video_id
  - duration
- video durations and clap times use format ss, mm:ss, or hh:mm:ss
- first annotation detector candidate for each video corresponds to first potential candidate: if unsure need to verify via |a| plot and align with video 
(note: this is done because GoPro 10 splits video in 3GB files, but the split is assumed to not perfectly retain each frame. However, with other camera, or with guaranteed sample intergity between splits: only one clap can be done in first video and remove this cumbersome and time consuming process: for future work)
- imu bin files follow logger format expected by src.labeling.decode_sync
- imu was configured with accelerometer 32 g, gyroscope 2000 dps, same ODR for both sensors, raw FIFO words, and timestamp batching
"""

from pathlib import Path
import pandas as pd
from src.paths import PROJECT_ROOT, METADATA_DIR, INTERIM_DIR, RAW_DIR
from src.scripts.decode_sync import preprocess
from src.helper import parse_list_arg, parse_timecode_to_seconds

ANNOTATOR_THRESHOLD_MG = 3000
recordings_metadata = pd.read_csv(METADATA_DIR / "imu" / "recordings.csv")
gt_metadata = pd.read_csv(METADATA_DIR / "videos.csv")
gt_duration_by_video = dict(zip(gt_metadata["video_id"], gt_metadata["duration"]))

for _, row in recordings_metadata.iterrows():
    session_id = row["session_id"]
    bin_file = RAW_DIR / "imu" / row["bin_file"]
    video_ids_raw = row["video_ids"]
    clap_times_raw = row["clap_time_video"]
    has_video_info = pd.notna(video_ids_raw) and str(video_ids_raw).strip() != ""

    if has_video_info:
        video_ids = parse_list_arg(video_ids_raw, str)
        clap_times = parse_list_arg(clap_times_raw, parse_timecode_to_seconds)

        if len(video_ids) != len(clap_times):
            raise ValueError(f"{session_id}: mismatch between video_ids ({len(video_ids)}) "
                f"and clap_time_video ({len(clap_times)} parsed values).")

        video_lengths = []
        for video_id in video_ids:
            if video_id not in gt_duration_by_video:
                raise KeyError(f"{session_id}: video_id {video_id} not found in videos.csv")
            video_lengths.append(parse_timecode_to_seconds(gt_duration_by_video[video_id]))
    else:
        video_ids = None
        clap_times = None
        video_lengths = None

    merged_outdir = INTERIM_DIR / "decoded"
    candidate_outdir = INTERIM_DIR / "candidates" / "annotation_detector"
    summaries_outdir = INTERIM_DIR / "summaries"
    merged_outdir.mkdir(parents=True, exist_ok=True)
    candidate_outdir.mkdir(parents=True, exist_ok=True)
    summaries_outdir.mkdir(parents=True, exist_ok=True)

    print(f"[decode] {bin_file}")
    preprocess(
        bin_file=bin_file,
        merged_outdir=merged_outdir,
        candidate_outdir=candidate_outdir,
        summaries_outdir=summaries_outdir,
        video_ids=video_ids,
        clap_times=clap_times,
        video_lengths=video_lengths,
        threshold_mg=ANNOTATOR_THRESHOLD_MG,
    )