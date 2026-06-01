"""
This script:
    1. decodes one raw imu BIN file from raw/imu/Sx.bin from imu data logger to interim/decoded/Sx.csv
    2. generates interim/candidates/annotation_detector/Sx.csv from annotation detector to be used during hitref. annotation
The annotation detector is used here to support manual annotation
Note: this script is meant to be run via master-thesis/src/script/01_preprocess_all.py 
  
outputs:
    - interim/decoded/<session_id>.csv:
        accelerometer and gyroscope stream at sample lebel, one row per frame
    - candidates/annotation_detector/<session_id>.csv:
        candidate peaks generated from acceleration magnitude
    - summaries/<session_id>.txt:
        decoding summary and preprocessing metadata

Workflow:
    1. decode raw FIFO words from imu logger
    2. merge accel. and gyroscope samples by FIFO order
    3. reconstruct timestamps per samples from timestamp anchors
    4. detect annotation candidates using accel magnitude
    5. align samples and candidates to multiples video files using visible actions

Assumptions: 
    - text header and footer
    - raw FIFO words
    - no FIFO compression
    - accel at +-32g
    - gyro is at +-2000dps
    - same ODR for accel and gyro
    - timestamp batching active
    IMU used: lsm6dso32

    use from the root path deliverable/: 
        python -m src.script.decode_sync ./data/raw/imu/file.bin \
            --video-ids VIDEO_01,VIDEO_02 \
            --clap-times 00:00:03.120,00:00:02.850 \
            --video-lengths 00:20:00.000,00:18:30.000 \
            --threshold-mg 3000
"""
import argparse
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from src.helper import parse_timecode_to_seconds, sec_to_timecode, parse_list_arg, pick_peaks

def align_to_multiple_videos(
    merged: pd.DataFrame,
    candidates: pd.DataFrame,
    video_ids: list,
    clap_times: list,
    video_lengths: list,
    ):
    """
    Maps candidate peaks to video clip
    - first candidate is mapped to first clap in first video
    - video runs until start + video_length
    - for next video, find first candidate such that:
         t_s >= previous_video_end_s + clap_time_i
       so that new clip start is not before previous clip ended
    """

    if not (len(video_ids) == len(clap_times) == len(video_lengths)):
        raise ValueError(f"Length mismatch: video_ids={len(video_ids)}, "
            f"clap_times={len(clap_times)}, video_lengths={len(video_lengths)}")

    if len(candidates) == 0:
        raise RuntimeError("No candidates found")

    candidates = candidates.sort_values("t_s").reset_index(drop=True)

    segments = []
    prev_end_s = None
    cand_ptr = 0

    for i, (video_id, clap_s, length_s) in enumerate(zip(video_ids, clap_times, video_lengths)):
        clap_s = float(clap_s)
        length_s = float(length_s)

        if i == 0:
            if cand_ptr >= len(candidates):
                raise RuntimeError(f"No candidate available for first video {video_id}")
            cand = candidates.iloc[cand_ptr]
            cand_ptr += 1
        else:
            min_candidate_t_s = prev_end_s + clap_s

            while cand_ptr < len(candidates) and float(candidates.iloc[cand_ptr]["t_s"]) < min_candidate_t_s:
                cand_ptr += 1

            if cand_ptr >= len(candidates):
                raise RuntimeError(
                    f"No candidate found for video {video_id} after previous clip end"
                )

            cand = candidates.iloc[cand_ptr]
            cand_ptr += 1

        candidate_t_s = float(cand["t_s"])
        start_s = candidate_t_s - clap_s
        end_s = start_s + length_s

        segments.append(
            {
                "video_idx": i,
                "video_id": video_id,
                "frame_idx": int(cand["frame_idx"]),
                "t_s": candidate_t_s,
                "clap_time_video_s": clap_s,
                "video_length_s": length_s,
                "sensor_start_s": start_s,
                "sensor_end_s": end_s,
            }
        )

        prev_end_s = end_s

    segments_df = pd.DataFrame(segments)

    #init the video time on all samples of merged
    merged["video_id"] = pd.Series([pd.NA] * len(merged), index=merged.index, dtype="object")
    merged["t_video_s"] = np.nan

    t = merged["t_s_est"].to_numpy(dtype=np.float64)

    #assign each sample to its video
    for row in segments_df.itertuples(index=False):
        mask = (t >= row.sensor_start_s) & (t < row.sensor_end_s)
        merged.loc[mask, "video_id"] = row.video_id
        merged.loc[mask, "t_video_s"] = t[mask] - row.sensor_start_s

    return merged



def generate_candidates(
    merged: pd.DataFrame,
    threshold_mg: float,
    min_gap_s: float = 0.05,
):
    """
    one row per detected candidate event. candidate timestamp is the peak time of |a|.
    """
    t = merged["t_s_est"].to_numpy(dtype=np.float64)

    if len(t) < 2:
        raise RuntimeError("Not enough rows in merged dataframe to generate candidates")

    ax = merged["ax_mg"].to_numpy(dtype=np.float64)
    ay = merged["ay_mg"].to_numpy(dtype=np.float64)
    az = merged["az_mg"].to_numpy(dtype=np.float64)
    a_mag = np.sqrt(ax * ax + ay * ay + az * az)
    dt = np.median(np.diff(t))
    fs = 1.0 / dt
    min_merge = max(1, int(round(min_gap_s * fs)))
    peaks, _ = pick_peaks(a_mag, thr=threshold_mg, min_merge=min_merge)
    candidates = pd.DataFrame(
        {
            "frame_idx": peaks.astype(np.int64),
            "t_s": t[peaks].astype(np.float64),
            "peak_a_mag_mg": a_mag[peaks].astype(np.float64),
        }
    )

    return candidates


def parse_key_value_lines(text: str) -> dict:
    """
    helper to parse bin HEADER into key-value dict. 
    eg. ACCEL_FS_G=32, GYRO_FS_DPS=2000
    """
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def find_header_and_footer(blob: bytes):
    """
    finds header and footer of bin file and split bin file into header, payload, footer
    input: binary file blob
    output: - header bytes
            - payload bytes
            - footer bytes
    """
    char_return = 0x0D
    char_newline = 0x0A

    header_marker = b"ENDHDR"
    head_pos = blob.find(header_marker)
    if head_pos < 0:
        raise RuntimeError("ENDHDR not found")
    raw_start = head_pos + len(header_marker)
    while raw_start < len(blob) and blob[raw_start] in (char_return, char_newline): 
        raw_start += 1   #skip \n \r from logger after ENDHDR
    header_bytes = blob[:raw_start]
    
    footer_marker = b"FOOTER"
    foot_pos = blob.rfind(footer_marker) #search from end for ASCII 'FOOTER'
    if foot_pos >= 0 and foot_pos > raw_start:
        raw_end = foot_pos #trim any \n \r before FOOTER
        while raw_end > raw_start and blob[raw_end - 1] in (char_return, char_newline):
            raw_end -= 1
        footer_bytes = blob[foot_pos:]
    else:
        raw_end = len(blob)
        footer_bytes = b""

    return header_bytes, blob[raw_start:raw_end], footer_bytes


def estimate_times_from_anchors(n_frames: int, anchors_df: pd.DataFrame, nominal_dt: float) -> np.ndarray:
    """
    Estimate timestamp for every merged frame as logger produces timestamp every 833/32 samples.
    eg. 2 ts anchors: frame 0-0.000s ; frame 500-0.600s
    input: - n_frames: total nb of merged accel gyro frames
           - anchors_df: df of timestamp anchor points
           - nominal_dt: 1/ODR (here 1/833Hz: 0.0012s)
    output: np array: one ts per frame
    """
    idx = np.arange(n_frames, dtype=np.float64)  #one ts per frame

    #safety case (no anchor): estimatate with ODR (bad: accumulate error) 
    if len(anchors_df) == 0:  
        return idx * nominal_dt

    #reduce duplicates: if several ts for same frame keep last one
    anchors_df = anchors_df.sort_values(["frame_idx", "ts_s"])  #sort by frame nb then by ts of same frame 
    anchors_df = anchors_df.groupby("frame_idx", as_index=False).last() #for each duplicated frame idx keep last ts

    #safety case (one anchor): build estimation for all frames with single anchor
    if len(anchors_df) == 1:
        k0 = float(anchors_df.iloc[0]["frame_idx"])
        t0 = float(anchors_df.iloc[0]["ts_s"])
        return t0 + (idx - k0) * nominal_dt

    x = anchors_df["frame_idx"].to_numpy(dtype=np.float64) #known frame pos
    y = anchors_df["ts_s"].to_numpy(dtype=np.float64) #known times at those pos

    estimation = np.empty(n_frames, dtype=np.float64)

    estimation[:] = np.interp(idx, x, y) #interpolation between anchor points

    #left extrapolation for frames before first anchor
    if x[1] != x[0]:
        slope_before = (y[1] - y[0]) / (x[1] - x[0])
    else: #fallback
        slope_before = nominal_dt
    left = idx < x[0]
    estimation[left] = y[0] + (idx[left] - x[0]) * slope_before #fill ts before first anchor from slope

    #right extrapolation for frames after last anchor
    if x[-1] != x[-2]:
        slope_after = (y[-1] - y[-2]) / (x[-1] - x[-2])
    else:
        slope_after = nominal_dt
    right = idx > x[-1]
    estimation[right] = y[-1] + (idx[right] - x[-1]) * slope_after #fill ts after last anchor from slope

    return estimation


def decode(bin_file, keep_debug_cols: bool = False):
    """
    decode one raw logger .BIN file into merged accel/gyro df.

    accel and gyro streams are merged by FIFO order under assumption that both sensors
    used the same output data rate. Timestamps are estimated from timestamp anchor words.
    """
    bin_path = Path(bin_file)
    blob = bin_path.read_bytes()

    header_bytes, raw_bytes, footer_bytes = find_header_and_footer(blob)
    header_text = header_bytes.decode("utf-8", errors="replace")
    footer_text = footer_bytes.decode("utf-8", errors="replace") if footer_bytes else ""

    header = parse_key_value_lines(header_text)
    footer = parse_key_value_lines(footer_text)

    #header meta
    nominal_lsb_us = float(header.get("TIMESTAMP_LSB_US_NOMINAL", "25"))
    freq_fine = int(header.get("INTERNAL_FREQ_FINE", "0"))
    if freq_fine >= 128:
        freq_fine -= 256
    accel_fs_g = float(header.get("ACCEL_FS_G", "32"))
    gyro_fs_dps = float(header.get("GYRO_FS_DPS", "2000"))
    odr_hz = float(header.get("ODR_HZ", "833"))

    ts_lsb_s = 1.0 / (40000.0 * (1.0 + 0.0015 * freq_fine)) #cf ST AN5473 p.60
    nominal_dt = 1.0 / odr_hz

    if accel_fs_g != 32:
        raise RuntimeError(f"decoder expects ACCEL_FS_G=32, not {accel_fs_g}")
    if gyro_fs_dps != 2000:
        raise RuntimeError(f"decoder expects GYRO_FS_DPS=2000, not {gyro_fs_dps}")

    #sensitivity values (cf. ST datasheet): accel +-32g: 0.976 mg/LSB ; gyro +-2000dps: 0.07 dps/LSB
    acc_mg_per_lsb = 0.976
    gyr_dps_per_lsb = 0.07

    n_words = len(raw_bytes) // 7
    if n_words * 7 != len(raw_bytes): #truncating tail
        raw_bytes = raw_bytes[: n_words * 7]

    #sanity check
    footer_words = footer.get("total_fifo_words")
    if footer_words is not None:
        try:
            footer_words = int(footer_words)
            if footer_words != n_words:
                print(f"[warn] footer total_fifo_words={footer_words}, raw parsed words={n_words}")
        except ValueError:
            pass

    acc_rows = []
    gyr_rows = []
    ts_rows = []
    acc_count = 0
    gyr_count = 0
    cfg_change_count = 0

    #FIFO tag values used by the LSM6DSO32 logger format
    #cf. ST AN5473 p.80
    TAG_GYRO = 0x01
    TAG_ACCEL = 0x02
    TAG_TIMESTAMP = 0x04
    TAG_CFG_CHANGE = 0x05

    #for each word: extract tag, payload, estimates merged frame idx
    for word_idx in range(n_words):
        off = word_idx * 7
        tag_byte = raw_bytes[off]
        payload = raw_bytes[off + 1 : off + 7]

        sensor_tag = (tag_byte & 0xF8) >> 3
        slot_cnt = (tag_byte & 0x06) >> 1

        frame_idx_now = min(acc_count, gyr_count)

        if sensor_tag == TAG_GYRO:
            # <: little-endian ; h: signed 16-bit int
            x, y, z = struct.unpack("<hhh", payload)
            gyr_rows.append(
                {
                    "gyr_idx": gyr_count,
                    "word_idx": word_idx,
                    "slot_cnt": slot_cnt,
                    "gx_raw": x,
                    "gy_raw": y,
                    "gz_raw": z,
                    "gx_dps": x * gyr_dps_per_lsb,
                    "gy_dps": y * gyr_dps_per_lsb,
                    "gz_dps": z * gyr_dps_per_lsb,
                }
            )
            gyr_count += 1

        elif sensor_tag == TAG_ACCEL:
            # <: little-endian ; h: signed 16-bit int
            x, y, z = struct.unpack("<hhh", payload)
            acc_rows.append(
                {
                    "acc_idx": acc_count,
                    "word_idx": word_idx,
                    "slot_cnt": slot_cnt,
                    "ax_raw": x,
                    "ay_raw": y,
                    "az_raw": z,
                    "ax_mg": x * acc_mg_per_lsb,
                    "ay_mg": y * acc_mg_per_lsb,
                    "az_mg": z * acc_mg_per_lsb,
                }
            )
            acc_count += 1

        elif sensor_tag == TAG_TIMESTAMP:
            #ts in first 4 bytes le
            ts_raw = int.from_bytes(payload[:4], byteorder="little", signed=False)
            ts_rows.append(
                {
                    "ts_idx": len(ts_rows),
                    "word_idx": word_idx,
                    "frame_idx": frame_idx_now,
                    "slot_cnt": slot_cnt,
                    "ts_raw": ts_raw,
                    "ts_s": ts_raw * ts_lsb_s,
                }
            )
        elif sensor_tag == TAG_CFG_CHANGE:
            cfg_change_count += 1

    acc_df = pd.DataFrame(acc_rows)
    gyr_df = pd.DataFrame(gyr_rows)
    ts_df = pd.DataFrame(ts_rows)

    if cfg_change_count > 0:
        print(f"[info] cfg_change words = {cfg_change_count}")

    #merge accel + gyro by order (same ODR)
    n_frames = min(len(acc_df), len(gyr_df))
    if n_frames == 0:
        raise RuntimeError("No merged accel+gyro frames found")

    merged_dict = {
        "frame_idx": np.arange(n_frames, dtype=np.int64),
        "ax_mg": acc_df["ax_mg"].iloc[:n_frames].to_numpy(dtype=np.float64),
        "ay_mg": acc_df["ay_mg"].iloc[:n_frames].to_numpy(dtype=np.float64),
        "az_mg": acc_df["az_mg"].iloc[:n_frames].to_numpy(dtype=np.float64),
        "gx_dps": gyr_df["gx_dps"].iloc[:n_frames].to_numpy(dtype=np.float64),
        "gy_dps": gyr_df["gy_dps"].iloc[:n_frames].to_numpy(dtype=np.float64),
        "gz_dps": gyr_df["gz_dps"].iloc[:n_frames].to_numpy(dtype=np.float64),
    }

    if keep_debug_cols:
        merged_dict.update(
            {
                "acc_idx": acc_df["acc_idx"].iloc[:n_frames].to_numpy(dtype=np.int64),
                "gyr_idx": gyr_df["gyr_idx"].iloc[:n_frames].to_numpy(dtype=np.int64),
                "acc_word_idx": acc_df["word_idx"].iloc[:n_frames].to_numpy(dtype=np.int64),
                "gyr_word_idx": gyr_df["word_idx"].iloc[:n_frames].to_numpy(dtype=np.int64),
                "ax_raw": acc_df["ax_raw"].iloc[:n_frames].to_numpy(dtype=np.int16),
                "ay_raw": acc_df["ay_raw"].iloc[:n_frames].to_numpy(dtype=np.int16),
                "az_raw": acc_df["az_raw"].iloc[:n_frames].to_numpy(dtype=np.int16),
                "gx_raw": gyr_df["gx_raw"].iloc[:n_frames].to_numpy(dtype=np.int16),
                "gy_raw": gyr_df["gy_raw"].iloc[:n_frames].to_numpy(dtype=np.int16),
                "gz_raw": gyr_df["gz_raw"].iloc[:n_frames].to_numpy(dtype=np.int16),
            }
        )

    merged = pd.DataFrame(merged_dict)
    merged["t_s_est"] = estimate_times_from_anchors(n_frames, ts_df, nominal_dt)

    total_duration_s = float(merged["t_s_est"].iloc[-1] - merged["t_s_est"].iloc[0])
    total_duration_tc = sec_to_timecode(total_duration_s)

    meta = {
        "bin_name": bin_path.stem,
        "bin_path": str(bin_path),
        "n_words": n_words,
        "acc_words": len(acc_df),
        "gyr_words": len(gyr_df),
        "timestamp_words": len(ts_df),
        "n_frames": n_frames,
        "timestamp_lsb_s": ts_lsb_s,
        "footer": footer,
        "total_duration_s": total_duration_s,
        "total_duration_tc": total_duration_tc,
    }

    return merged, meta


def preprocess(
    bin_file, 
    merged_outdir,
    candidate_outdir, 
    summaries_outdir,
    threshold_mg,
    video_ids=None,
    clap_times=None,
    video_lengths=None,
    keep_debug_cols=False,
):
    merged_outdir = Path(merged_outdir)
    candidate_outdir = Path(candidate_outdir)
    summaries_outdir = Path(summaries_outdir)
    merged_outdir.mkdir(parents=True, exist_ok=True)
    candidate_outdir.mkdir(parents=True, exist_ok=True)
    summaries_outdir.mkdir(parents=True, exist_ok=True)

    provided = [video_ids is not None, clap_times is not None, video_lengths is not None]
    if any(provided) and not all(provided):
        raise ValueError("Provide video_ids, clap_times, and video_lengths together, or none of them.")

    merged, meta = decode(bin_file, keep_debug_cols=keep_debug_cols)

    candidates_df = generate_candidates(
        merged=merged,
        threshold_mg=threshold_mg,
        min_gap_s=0.05,
    )
    candidates_df["session_id"] = meta["bin_name"]

    if video_ids is not None and clap_times is not None and video_lengths is not None:
        merged = align_to_multiple_videos(
            merged=merged,
            candidates=candidates_df,
            video_ids=video_ids,
            clap_times=clap_times,
            video_lengths=video_lengths,
        )

        candidates_df = candidates_df.merge(merged[["frame_idx", "video_id", "t_video_s"]], on="frame_idx", how="left")
        candidates_df["t_video"] = [sec_to_timecode(x) if pd.notna(x) else "" for x in candidates_df["t_video_s"]]
        merged["video_id"] = pd.Categorical(merged["video_id"])
        candidates_df["video_id"] = pd.Categorical(candidates_df["video_id"])

    else:
        merged["video_id"] = pd.Series([pd.NA] * len(merged), index=merged.index, dtype="object")
        merged["t_video_s"] = np.nan

        candidates_df["video_id"] = pd.Series([pd.NA] * len(candidates_df), index=candidates_df.index, dtype="object")
        candidates_df["t_video_s"] = np.nan
        candidates_df["t_video"] = ""

        merged["video_id"] = pd.Categorical(merged["video_id"])
        candidates_df["video_id"] = pd.Categorical(candidates_df["video_id"])

    bin_name = meta["bin_name"]

    merged_path = merged_outdir / f"{bin_name}.csv"
    merged.to_csv(merged_path, index=False)

    candidates_path = candidate_outdir / f"{bin_name}.csv"
    candidates_df.to_csv(candidates_path, index=False)

    summary_path = summaries_outdir / f"{bin_name}.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"file={meta['bin_path']}\n")
        f.write(f"raw_words={meta['n_words']}\n")
        f.write(f"acc_words={meta['acc_words']}\n")
        f.write(f"gyr_words={meta['gyr_words']}\n")
        f.write(f"timestamp_words={meta['timestamp_words']}\n")
        f.write(f"frames_merged={meta['n_frames']}\n")
        f.write(f"timestamp_lsb_s={meta['timestamp_lsb_s']}\n")
        f.write(f"total_duration_s={meta['total_duration_s']:.6f}\n")
        f.write(f"total_duration_tc={meta['total_duration_tc']}\n")
        if meta["footer"]:
            for k, v in meta["footer"].items():
                f.write(f"footer_{k}={v}\n")

    return {
        "merged_path": str(merged_path),
        "candidates_path": str(candidates_path),
        "summary_path": str(summary_path),
        "n_frames": meta["n_frames"],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_file", help="raw LOGxxxx.BIN file from logger")
    ap.add_argument("--merged-outdir", default="./data/interim/decoded", help="output directory for merged sample CSV")
    ap.add_argument("--candidate-outdir", default="./data/interim/candidates/annotation_detector", help="output directory for annoatation detector candidate csv")
    ap.add_argument("--summaries-outdir", default="./data/interim/summaries", help="output directory for summary txt")
    ap.add_argument("--video-ids", default=None, help='comma separated video ids')
    ap.add_argument("--clap-times", default=None, help='comma separated clap times in each video')
    ap.add_argument("--video-lengths", default=None, help='comma separated video lengths')
    ap.add_argument("--threshold-mg", default=3000, type=float)
    ap.add_argument("--keep-debug-cols", action="store_true", default=False)

    args = ap.parse_args()

    video_ids = parse_list_arg(args.video_ids, str)
    clap_times = parse_list_arg(args.clap_times, parse_timecode_to_seconds)
    video_lengths = parse_list_arg(args.video_lengths, parse_timecode_to_seconds)

    preprocess(
        bin_file=args.bin_file,
        merged_outdir=args.merged_outdir,
        candidate_outdir=args.candidate_outdir,
        summaries_outdir=args.summaries_outdir,
        video_ids=video_ids,
        clap_times=clap_times,
        video_lengths=video_lengths,
        threshold_mg=args.threshold_mg,
        keep_debug_cols=args.keep_debug_cols,
    )

if __name__ == "__main__":
    main()