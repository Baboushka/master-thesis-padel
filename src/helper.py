from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    recall_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
)

# -- miscaleaneous utils --

def parse_timecode_to_seconds(timestring: str) -> float:
    """
    converts time string 'ss', 'mm:ss', or 'hh:mm:ss' into seconds to match video offset 
    eg. "00:01:24:532" = 84.532s 
    and supports negative sign: -00:00:09.262" = -9.262s
    """
    timestring = str(timestring).strip()

    sign = 1.0
    if timestring.startswith("-"):
        sign = -1.0
        timestring = timestring[1:]
    elif timestring.startswith("+"):
        timestring = timestring[1:]
    parts = timestring.split(":")

    if len(parts) == 1:
        seconds = float(parts[0])
    elif len(parts) == 2:
        mm, ss = parts
        seconds = float(mm) * 60.0 + float(ss)
    elif len(parts) == 3:
        hh, mm, ss = parts
        seconds = float(hh) * 3600.0 + float(mm) * 60.0 + float(ss)
    else:
        raise ValueError(f"Bad time format: {timestring}")
    return sign * seconds


def sec_to_timecode(sec: float) -> str:
    """
    converts sec back to time format. eg. 84.532 = "00:01:24.532"
    supports negative values
    """
    if pd.isna(sec):
        return ""

    sec = float(sec)

    sign = "-" if sec < 0 else ""
    total_ms = int(round(abs(sec) * 1000))

    hh, rem = divmod(total_ms, 3600 * 1000)
    mm, rem = divmod(rem, 60 * 1000)
    ss, ms = divmod(rem, 1000)

    return f"{sign}{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}"


def parse_list_arg(value, item_parser=str):
    """parse comma separated metadata fields into a list"""
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return [item_parser(x) for x in value]
    return [item_parser(x.strip()) for x in str(value).split(",") if x.strip()]



def clean_label_columns(df, cols=("label", "phase", "sublabel")):
    """clean annotation column for labels data"""
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip().replace("nan", "")
    return df


## -- general loading -- 

def load_sessions(session_ids, decoded_path, hit_ref_path, metadata_path):
    sessions = {}

    metadata = load_imu_metadata(metadata_path).set_index("session_id")

    for sid in session_ids:
        imu_cols = ["t_s_est", "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps"]
        df = pd.read_csv(decoded_path / f"{sid}.csv", usecols=imu_cols)
        ref = pd.read_csv(hit_ref_path / f"{sid}.csv")
        ref = clean_label_columns(ref)
        meta = metadata.loc[sid]
        
        hit_ref = ref[ref["label"].eq("hit")].copy()  # first-stage recall only evaluated on hit reference
        hit_ref["frame_idx"] = hit_ref["frame_idx"].astype(int)
        
        t = df["t_s_est"].to_numpy(dtype=float)
        ax = df["ax_mg"].to_numpy(dtype=float)
        ay = df["ay_mg"].to_numpy(dtype=float)
        az = df["az_mg"].to_numpy(dtype=float)
        gx = df["gx_dps"].to_numpy(dtype=float)
        gy = df["gy_dps"].to_numpy(dtype=float)
        gz = df["gz_dps"].to_numpy(dtype=float)
        a_mag = np.sqrt(ax**2 + ay**2 + az**2)
        g_mag = np.sqrt(gx**2 + gy**2 + gz**2)
        fs = 1.0 / np.median(np.diff(t))

        sessions[sid] = {
            "session_id": sid,
            "match_id": meta["match_id"],
            "player_id": meta["player_id"],
            "racket_id": meta["racket_id"],
            "t": t,
            "fs": fs,
            "duration_min": (t[-1] - t[0]) / 60.0,
            "a_mag": a_mag,
            "g_mag": g_mag,
            "hit_ref": hit_ref,
        }

    return sessions


def load_imu_metadata(metadata_path):
    """convert session_id to SXX after loading metadata"""
    metadata = pd.read_csv(metadata_path)
    metadata["session_id"] = "S" + metadata["session_id"].astype(str)
    return metadata


def duration_minutes_by_session(session_ids, decoded_dir, metadata_path):
    """compute decoded IMU duration for each session and attach match id"""
    metadata = load_imu_metadata(metadata_path)

    rows = []

    for sid in session_ids:
        imu = pd.read_csv(Path(decoded_dir) / f"{sid}.csv", usecols=["t_s_est"])
        duration_min = (imu["t_s_est"].iloc[-1] - imu["t_s_est"].iloc[0]) / 60.0

        match_id = metadata.loc[metadata["session_id"] == sid, "match_id"].iloc[0]

        rows.append({
            "session_id": sid,
            "match_id": match_id,
            "duration_min": duration_min,
        })

    return pd.DataFrame(rows)

def load_review_candidates(session_ids, review_dir, metadata_path):
    """load manually reviewed detector candidates and attach metadata"""
    df = pd.concat(
        [pd.read_csv(Path(review_dir) / f"{sid}.csv") for sid in session_ids],
        ignore_index=True,
    )

    df = clean_label_columns(df)
    metadata = load_imu_metadata(metadata_path)

    return df.merge(
        metadata[["session_id", "match_id", "player_id", "racket_id"]],
        on="session_id",
        how="left",
    )

def load_hit_reference_table(session_ids, hit_ref_dir):
    """load hit reference annotations for set of sessions"""
    df = pd.concat(
        [pd.read_csv(Path(hit_ref_dir) / f"{sid}.csv") for sid in session_ids],
        ignore_index=True,
    )
    return clean_label_columns(df)



## ---------------------
## -- detector utils ---

def pick_peaks(signal: np.ndarray, thr: float, min_merge: int):
    """
    finds groups of samples above threshold and keeps 
    the highest point in each group (within min_merge)
    """
    idx = np.where(signal > thr)[0]
    if idx.size == 0:
        return np.array([], dtype=int), []

    peaks = []
    groups = []
    start = 0
    while start < idx.size:
        group = [idx[start]]
        j = start + 1
        while j < idx.size and (idx[j] - group[-1]) <= min_merge:
            group.append(idx[j])
            j += 1

        group = np.array(group, dtype=int)
        best = group[np.argmax(signal[group])]
        peaks.append(best)
        groups.append(group)
        start = j

    return np.array(peaks, dtype=int), groups


def detect_acc(session, acc_thr, gap_s):
    """detect accel. candidates 
    samples where |a| is above acc_thr are grouped if they are separated bt less than gap_s
    each group becomes candidate with id at max |a| sample
    """
    min_merge = max(1, int(round(gap_s * session["fs"])))
    peaks, _ = pick_peaks(session["a_mag"], acc_thr, min_merge)
    return peaks


def detect_acc_and_gyro(session, acc_thr, gyro_thr, merge_gap_s):
    """
    detect accel. detector + gyro. gate
    candidate is kept if |g| at accel. peak is >= gyro_thr
    """
    peaks = detect_acc(session, acc_thr, merge_gap_s)
    return peaks[session["g_mag"][peaks] >= gyro_thr]


#used only for sensitivity check: gyro gate vs 50 ms window gyro gate
def detect_acc_and_gyro_window(session, acc_thr, gyro_thr, merge_gap_s, window_s=0.050):
    peaks = detect_acc(session, acc_thr, merge_gap_s)
    half = int(round((window_s * session["fs"]) / 2.0))
    keep = []
    g = session["g_mag"]
    for p in peaks:
        start = max(0, p - half)
        stop = min(len(g), p + half + 1)
        keep.append(np.max(g[start:stop]) >= gyro_thr)

    return peaks[np.asarray(keep, dtype=bool)]


def has_match(query_frames, target_frames, tol_frames):
    query_frames = np.asarray(query_frames, dtype=int)
    target_frames = np.asarray(target_frames, dtype=int)
    matched = []

    for q in query_frames:
        is_matched = np.any(np.abs(target_frames - q) <= tol_frames)
        matched.append(is_matched)

    return np.asarray(matched, dtype=bool)


def evaluate_session(session, peaks, tol_frames):
    ref = session["hit_ref"].copy()

    cand_frames = np.asarray(peaks, dtype=int)
    ref_frames = ref["frame_idx"].to_numpy(dtype=int)
    ref["matched"] = has_match(ref_frames, cand_frames, tol_frames)
    cand_matched = has_match(cand_frames, ref_frames, tol_frames)
    n_candidates = len(cand_frames)
    n_unmatched_candidates = n_candidates - int(cand_matched.sum())
    n_hit = len(ref)
    n_hit_matched = int(ref["matched"].sum())
    in_play = ref["phase"].eq("in_play")
    between_points = ref["phase"].eq("between_points")
    n_in_play = int(in_play.sum())
    n_in_play_matched = int((in_play & ref["matched"]).sum())
    n_between = int(between_points.sum())
    n_between_matched = int((between_points & ref["matched"]).sum())

    return {
        "duration_min": session["duration_min"],
        "n_candidates": n_candidates,
        "cand_per_min": n_candidates / session["duration_min"],
        "n_unmatched_candidate_proxy": n_unmatched_candidates,
        "unmatched_candidate_proxy_per_min": n_unmatched_candidates / session["duration_min"],
        "n_hit": n_hit,
        "n_hit_matched": n_hit_matched,
        "n_hit_missed": n_hit - n_hit_matched,
        "n_in_play": n_in_play,
        "n_in_play_matched": n_in_play_matched,
        "n_in_play_missed": n_in_play - n_in_play_matched,
        "n_between_points": n_between,
        "n_between_points_matched": n_between_matched,
        "n_between_points_missed": n_between - n_between_matched
    }


## -------------------------
## -- feature extraction ---

def compute_window_features(window, dt, thr_mg):
    """compute compact handcrafted features from one IMU window"""
    acc_mag = np.sqrt(window["ax_mg"]**2 + window["ay_mg"]**2 + window["az_mg"]**2).to_numpy(float)
    gyro_mag = np.sqrt(window["gx_dps"]**2 + window["gy_dps"]**2 + window["gz_dps"]**2).to_numpy(float)
    jerk = np.abs(np.diff(acc_mag)) / dt

    return {
        "peak_a": np.max(acc_mag),
        "rms_a": np.sqrt(np.mean(acc_mag**2)),
        "peak_g": np.max(gyro_mag),
        "rms_g": np.sqrt(np.mean(gyro_mag**2)),
        "peak_jerk_a": np.max(jerk) if len(jerk) else 0.0,
        "duration_a_gt_T_ms": np.sum(acc_mag > thr_mg) * dt * 1000.0
    }


def add_temporal_features(row, window, signals=("ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps")):
    """append raw temporal IMU samples from a window to one candidate row"""
    out = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    for sig in signals:
        values = window[sig].to_numpy(float)
        for i, value in enumerate(values):
            out[f"{sig}_{i:03d}"] = value

    return out

def build_candidate_features(
    candidates,
    decoded_dir,
    window_ms=None,
    feature_cols=None,
    representation="temporal",
    thr_mg=11000.0,
):
    """
    build features for detector candidates
    use window_ms when creating model selection datasets
    use feature_cols when rebuilding feature for a saved model
    """
    rows = []

    for sid, group in candidates.groupby("session_id"):
        imu = pd.read_csv(Path(decoded_dir) / f"{sid}.csv")
        t = imu["t_s_est"].to_numpy(float)
        dt = float(np.median(np.diff(t)))
        fs = 1.0 / dt

        if feature_cols is not None:
            n_samples = sum(c.startswith("ax_mg_") for c in feature_cols)
            half = n_samples // 2
        else:
            half = int(round((window_ms / 1000.0) * fs / 2.0))
            n_samples = 2 * half + 1

        for _, candidate in group.iterrows():
            center = int(candidate["frame_idx"])
            start = center - half
            stop = start + n_samples

            if start < 0 or stop > len(imu):
                continue

            window = imu.iloc[start:stop]

            if representation == "baseline":
                row = candidate.to_dict()
                row.update(compute_window_features(window, dt, thr_mg))
            elif representation == "temporal":
                row = add_temporal_features(candidate, window)
            else:
                raise ValueError("representation must be 'baseline' or 'temporal'")

            rows.append(row)

    features = pd.DataFrame(rows)
    if representation == "baseline":
        cols = [
            "peak_a",
            "rms_a",
            "peak_g",
            "rms_g",
            "peak_jerk_a",
            "duration_a_gt_T_ms",
        ]
    else:
        cols = [
            c for c in features.columns
            if c.startswith(("ax_mg_", "ay_mg_", "az_mg_", "gx_dps_", "gy_dps_", "gz_dps_"))
        ]

    return features, cols


## --------------
## -- metrics ---

def binary_metrics(y_true, y_pred):
    """return standard binary metrics for positive and negative class"""
    return {
        "pos_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "neg_recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "pos_precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "pos_f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)
    }

def metrics_by_match(df, y_col, pred_col, pos_name, neg_name):
    """compute binary metrics per match and for total test partition"""
    rows = []

    for match_id, group in df.groupby("match_id"):
        rows.append({"match_id": match_id, **binary_metrics(group[y_col], group[pred_col])})

    rows.append({"match_id": "Total", **binary_metrics(df[y_col], df[pred_col])})

    out = pd.DataFrame(rows)
    out = out.rename(columns={
        "pos_recall": f"{pos_name}_recall",
        "neg_recall": f"{neg_name}_recall",
        "pos_precision": f"{pos_name}_precision",
        "pos_f1": f"{pos_name}_f1"}
        )

    metric_cols = [c for c in out.columns if c != "match_id"]
    out[metric_cols] = (100 * out[metric_cols]).round(1)

    return out



## -- plot utils ---
# Notice: The layout and styling of the plotting utilities below were
#  refined with the help of AI tools.
ONE_MM = 1 / 25.4
FIG_W = 170 * ONE_MM
FIG_H = 65 * ONE_MM

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 12,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}

SUBLABEL_MAP = {
    "forehand": "Forehand",
    "backhand": "Backhand",
    "forehand_volley": "Forehand volley",
    "backhand_volley": "Backhand volley",
    "lob": "Lob",
    "smash": "Smash",
    "serve": "Serve",
    "other_hit": "Other hit",

    "ball_retrieval": "Ball retrieval",
    "ball_pass": "Ball pass",
    "ball_pass_after_point": "Ball pass after point",
    "ball_rebound": "Ball rebound",
    "ball_rebounding": "Ball rebound",
    "ball_catch": "Ball catch",
    "ball_catch_racket": "Ball catch",

    "hand_tap": "Hand tap",
    "racket_glass": "Racket-glass",
    "racket_metal": "Racket-metal",
    "racket_ground": "Racket-ground",
    "racket_body": "Racket-body",
    "teammate_check": "Teammate check",
    "air_swing": "Air swing",
    "handling": "Handling",
    "other": "Other",
    "sync": "Sync",
    "ambiguous": "Ambiguous",
    "outside_play": "Outside play",
}

DISPLAY_LABELS = {
    "NO_HIT": "No hit",
    "HIT": "Hit",
    "IN_PLAY": "In play",
    "BETWEEN_POINTS": "Between points",
    "RACKET": "Racket",
    "GROUND": "Ground",
    "GLASS": "Glass",
    "METAL": "Metal",
    "NET": "Net",
    "NO_NET": "No net",
}

def plot_stage_confusion_matrices(stage2_cm, stage3_cm, figures_dir, filename):
    """plot Stage 2 and Stage 3 row normalized confusion matrices"""
    if hasattr(stage2_cm, "to_numpy"):
        stage2_cm = stage2_cm.to_numpy()
    if hasattr(stage3_cm, "to_numpy"):
        stage3_cm = stage3_cm.to_numpy()

    matrices = [stage2_cm, stage3_cm]

    labels_x = [
        ["No hit", "Hit"],
        ["Between points", "In play"],
    ]
    labels_y = [
        ["No hit", "Hit"],
        ["Between\npoints", "In play"],
    ]

    titles = ["Stage 2", "Stage 3"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    im = None
    for ax, cm, x_labels, y_labels, title in zip(axes, matrices, labels_x, labels_y, titles):
        cm_norm = normalize_cm(cm)
        im = ax.imshow(cm_norm, vmin=0, vmax=1, cmap="Blues")

        ax.set_xticks([0, 1], labels=x_labels)
        ax.set_yticks([0, 1], labels=y_labels)
        ax.set_xlabel("Predicted", labelpad=10)
        ax.set_ylabel("True", labelpad=-2)
        ax.set_title(title, pad=8)

        for i in range(2):
            for j in range(2):
                value = cm_norm[i, j]
                count = cm[i, j]

                ax.text(
                    j,
                    i,
                    f"{100 * value:.1f}%\n({count})",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if value > 0.5 else "black",
                )

    fig.subplots_adjust(wspace=0.25, right=0.95)

    cax = fig.add_axes([0.95, 0.25, 0.015, 0.50])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Proportion")

    fig.savefig(figures_dir / filename)
    plt.show()


def cm_from_row(row):
    """build a 2x2 confusion matrix from saved result-table columns"""
    return np.array([
        [int(row["cm_00"]), int(row["cm_01"])],
        [int(row["cm_10"]), int(row["cm_11"])],
    ])


def normalize_cm(cm):
    """normalize confusion matrix by true class rows"""
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )


def count_share(df, group_cols):
    """count rows by group and add percentage share"""
    out = (
        df.groupby(group_cols)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    out["share"] = (100 * out["count"] / out["count"].sum()).round(1)
    return out