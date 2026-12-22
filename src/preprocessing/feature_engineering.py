"""
Feature engineering for ThreatMind network flow data.

Derives higher-order flow-level features from base CICIDS2017 columns.
Can be applied to both train and inference DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features to a cleaned CICIDS DataFrame.
    All operations are vectorised for speed.
    """
    df = df.copy()

    # Packet asymmetry ratio — high for SYN floods (all fwd, no bwd)
    total_pkts = df["total_fwd_packets"] + df["total_bwd_packets"]
    df["pkt_asymmetry"] = (df["total_fwd_packets"] - df["total_bwd_packets"]) / total_pkts.clip(
        lower=1
    )

    # Byte asymmetry
    total_bytes = df["total_len_fwd_packets"] + df["total_len_bwd_packets"]
    df["byte_asymmetry"] = (
        df["total_len_fwd_packets"] - df["total_len_bwd_packets"]
    ) / total_bytes.clip(lower=1)

    # Mean packet size across both directions
    df["overall_avg_pkt_size"] = total_bytes / total_pkts.clip(lower=1)

    # Flow duration in seconds (raw is microseconds)
    df["flow_duration_s"] = df["flow_duration"] / 1e6

    # Packets per second (guard against zero-duration)
    df["total_pkts_per_s"] = total_pkts / df["flow_duration_s"].clip(lower=1e-9)

    # Flag density — ratio of flag-set packets to total
    flag_cols = ["syn_flag_count", "fin_flag_count", "rst_flag_count", "ack_flag_count"]
    for col in flag_cols:
        if col in df.columns:
            df[f"{col}_ratio"] = df[col] / total_pkts.clip(lower=1)

    # IAT coefficient of variation (captures burstiness)
    if "flow_iat_mean" in df.columns and "flow_iat_std" in df.columns:
        df["iat_cv"] = df["flow_iat_std"] / df["flow_iat_mean"].clip(lower=1e-9)

    # Header overhead ratio
    if "fwd_header_len" in df.columns and "total_len_fwd_packets" in df.columns:
        df["fwd_header_ratio"] = df["fwd_header_len"] / df["total_len_fwd_packets"].clip(lower=1)

    # Replace any newly introduced inf
    df.replace([np.inf, -np.inf], 0.0, inplace=True)
    df.fillna(0.0, inplace=True)

    return df


ENGINEERED_FEATURES: list[str] = [
    "pkt_asymmetry",
    "byte_asymmetry",
    "overall_avg_pkt_size",
    "flow_duration_s",
    "total_pkts_per_s",
    "syn_flag_count_ratio",
    "fin_flag_count_ratio",
    "rst_flag_count_ratio",
    "ack_flag_count_ratio",
    "iat_cv",
    "fwd_header_ratio",
]


def build_single_feature_vector(
    feat_dict: dict[str, float],
    feature_names: list[str],
) -> np.ndarray:
    """Fast pure-NumPy 1-row feature builder matching `add_flow_features` without DataFrame overhead."""
    fwd_pkts = float(feat_dict.get("total_fwd_packets", 0.0))
    bwd_pkts = float(feat_dict.get("total_bwd_packets", 0.0))
    total_pkts = fwd_pkts + bwd_pkts
    pkts_denom = total_pkts if total_pkts >= 1.0 else 1.0

    fwd_bytes = float(feat_dict.get("total_len_fwd_packets", 0.0))
    bwd_bytes = float(feat_dict.get("total_len_bwd_packets", 0.0))
    total_bytes = fwd_bytes + bwd_bytes
    bytes_denom = total_bytes if total_bytes >= 1.0 else 1.0
    fwd_bytes_denom = fwd_bytes if fwd_bytes >= 1.0 else 1.0

    flow_duration = float(feat_dict.get("flow_duration", 0.0))
    flow_duration_s = flow_duration / 1e6
    duration_denom = flow_duration_s if flow_duration_s >= 1e-9 else 1e-9

    iat_mean = float(feat_dict.get("flow_iat_mean", 0.0))
    iat_std = float(feat_dict.get("flow_iat_std", 0.0))
    iat_denom = iat_mean if iat_mean >= 1e-9 else 1e-9

    derived = {
        "pkt_asymmetry": (fwd_pkts - bwd_pkts) / pkts_denom,
        "byte_asymmetry": (fwd_bytes - bwd_bytes) / bytes_denom,
        "overall_avg_pkt_size": total_bytes / pkts_denom,
        "flow_duration_s": flow_duration_s,
        "total_pkts_per_s": total_pkts / duration_denom,
        "syn_flag_count_ratio": float(feat_dict.get("syn_flag_count", 0.0)) / pkts_denom,
        "fin_flag_count_ratio": float(feat_dict.get("fin_flag_count", 0.0)) / pkts_denom,
        "rst_flag_count_ratio": float(feat_dict.get("rst_flag_count", 0.0)) / pkts_denom,
        "ack_flag_count_ratio": float(feat_dict.get("ack_flag_count", 0.0)) / pkts_denom,
        "iat_cv": iat_std / iat_denom,
        "fwd_header_ratio": float(feat_dict.get("fwd_header_len", 0.0)) / fwd_bytes_denom,
    }

    feature_vector = np.empty((1, len(feature_names)), dtype=np.float32)
    for i, name in enumerate(feature_names):
        feature_value = derived[name] if name in derived else float(feat_dict.get(name, 0.0))
        if not np.isfinite(feature_value):
            feature_value = 0.0
        feature_vector[0, i] = feature_value
    return feature_vector
