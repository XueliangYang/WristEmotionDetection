import os
import sys
import glob
import math
import json
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd
from scipy import signal

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from models.wrist_data_loader_v7_v2 import WristDataLoader_v7


def convert_timestamp(ts_micro: int) -> Optional[str]:
    try:
        import datetime as _dt
        dt = _dt.datetime.fromtimestamp(ts_micro / 1_000_000)
        return dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    except Exception:
        return None


def _find_ts_col(cols: List[str]) -> Optional[str]:
    for c in ['unix_timestamp', 'timestamp', 'time', 'ts', 'UnixTimestamp']:
        if c in cols:
            return c
    return None


def _read_csv_detect_columns(path: str, expected_prefix: str) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(path)
    ts_col = _find_ts_col(df.columns.tolist())
    if ts_col is None:
        raise ValueError(f"No timestamp column found in {path}")
    df = df.rename(columns={ts_col: 'timestamp'})
    df = df.sort_values('timestamp')
    df = df.reset_index(drop=True)
    # map data columns by prefix
    if expected_prefix == 'ACC':
        x_col = next((c for c in ['x', 'acc_x', 'ACC_x', 'X'] if c in df.columns), None)
        y_col = next((c for c in ['y', 'acc_y', 'ACC_y', 'Y'] if c in df.columns), None)
        z_col = next((c for c in ['z', 'acc_z', 'ACC_z', 'Z'] if c in df.columns), None)
        if not all([x_col, y_col, z_col]):
            raise ValueError(f"ACC columns missing in {path}")
        keep = ['timestamp', x_col, y_col, z_col]
        df = df[keep]
        df.columns = ['timestamp', 'ACC_x', 'ACC_y', 'ACC_z']
    elif expected_prefix == 'BVP':
        bvp_col = next((c for c in ['bvp', 'BVP'] if c in df.columns), None)
        if not bvp_col:
            raise ValueError(f"BVP column missing in {path}")
        keep = ['timestamp', bvp_col]
        df = df[keep]
        df.columns = ['timestamp', 'BVP']
    elif expected_prefix == 'EDA':
        eda_col = next((c for c in ['eda', 'EDA'] if c in df.columns), None)
        if not eda_col:
            raise ValueError(f"EDA column missing in {path}")
        keep = ['timestamp', eda_col]
        df = df[keep]
        df.columns = ['timestamp', 'EDA']
    elif expected_prefix == 'TEMP':
        t_col = next((c for c in ['temperature', 'temp', 'TEMP'] if c in df.columns), None)
        if not t_col:
            raise ValueError(f"TEMP column missing in {path}")
        keep = ['timestamp', t_col]
        df = df[keep]
        df.columns = ['timestamp', 'TEMP']
    else:
        raise ValueError("Unknown prefix")
    # numeric and drop NaNs
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)
    return df, 'timestamp'


def _build_uniform_64hz_timeline(start_ts: int, end_ts: int) -> np.ndarray:
    duration_sec = max(1e-6, (end_ts - start_ts) / 1_000_000.0)
    target_samples = int(round(duration_sec * 64))
    target_samples = max(target_samples, 1)
    base = np.linspace(0.0, 1.0, target_samples)
    ts = start_ts + base * (end_ts - start_ts)
    return ts.astype(np.int64)


def _interp_to_timeline(src_ts: np.ndarray, src_vals: np.ndarray, dst_ts: np.ndarray) -> np.ndarray:
    # ensure strictly increasing
    order = np.argsort(src_ts)
    x = src_ts[order].astype(np.float64)
    y = src_vals[order].astype(np.float64)
    # clip endpoints
    x0, x1 = float(x[0]), float(x[-1])
    t = dst_ts.astype(np.float64)
    t = np.clip(t, x0, x1)
    return np.interp(t, x, y)


def _eda_decompose_05hz(eda_64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # mirror v7: butter lowpass 0.05Hz order=2
    fs = 64.0
    nyq = 0.5 * fs
    cutoff = 0.05 / nyq
    cutoff = max(min(cutoff, 0.99), 1e-4)
    sos = signal.butter(2, cutoff, btype='low', output='sos')
    eda_tonic = signal.sosfilt(sos, eda_64)
    eda_phasic = eda_64 - eda_tonic
    return eda_phasic.astype(np.float32), eda_tonic.astype(np.float32)


def _rolling_stats(series: pd.Series, window_size: int) -> pd.DataFrame:
    w = series.rolling(window=window_size, center=False, min_periods=1)
    stats = pd.DataFrame({
        f'{series.name}_mean': w.mean(),
        f'{series.name}_std': w.std(ddof=0),
        f'{series.name}_min': w.min(),
        f'{series.name}_max': w.max(),
    })
    # slope as in v7
    slope = w.apply(lambda x: (x.iloc[-1] - x.iloc[0]) / max(len(x), 1), raw=False)
    stats[f'{series.name}_slope'] = slope
    return stats


def process_participant_folder(participant_folder: str, output_with_datetime: bool = True) -> Optional[str]:
    try:
        participant_id = os.path.basename(participant_folder).split('#')[1]
        # find rawData_to_csv*
        csv_dir = None
        for folder in os.listdir(participant_folder):
            if folder.startswith('rawData_to_csv'):
                csv_dir = os.path.join(participant_folder, folder)
                break
        if not csv_dir or not os.path.isdir(csv_dir):
            print(f"No rawData_to_csv* in {participant_folder}")
            return None
        acc_path = os.path.join(csv_dir, f'P{participant_id}_ACC.csv')
        bvp_path = os.path.join(csv_dir, f'P{participant_id}_BVP.csv')
        eda_path = os.path.join(csv_dir, f'P{participant_id}_EDA.csv')
        temp_path = os.path.join(csv_dir, f'P{participant_id}_TEMP.csv')
        for p in [acc_path, bvp_path, eda_path, temp_path]:
            if not os.path.exists(p):
                print(f"Missing file: {p}")
                return None
        acc_df, _ = _read_csv_detect_columns(acc_path, 'ACC')
        bvp_df, _ = _read_csv_detect_columns(bvp_path, 'BVP')
        eda_df, _ = _read_csv_detect_columns(eda_path, 'EDA')
        temp_df, _ = _read_csv_detect_columns(temp_path, 'TEMP')
        # time bounds
        start_ts = int(max(acc_df['timestamp'].min(), bvp_df['timestamp'].min(), eda_df['timestamp'].min(), temp_df['timestamp'].min()))
        end_ts = int(min(acc_df['timestamp'].max(), bvp_df['timestamp'].max(), eda_df['timestamp'].max(), temp_df['timestamp'].max()))
        if end_ts <= start_ts:
            print(f"No overlap time range for {participant_folder}")
            return None
        # uniform 64Hz timeline
        dst_ts = _build_uniform_64hz_timeline(start_ts, end_ts)
        # interpolate to timeline
        acc_x = _interp_to_timeline(acc_df['timestamp'].values, acc_df['ACC_x'].values, dst_ts)
        acc_y = _interp_to_timeline(acc_df['timestamp'].values, acc_df['ACC_y'].values, dst_ts)
        acc_z = _interp_to_timeline(acc_df['timestamp'].values, acc_df['ACC_z'].values, dst_ts)
        bvp = _interp_to_timeline(bvp_df['timestamp'].values, bvp_df['BVP'].values, dst_ts)
        eda = _interp_to_timeline(eda_df['timestamp'].values, eda_df['EDA'].values, dst_ts)
        temp = _interp_to_timeline(temp_df['timestamp'].values, temp_df['TEMP'].values, dst_ts)
        eda_phasic, eda_tonic = _eda_decompose_05hz(eda.astype(np.float32))
        # build DataFrame
        df = pd.DataFrame({
            'ACC_x': acc_x.astype(np.float32),
            'ACC_y': acc_y.astype(np.float32),
            'ACC_z': acc_z.astype(np.float32),
            'EDA': eda.astype(np.float32),
            'TEMP': temp.astype(np.float32),
            'BVP': bvp.astype(np.float32),
            'EDA_phasic': eda_phasic,
            'EDA_tonic': eda_tonic,
        })
        # rolling stats per v7 on 64Hz with window_size=320
        window_size = 320
        for sig in ['BVP', 'EDA', 'TEMP', 'EDA_phasic', 'EDA_tonic']:
            stats = _rolling_stats(df[sig], window_size)
            df = pd.concat([df, stats], axis=1)
        df = df.fillna(method='ffill').fillna(0.0)
        # attach subject and DateTime
        df['subject'] = int(participant_id)
        if output_with_datetime:
            dt_strings = [convert_timestamp(int(ts)) for ts in dst_ts]
            df_out = df.copy()
            df_out.insert(0, 'DateTime', dt_strings)
        else:
            df_out = df
        # reorder columns to v7 model order
        loader = WristDataLoader_v7('')
        model_cols = loader.model_feature_cols
        final_cols = (['DateTime'] if output_with_datetime else []) + model_cols + ['subject']
        df_out = df_out[final_cols]
        out_path = os.path.join(participant_folder, f'P{participant_id}_Prepared_withDatetime_v7.csv') if output_with_datetime else os.path.join(participant_folder, f'P{participant_id}_Prepared_v7.csv')
        df_out.to_csv(out_path, index=False)
        print(f"Created {out_path} with shape {df_out.shape}")
        return out_path
    except Exception as e:
        print(f"Error processing {participant_folder}: {str(e)}")
        import traceback as _tb
        _tb.print_exc()
        return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--participants_dir', type=str, default='ParticipantData/Brooklyn/ParticipantData')
    parser.add_argument('--pattern', type=str, default='Participant#*')
    args = parser.parse_args()

    folders = sorted(glob.glob(os.path.join(args.participants_dir, args.pattern)))
    print(f"Found {len(folders)} participant folders under {args.participants_dir}")
    ok = 0
    for f in folders:
        if os.path.isdir(f):
            res = process_participant_folder(f, output_with_datetime=True)
            if res:
                ok += 1
    print(f"Processed {ok}/{len(folders)} participants")


if __name__ == '__main__':
    main()
