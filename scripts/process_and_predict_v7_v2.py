import os
import sys
import glob
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from models.wrist_data_loader_v7_v2 import WristDataLoader_v7
from models.wrist_model_v7_v2 import WristModel_v7


def _find_latest_scaler(models_dir: str) -> str:
    cands = [os.path.join(models_dir, f) for f in os.listdir(models_dir) if f.startswith('scaler_v7_') and f.endswith('.pkl')]
    if not cands:
        raise FileNotFoundError("No scaler_v7_*.pkl found")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def _find_default_fold_models(models_dir: str) -> List[str]:
    cv_dir = os.path.join(models_dir, 'v7_cv')
    paths = [os.path.join(cv_dir, f'fold_{i}_best_state.pth') for i in range(1, 6)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Missing 5-fold model state files: " + ", ".join(missing))
    return paths


def _load_scaler(path: str):
    import pickle
    with open(path, 'rb') as f:
        return pickle.load(f)


def _load_model(model_path: str, params: dict) -> Tuple[torch.nn.Module, torch.device]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WristModel_v7(
        input_size=33,
        hidden_size=params.get('hidden_size', 256),
        num_layers=params.get('num_layers', 3),
        num_transformer_layers=params.get('num_transformer_layers', 2),
        num_heads=params.get('num_heads', 4),
        attention_dropout=params.get('attention_dropout', 0.18),
        ff_mult=params.get('ff_mult', 4),
        dropout=params.get('dropout', 0.397),
        num_classes=3,
        bidirectional=True,
        use_rope=True,
    ).to(device)
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'], strict=True)
    else:
        model.load_state_dict(state, strict=True)
    model.eval()
    return model, device


def _windowize(features: np.ndarray, window_size: int, step_size: int) -> List[np.ndarray]:
    windows = []
    for i in range(0, features.shape[0] - window_size + 1, step_size):
        w = features[i:i+window_size]
        if w.shape[0] == window_size:
            windows.append(w)
    return windows


def _predict_windows(model: torch.nn.Module, device: torch.device, scaler, windows: List[np.ndarray], batch_size: int = 256) -> np.ndarray:
    preds = []
    idx = 0
    while idx < len(windows):
        batch = windows[idx: idx + batch_size]
        idx += len(batch)
        X = np.stack(batch, axis=0).astype(np.float32)  # [B,T,F]
        # transform per-sample using global scaler (as training)
        B, T, Fdim = X.shape
        X_2d = X.reshape(B*T, Fdim)
        X_2d = scaler.transform(X_2d)
        X = X_2d.reshape(B, T, Fdim)
        xt = torch.from_numpy(X).to(device)
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
            logits = model(xt, return_logits=True)
            batch_preds = logits.argmax(dim=1).detach().cpu().numpy()
        preds.extend(batch_preds.tolist())
    return np.array(preds, dtype=np.int64)


def _predict_windows_ensemble(models: List[torch.nn.Module], device: torch.device, scalers: List, windows: List[np.ndarray], batch_size: int = 256) -> np.ndarray:
    num_models = len(models)
    preds = []
    idx = 0
    while idx < len(windows):
        batch = windows[idx: idx + batch_size]
        idx += len(batch)
        X = np.stack(batch, axis=0).astype(np.float32)  # [B,T,F]
        B, T, Fdim = X.shape
        cum_logits = None
        for m_idx in range(num_models):
            scaler = scalers[m_idx]
            X_2d = X.reshape(B*T, Fdim)
            X_tf = scaler.transform(X_2d).reshape(B, T, Fdim)
            xt = torch.from_numpy(X_tf).to(device)
            with torch.no_grad(), torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                logits = models[m_idx](xt, return_logits=True)  # [B,C]
            if cum_logits is None:
                cum_logits = logits.detach()
            else:
                cum_logits = cum_logits + logits.detach()
        batch_preds = cum_logits.argmax(dim=1).cpu().numpy()
        preds.extend(batch_preds.tolist())
    return np.array(preds, dtype=np.int64)


def _assign_series(num_samples: int, window_size: int, step_size: int, window_preds: np.ndarray, mode: str) -> np.ndarray:
    """Map window-level predictions to per-timestep labels.
    mode in {'vote','full','center'}.
    - vote: majority vote across overlapping windows (dense labels)
    - full: fill each window span with its label (last-wins on overlaps)
    - center: label only window centers; others are NaN
    """
    if mode == 'vote':
        votes = np.zeros((num_samples, 3), dtype=np.int32)
        w_idx = 0
        for start in range(0, num_samples - window_size + 1, step_size):
            end = start + window_size
            c = int(window_preds[w_idx])
            votes[start:end, c] += 1
            w_idx += 1
        labels = votes.argmax(axis=1).astype(float)
        return labels
    elif mode == 'full':
        labels = np.full((num_samples,), np.nan, dtype=float)
        w_idx = 0
        for start in range(0, num_samples - window_size + 1, step_size):
            end = start + window_size
            c = float(window_preds[w_idx])
            labels[start:end] = c
            w_idx += 1
        return labels
    else:  # center
        labels = np.full((num_samples,), np.nan, dtype=float)
        w_idx = 0
        half = window_size // 2
        for start in range(0, num_samples - window_size + 1, step_size):
            center = start + half
            c = float(window_preds[w_idx])
            labels[center] = c
            w_idx += 1
        return labels


def process_one_participant(folder: str, model_path: str, scaler_path: str, params: dict, window_size: int = 320, overlap_ratio: float = 0.5, assign: str = 'center', model_paths_multi: List[str] = None, scaler_paths_multi: List[str] = None) -> bool:
    try:
        participant_id = os.path.basename(folder).split('#')[1]
        prepared_path = os.path.join(folder, f'P{participant_id}_Prepared_withDatetime_v7.csv')
        if not os.path.exists(prepared_path):
            print(f"Prepared file not found: {prepared_path}")
            return False
        df = pd.read_csv(prepared_path)
        loader = WristDataLoader_v7('')
        model_cols = loader.model_feature_cols
        if not all(c in df.columns for c in model_cols):
            print(f"Missing required model columns in {prepared_path}")
            return False
        features = df[model_cols].values.astype(np.float32)
        step_size = max(1, int(window_size * (1.0 - overlap_ratio)))
        windows = _windowize(features, window_size, step_size)
        if not windows:
            print(f"No windows created for {folder}")
            return False
        # load single or multiple models/scalers
        if model_paths_multi:
            models = []
            scalers = []
            # if scaler_paths_multi not given, reuse single scaler_path for all
            if scaler_paths_multi is None or len(scaler_paths_multi) == 0:
                base_scaler = _load_scaler(scaler_path)
                scaler_paths_multi = [None] * len(model_paths_multi)
            for i, mp in enumerate(model_paths_multi):
                m, device = _load_model(mp, params)
                models.append(m)
                sc = _load_scaler(scaler_paths_multi[i]) if scaler_paths_multi[i] else base_scaler
                scalers.append(sc)
            win_preds = _predict_windows_ensemble(models, device, scalers, windows)
        else:
            scaler = _load_scaler(scaler_path)
            model, device = _load_model(model_path, params)
            win_preds = _predict_windows(model, device, scaler, windows)
        # save window-level predictions for transparency
        rows = []
        w_idx = 0
        for start in range(0, features.shape[0] - window_size + 1, step_size):
            end = start + window_size
            center = start + window_size // 2
            rows.append((start, end, center, int(win_preds[w_idx])))
            w_idx += 1
        win_df = pd.DataFrame(rows, columns=['start_index','end_index','center_index','predicted_label'])
        win_path = os.path.join(folder, f'P{participant_id}_window_predictions_v7.csv')
        win_df.to_csv(win_path, index=False)
        # map to per-timestep series
        series_preds = _assign_series(features.shape[0], window_size, step_size, win_preds, mode=assign)
        label_text = {0: 'Baseline', 1: 'Stress', 2: 'Amusement/Meditation'}
        emo = [label_text[int(x)] if not np.isnan(x) else None for x in series_preds]
        out_df = pd.DataFrame({
            'predicted_label': series_preds,
            'emotional_state': emo
        })
        out_path = os.path.join(folder, f'P{participant_id}_predictions_v7.csv')
        out_df.to_csv(out_path, index=False)
        print(f"Saved predictions: {out_path} and {win_path}")
        return True
    except Exception as e:
        print(f"Error processing {folder}: {str(e)}")
        import traceback as _tb
        _tb.print_exc()
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--participants_dir', type=str, default='ParticipantData/Brooklyn/ParticipantData')
    parser.add_argument('--pattern', type=str, default='Participant#*')
    parser.add_argument('--model_path', type=str, default='')
    parser.add_argument('--scaler_path', type=str, default='')
    parser.add_argument('--window_size', type=int, default=320)
    parser.add_argument('--overlap_ratio', type=float, default=0.5)
    parser.add_argument('--model_paths', type=str, default='')
    parser.add_argument('--scaler_paths', type=str, default='')
    parser.add_argument('--assign', type=str, default='center', choices=['center','full','vote'])
    args = parser.parse_args()

    if not args.scaler_path:
        args.scaler_path = _find_latest_scaler(os.path.join(parent_dir, 'models'))

    params = {
        'hidden_size': 256,
        'num_layers': 3,
        'num_transformer_layers': 2,
        'num_heads': 4,
        'attention_dropout': 0.1800170052944527,
        'ff_mult': 4,
        'dropout': 0.39695846277645586,
    }

    folders = sorted(glob.glob(os.path.join(args.participants_dir, args.pattern)))
    ok = 0
    model_paths_multi = [p for p in args.model_paths.split(',') if p.strip()] if args.model_paths else []
    scaler_paths_multi = [p for p in args.scaler_paths.split(',') if p.strip()] if args.scaler_paths else []
    if not model_paths_multi and not args.model_path:
        model_paths_multi = _find_default_fold_models(os.path.join(parent_dir, 'models'))

    for f in folders:
        if os.path.isdir(f):
            ok += 1 if process_one_participant(
                f,
                args.model_path,
                args.scaler_path,
                params,
                args.window_size,
                args.overlap_ratio,
                args.assign,
                model_paths_multi=model_paths_multi,
                scaler_paths_multi=scaler_paths_multi,
            ) else 0
    print(f"Predicted {ok}/{len(folders)} participants")


if __name__ == '__main__':
    main()
