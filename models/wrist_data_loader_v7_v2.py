import os
import pickle
import pandas as pd
import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch
from typing import List, Optional, Tuple, Dict
import json
import hashlib


class WristDataset_v7(Dataset):
    def __init__(self, windows, labels, subjects, model_feature_cols,
                 augment=False, augment_prob=0.2,
                 time_mask_prob=0.3, channel_drop_prob=0.2, time_warp_prob=0.2):
        self.windows = windows
        self.labels = labels
        self.subjects = subjects
        self.model_feature_cols = model_feature_cols
        self.augment = augment
        self.augment_prob = augment_prob
        self.time_mask_prob = time_mask_prob
        self.channel_drop_prob = channel_drop_prob
        self.time_warp_prob = time_warp_prob

        # Indices for raw channels to which augmentation applies
        self.idx_acc_x = self.model_feature_cols.index('ACC_x')
        self.idx_acc_y = self.model_feature_cols.index('ACC_y')
        self.idx_acc_z = self.model_feature_cols.index('ACC_z')
        self.idx_eda = self.model_feature_cols.index('EDA')
        self.idx_temp = self.model_feature_cols.index('TEMP')
        self.idx_bvp = self.model_feature_cols.index('BVP')
        self.raw_indices = [self.idx_acc_x, self.idx_acc_y, self.idx_acc_z, self.idx_eda, self.idx_temp, self.idx_bvp]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        features = self.windows[idx].copy()
        label = self.labels[idx]
        subject = self.subjects[idx]
        if self.augment:
            features = self.apply_augmentations(features)
        return (
            torch.FloatTensor(features),
            torch.LongTensor([label])[0],
            torch.LongTensor([subject])[0]
        )

    def apply_augmentations(self, x: np.ndarray) -> np.ndarray:
        # Basic jitter
        if np.random.rand() < self.augment_prob:
            noise_std = 0.01
            x[:, self.raw_indices] += np.random.normal(0.0, noise_std, size=(x.shape[0], len(self.raw_indices)))
        # Magnitude scaling
        if np.random.rand() < self.augment_prob:
            scale = np.random.uniform(0.9, 1.1)
            x[:, self.raw_indices] *= scale
        # Small temporal shift
        if np.random.rand() < self.augment_prob:
            shift = np.random.randint(-8, 9)
            if shift != 0:
                # non-wrapping shift with edge-value padding to avoid unnatural wrap-around
                if shift > 0:
                    x[shift:, :] = x[:-shift, :]
                    x[:shift, :] = x[0:1, :]
                else:
                    s = -shift
                    x[:-s, :] = x[s:, :]
                    x[-s:, :] = x[-1:, :]
        # Random small rotation for ACC axes
        if np.random.rand() < self.augment_prob:
            x[:, [self.idx_acc_x, self.idx_acc_y, self.idx_acc_z]] = self.random_rotate_acc(
                x[:, [self.idx_acc_x, self.idx_acc_y, self.idx_acc_z]]
            )
        # Time mask (zero out a small contiguous time span for raw channels)
        if np.random.rand() < self.time_mask_prob:
            T = x.shape[0]
            mask_len = np.random.randint(8, 24)
            start = np.random.randint(0, max(1, T - mask_len))
            x[start:start+mask_len, self.raw_indices] = 0.0
        # Channel drop (drop one raw channel for entire window)
        if np.random.rand() < self.channel_drop_prob:
            drop_idx = np.random.choice(self.raw_indices)
            x[:, drop_idx] = 0.0
        # Time warp (slight stretch/compress then resample back)
        if np.random.rand() < self.time_warp_prob:
            T, F = x.shape
            warp = np.random.uniform(0.9, 1.1)
            new_T = int(np.round(T * warp))
            base = np.linspace(0, 1, T)
            base_new = np.linspace(0, 1, new_T)
            x_warp = np.zeros((new_T, F), dtype=x.dtype)
            for f in range(F):
                x_warp[:, f] = np.interp(base_new, base, x[:, f])
            x = np.zeros((T, F), dtype=x.dtype)
            for f in range(F):
                x[:, f] = np.interp(base, base_new, x_warp[:, f])
        return x

    @staticmethod
    def random_rotate_acc(acc_xyz: np.ndarray) -> np.ndarray:
        def rot_x(theta):
            c, s = np.cos(theta), np.sin(theta)
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        def rot_y(theta):
            c, s = np.cos(theta), np.sin(theta)
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        def rot_z(theta):
            c, s = np.cos(theta), np.sin(theta)
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        angles = np.random.uniform(-np.pi/36, np.pi/36, size=3)
        R = rot_z(angles[2]) @ rot_y(angles[1]) @ rot_x(angles[0])
        return acc_xyz @ R.T


class WristDataLoader_v7:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.fs_dict = {'ACC': 32, 'BVP': 64, 'EDA': 4, 'TEMP': 4}
        self.model_feature_cols = [
            'ACC_x', 'ACC_y', 'ACC_z', 'EDA', 'TEMP', 'BVP', 'EDA_phasic', 'EDA_tonic',
            'BVP_mean', 'BVP_std', 'BVP_min', 'BVP_max', 'BVP_slope',
            'EDA_mean', 'EDA_std', 'EDA_min', 'EDA_max', 'EDA_slope',
            'TEMP_mean', 'TEMP_std', 'TEMP_min', 'TEMP_max', 'TEMP_slope',
            'EDA_phasic_mean', 'EDA_phasic_std', 'EDA_phasic_min', 'EDA_phasic_max', 'EDA_phasic_slope',
            'EDA_tonic_mean', 'EDA_tonic_std', 'EDA_tonic_min', 'EDA_tonic_max', 'EDA_tonic_slope'
        ]
        self.scaler_feature_cols = ['ACC_x', 'ACC_y', 'ACC_z', 'EDA', 'TEMP', 'BVP', 'EDA_phasic', 'EDA_tonic']
        self.target_freq = 64
        # in-process cache shared across loader instances in the same Python process
        # key: ('winset', tuple(sorted(subjects)), window_size, overlap_ratio)
        # val: (windows:list[np.ndarray], labels:list[int], subjects:list[int], starts:list[int])
        if not hasattr(self.__class__, 'INPROC_CACHE'):
            self.__class__.INPROC_CACHE = {}

    def process_labels(self, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        processed_labels = np.zeros_like(labels)
        processed_labels[labels == 1] = 0
        processed_labels[labels == 2] = 1
        processed_labels[(labels == 3) | (labels == 4)] = 2
        valid_mask = ((labels == 1) | (labels == 2) | (labels == 3) | (labels == 4))
        return processed_labels, valid_mask

    def load_subject_data(self, subject_id: int):
        subject_path = os.path.join(self.data_path, f'S{subject_id}', f'S{subject_id}.pkl')
        print(f"Loading data from: {subject_path}")
        if not os.path.exists(subject_path):
            print(f"File not found: {subject_path}")
            subject_dir = os.path.dirname(subject_path)
            if not os.path.exists(subject_dir):
                print(f"Subject directory not found: {subject_dir}")
            if os.path.exists(self.data_path):
                print(f"Available subjects in {self.data_path}:")
                print(os.listdir(self.data_path))
            return None, None
        try:
            with open(subject_path, 'rb') as f:
                data = pickle.load(f, encoding='latin1')
                print(f"Successfully loaded data for subject {subject_id}")
                return data['signal']['wrist'], data['label']
        except Exception as e:
            print(f"Error loading data for subject {subject_id}: {str(e)}")
            return None, None

    @staticmethod
    def resample_to_64(signal_arr: np.ndarray, orig_fs: int, target_fs: int = 64) -> np.ndarray:
        if orig_fs == target_fs:
            return signal_arr
        up = target_fs
        down = orig_fs
        return signal.resample_poly(signal_arr, up, down)

    def decompose_eda(self, eda_signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nyq = 0.5 * self.target_freq
        cutoff = 0.05 / nyq
        cutoff = max(min(cutoff, 0.99), 1e-4)
        sos = signal.butter(2, cutoff, btype='low', output='sos')
        eda_tonic = signal.sosfilt(sos, eda_signal)
        eda_phasic = eda_signal - eda_tonic
        return eda_phasic, eda_tonic

    def preprocess_and_align_data(self, signals: Dict[str, np.ndarray], labels: np.ndarray, subject_id: int) -> pd.DataFrame:
        print(f"\nPreprocessing data for subject {subject_id}...")
        eda = self.resample_to_64(np.asarray(signals['EDA']).squeeze(), self.fs_dict['EDA'])
        bvp = self.resample_to_64(np.asarray(signals['BVP']).squeeze(), self.fs_dict['BVP'])
        acc = np.asarray(signals['ACC'])
        acc_x = self.resample_to_64(acc[:, 0], self.fs_dict['ACC'])
        acc_y = self.resample_to_64(acc[:, 1], self.fs_dict['ACC'])
        acc_z = self.resample_to_64(acc[:, 2], self.fs_dict['ACC'])
        temp = self.resample_to_64(np.asarray(signals['TEMP']).squeeze(), self.fs_dict['TEMP'])

        duration = len(labels) / 700.0
        target_samples = int(duration * self.target_freq)
        time_64hz = np.linspace(0, duration, target_samples)
        time_labels = np.linspace(0, duration, len(labels))
        label_indices = np.searchsorted(time_labels, time_64hz)
        label_indices = np.clip(label_indices, 0, len(labels) - 1)
        labels_interp = labels[label_indices]

        def fit_length(arr: np.ndarray, L: int) -> np.ndarray:
            if len(arr) >= L:
                return arr[:L]
            return np.pad(arr, (0, L - len(arr)), mode='edge')

        acc_x = fit_length(acc_x, target_samples)
        acc_y = fit_length(acc_y, target_samples)
        acc_z = fit_length(acc_z, target_samples)
        eda = fit_length(eda, target_samples)
        bvp = fit_length(bvp, target_samples)
        temp = fit_length(temp, target_samples)

        eda_phasic, eda_tonic = self.decompose_eda(eda)

        aligned_df = pd.DataFrame({
            'ACC_x': acc_x,
            'ACC_y': acc_y,
            'ACC_z': acc_z,
            'EDA': eda,
            'TEMP': temp,
            'BVP': bvp,
            'EDA_phasic': eda_phasic,
            'EDA_tonic': eda_tonic,
            'subject': subject_id,
            'label': labels_interp
        })

        window_size = 320
        def calculate_stats(signal_name, signal_data):
            s = pd.Series(signal_data)
            w = s.rolling(window=window_size, center=False, min_periods=1)
            stats_df = pd.DataFrame({
                f'{signal_name}_mean': w.mean(),
                f'{signal_name}_std': w.std(ddof=0),
                f'{signal_name}_min': w.min(),
                f'{signal_name}_max': w.max(),
            })
            slope = w.apply(lambda x: (x.iloc[-1] - x.iloc[0]) / max(len(x), 1), raw=False)
            stats_df[f'{signal_name}_slope'] = slope
            return stats_df

        for sig in ['BVP', 'EDA', 'TEMP', 'EDA_phasic', 'EDA_tonic']:
            stats_df = calculate_stats(sig, aligned_df[sig])
            aligned_df = pd.concat([aligned_df, stats_df], axis=1)

        aligned_df = aligned_df.ffill().fillna(0.0)
        final_cols = self.model_feature_cols + ['subject', 'label']
        aligned_df = aligned_df[final_cols]
        print(f"Aligned data shape for subject {subject_id}: {aligned_df.shape}")
        return aligned_df

    def _make_windows(self, df: pd.DataFrame, window_size: int, step_size: int) -> Tuple[List[np.ndarray], List[int], List[int], List[int]]:
        windows, labels, subjects, starts = [], [], [], []
        for i in range(0, len(df) - window_size + 1, step_size):
            window = df.iloc[i: i + window_size]
            if len(window) != window_size:
                continue
            processed_labels, valid_mask = self.process_labels(window['label'].values)
            # enforce label purity thresholds to reduce supervision noise
            if np.any(valid_mask):
                valid_ratio = float(valid_mask.mean())
                valid_labels = processed_labels[valid_mask]
                if len(valid_labels) > 0:
                    binc = np.bincount(valid_labels, minlength=3)
                    mode = int(binc.argmax())
                    mode_ratio = float(binc.max()) / float(len(valid_labels))
                    # thresholds can be tuned; start with conservative defaults
                    min_valid_ratio = 0.6
                    min_mode_ratio = 0.5
                    if (valid_ratio >= min_valid_ratio) and (mode_ratio >= min_mode_ratio):
                        windows.append(window[self.model_feature_cols].values.astype(np.float32))
                        labels.append(mode)
                        subjects.append(int(window['subject'].values[0]))
                        starts.append(i)
        return windows, labels, subjects, starts

    def _signature_dict(self, window_size: int, overlap_ratio: float) -> Dict:
        return {
            'version': 'v7',
            'target_freq': int(self.target_freq),
            'window_size': int(window_size),
            'overlap_ratio': float(overlap_ratio),
            'model_feature_cols': self.model_feature_cols,
            'scaler_feature_cols': self.scaler_feature_cols,
            'eda_decomposition': 'butter_lowpass_0.05Hz_order2_causal',
            'resample_method': 'resample_poly',
        }

    def _signature_hash(self, sig: Dict) -> str:
        payload = json.dumps(sig, sort_keys=True)
        return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:10]

    def get_data_by_subject(self, subjects: List[int], window_size: int = 320, overlap_ratio: float = 0.5,
                             cache_dir: Optional[str] = None, windows_cache_dir: Optional[str] = None):
        # in-process fast path
        key = ('winset', tuple(sorted(int(s) for s in subjects)), int(window_size), float(overlap_ratio))
        if key in self.__class__.INPROC_CACHE:
            cw, cl, cs, cst = self.__class__.INPROC_CACHE[key]
            # return deep copies to avoid mutation by downstream normalization
            return [w.copy() for w in cw], list(cl), list(cs), list(cst)
        all_windows, all_labels, all_subjects, all_starts = [], [], [], []
        step_size = max(1, int(window_size * (1.0 - overlap_ratio)))
        print("\nProcessing subjects:", subjects)
        for subject in subjects:
            try:
                print(f"\nProcessing subject {subject}...")
                signals, labels = self.load_subject_data(subject)
                if signals is None or labels is None:
                    print(f"Skipping subject {subject} due to loading error.")
                    continue
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                    aligned_cache = os.path.join(cache_dir, f"S{subject}_aligned_v7.parquet")
                else:
                    aligned_cache = None
                if aligned_cache and os.path.exists(aligned_cache):
                    df = pd.read_parquet(aligned_cache)
                else:
                    df = self.preprocess_and_align_data(signals, labels, subject)
                    if aligned_cache:
                        try:
                            df.to_parquet(aligned_cache, index=False)
                        except Exception:
                            pass

                use_win_cache = windows_cache_dir is not None
                npz_path = None
                meta_path = None
                if use_win_cache:
                    sig = self._signature_dict(window_size, overlap_ratio)
                    sig_hash = self._signature_hash(sig)
                    subj_cache_dir = os.path.join(windows_cache_dir, f"S{subject}")
                    os.makedirs(subj_cache_dir, exist_ok=True)
                    base = f"S{subject}_v7_{sig_hash}"
                    npz_path = os.path.join(subj_cache_dir, base + ".npz")
                    meta_path = os.path.join(subj_cache_dir, base + ".json")

                loaded_from_cache = False
                if npz_path and os.path.exists(npz_path) and os.path.exists(meta_path):
                    try:
                        with open(meta_path, 'r') as mf:
                            meta = json.load(mf)
                        if meta.get('signature_hash') == base.split('_')[-1]:
                            arr = np.load(npz_path, allow_pickle=False)
                            w_arr = arr['windows']
                            y_arr = arr['labels']
                            s_arr = arr['subjects']
                            st_arr = arr['start_indices']
                            for w, y, s, st in zip(w_arr, y_arr, s_arr, st_arr):
                                all_windows.append(w.astype(np.float32, copy=False))
                                all_labels.append(int(y))
                                all_subjects.append(int(s))
                                all_starts.append(int(st))
                            loaded_from_cache = True
                            print(f"Loaded {len(y_arr)} windows for subject {subject} from cache")
                    except Exception:
                        loaded_from_cache = False

                if not loaded_from_cache:
                    windows, lbls, subs, starts = self._make_windows(df, window_size, step_size)
                    all_windows.extend(windows)
                    all_labels.extend(lbls)
                    all_subjects.extend(subs)
                    all_starts.extend(starts)
                    print(f"Created {len(lbls)} windows for subject {subject}")
                    if npz_path:
                        try:
                            w_arr = np.stack(windows, axis=0).astype(np.float32)
                            y_arr = np.array(lbls, dtype=np.int64)
                            s_arr = np.array(subs, dtype=np.int64)
                            st_arr = np.array(starts, dtype=np.int64)
                            np.savez_compressed(npz_path, windows=w_arr, labels=y_arr, subjects=s_arr, start_indices=st_arr)
                            sig = self._signature_dict(window_size, overlap_ratio)
                            meta = {
                                'signature': sig,
                                'signature_hash': self._signature_hash(sig),
                                'num_windows': int(len(lbls)),
                                'label_counts': {int(k): int(v) for k, v in pd.Series(lbls).value_counts().sort_index().to_dict().items()},
                            }
                            with open(meta_path, 'w') as mf:
                                json.dump(meta, mf, indent=2)
                        except Exception:
                            pass
            except Exception as e:
                print(f"Error processing subject {subject}: {str(e)}")
                continue
        if not all_windows:
            raise ValueError("No data available after processing")
        # store immutable copies for reuse within the same Python process
        self.__class__.INPROC_CACHE[key] = (
            [w.copy() for w in all_windows], list(all_labels), list(all_subjects), list(all_starts)
        )
        return all_windows, all_labels, all_subjects, all_starts

    def _apply_normalization_per_window(self, windows: List[np.ndarray]) -> None:
        # normalize all features to stabilize optimization
        for i in range(len(windows)):
            w = windows[i]
            mean = w.mean(axis=0, keepdims=True)
            std = w.std(axis=0, keepdims=True)
            std = np.where(std < 1e-6, 1.0, std)
            windows[i] = (w - mean) / std

    def get_data_loaders_by_subject_sets(
        self,
        train_subjects: List[int],
        valid_subjects: List[int],
        test_subjects: Optional[List[int]] = None,
        batch_size: int = 32,
        window_size: int = 320,
        overlap_ratio: float = 0.5,
        cache_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        windows_cache_dir: Optional[str] = None,
        normalization: str = 'global',
        augment_train: bool = True,
        augment_prob: float = 0.2,
        sampler_type: Optional[str] = None,
        num_workers: int = 12,
    ):
        tr_w, tr_y, tr_s, _ = self.get_data_by_subject(train_subjects, window_size, overlap_ratio, cache_dir, windows_cache_dir)
        va_w, va_y, va_s, _ = self.get_data_by_subject(valid_subjects, window_size, overlap_ratio, cache_dir, windows_cache_dir)
        te_w, te_y, te_s = [], [], []
        if test_subjects:
            te_w, te_y, te_s, _ = self.get_data_by_subject(test_subjects, window_size, overlap_ratio, cache_dir, windows_cache_dir)

        if normalization == 'per_window':
            self._apply_normalization_per_window(tr_w)
            self._apply_normalization_per_window(va_w)
            if te_w:
                self._apply_normalization_per_window(te_w)
        else:
            # fold-level scaler cache keyed by signature + train subjects
            sig = self._signature_dict(window_size, overlap_ratio)
            sig['train_subjects'] = sorted(int(s) for s in train_subjects)
            scaler_hash = self._signature_hash(sig)
            if output_dir is not None:
                os.makedirs(output_dir, exist_ok=True)
                scaler_path = os.path.join(output_dir, f'scaler_v7_{scaler_hash}.pkl')
            else:
                os.makedirs('models', exist_ok=True)
                scaler_path = os.path.join('models', f'scaler_v7_{scaler_hash}.pkl')

            scaler = None
            if os.path.exists(scaler_path):
                try:
                    print(f"\nLoading cached scaler from {scaler_path}...")
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                except Exception:
                    scaler = None

            if scaler is None:
                print("\nFitting new StandardScaler over all 33 features for global normalization...")
                scaler = StandardScaler()
                tr_np = np.array(tr_w)  # [N, T, F]
                F = len(self.model_feature_cols)
                train_features_to_scale = tr_np.reshape(-1, F)
                scaler.fit(train_features_to_scale)
                print(f"Saving the fitted scaler to {scaler_path}...")
                with open(scaler_path, 'wb') as f:
                    pickle.dump(scaler, f)

            for idx in range(len(tr_w)):
                tr_w[idx] = scaler.transform(tr_w[idx])
            for idx in range(len(va_w)):
                va_w[idx] = scaler.transform(va_w[idx])
            for idx in range(len(te_w)):
                te_w[idx] = scaler.transform(te_w[idx])

        train_dataset = WristDataset_v7(tr_w, tr_y, tr_s, self.model_feature_cols,
                                        augment=augment_train, augment_prob=augment_prob)
        valid_dataset = WristDataset_v7(va_w, va_y, va_s, self.model_feature_cols, augment=False)
        test_dataset = WristDataset_v7(te_w, te_y, te_s, self.model_feature_cols, augment=False) if te_w else None

        print("\nFinal Dataset Statistics:")
        print(f"Train set size: {len(train_dataset)}")
        print(f"Validation set size: {len(valid_dataset)}")
        if test_dataset:
            print(f"Test set size: {len(test_dataset)}")

        print("\nLabel Distribution:")
        print("Train:", pd.Series(tr_y).value_counts().sort_index())
        print("Valid:", pd.Series(va_y).value_counts().sort_index())
        if te_w:
            print("Test:", pd.Series(te_y).value_counts().sort_index())

        train_sampler = None
        if sampler_type == 'weighted':
            class_counts = pd.Series(tr_y).value_counts().sort_index().to_dict()
            num_classes = max(class_counts.keys()) + 1
            class_weights = np.zeros(num_classes, dtype=np.float32)
            for c, cnt in class_counts.items():
                class_weights[c] = 1.0 / max(cnt, 1)
            sample_weights = np.array([class_weights[y] for y in tr_y], dtype=np.float32)
            train_sampler = WeightedRandomSampler(weights=torch.from_numpy(sample_weights), num_samples=len(sample_weights), replacement=True)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )
        test_loader = None
        if test_dataset:
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True,
                prefetch_factor=4,
            )
        return train_loader, valid_loader, test_loader


if __name__ == "__main__":
    print("Running v7 data loader smoke test.")
    data_path = r"/scratch/xy2593/wesad-main/data/WESAD"
    loader = WristDataLoader_v7(data_path)
    try:
        train_loader, valid_loader, test_loader = loader.get_data_loaders_by_subject_sets(
            train_subjects=[2, 3], valid_subjects=[4], test_subjects=[5], batch_size=8, overlap_ratio=0.5,
            cache_dir="cache/wesad_v7", windows_cache_dir="cache/wesad_v7/windows", sampler_type='weighted'
        )
        for i, (data, labels, subjects) in enumerate(train_loader):
            print(f"Batch {i+1}: data={data.shape}, labels={labels.shape}, subjects={subjects.shape}")
            break
        print("v7 data loader test completed successfully.")
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()


