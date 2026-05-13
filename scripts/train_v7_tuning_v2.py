import os
import sys
import math
import json
import logging
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
import optuna

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from models.wrist_data_loader_v7_v2 import WristDataLoader_v7
from models.wrist_model_v7_v2 import WristModel_v7
from models.metrics_logger_3class import MetricsLogger


RUN_DATE = datetime.now().strftime('%Y%m%d')
RUN_TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
RUN_DIR = os.path.join(parent_dir, 'models', f'Trial_v7_{RUN_DATE}')
LOG_DIR = os.path.join(parent_dir, 'logs', 'training_logs')
os.makedirs(RUN_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def setup_logger():
    logger = logging.getLogger('training_v7')
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(os.path.join(LOG_DIR, f'training_log_v7_{RUN_TIMESTAMP}.txt'))
    file_handler.setLevel(logging.INFO)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


logger = setup_logger()


def set_seeds(seed: int = 42):
    try:
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(12)
    except Exception:
        pass


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_loss(params, class_counts):
    num_classes = max(class_counts.keys()) + 1
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for c, cnt in class_counts.items():
        counts[c] = cnt

    if params['loss_type'] == 'cb_focal':
        beta = params['cb_beta']
        eff_num = (1.0 - torch.pow(beta, counts)).clamp_min(1e-6)
        cb_weights = ((1.0 - beta) / eff_num)
        cb_weights = cb_weights / cb_weights.mean()  # normalize to mean 1 to stabilize LR
        gamma = params['focal_gamma']

        def loss_fn(logits, target):
            log_probs = F.log_softmax(logits, dim=1)
            probs = torch.exp(log_probs)
            pt = probs.gather(1, target.view(-1,1)).squeeze(1).clamp_min(1e-8)
            focal = torch.pow(1.0 - pt, gamma)
            weights = cb_weights.to(target.device)[target]
            nll = F.nll_loss(log_probs, target, reduction='none')
            return (weights * focal * nll).mean()

        return loss_fn

    elif params['loss_type'] == 'labelsmooth_nll':
        label_smoothing = params['label_smoothing']

        def loss_fn(logits, target):
            log_probs = F.log_softmax(logits, dim=1)
            nll = F.nll_loss(log_probs, target, reduction='none')
            smooth = -log_probs.mean(dim=1)
            return ((1.0 - label_smoothing) * nll + label_smoothing * smooth).mean()

        return loss_fn

    else:
        def loss_fn(logits, target):
            return F.cross_entropy(logits, target)
        return loss_fn


def validate(model, valid_loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for data, target, subject in valid_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = model(data, return_logits=True)
            predicted = logits.argmax(dim=1)
            preds.extend(predicted.cpu().numpy())
            targets.extend(target.cpu().numpy())
    return np.array(preds), np.array(targets)


def train_one_split(params, loader, device, train_subjects, valid_subjects, trial=None, base_step: int = 0):
    train_loader, valid_loader, _ = loader.get_data_loaders_by_subject_sets(
        train_subjects=train_subjects,
        valid_subjects=valid_subjects,
        test_subjects=None,
        batch_size=params['batch_size'],
        window_size=320,
        overlap_ratio=params['overlap_ratio'],
        cache_dir=os.path.join(parent_dir, 'cache', 'wesad_v7'),
        output_dir=os.path.join(parent_dir, 'models', f'Trial_v7_{RUN_DATE}'),
        windows_cache_dir=os.path.join(parent_dir, 'cache', 'wesad_v7', 'windows'),
        normalization='global',
        augment_train=True,
        augment_prob=0.2,
        sampler_type=params['sampler_type'],
        num_workers=params['num_workers'],
    )

    # Rebuild DataLoaders to enforce per-worker single-thread BLAS and deeper prefetch
    from torch.utils.data import DataLoader

    def _dl_worker_init_fn(worker_id):
        import os as _os
        _os.environ["OMP_NUM_THREADS"] = "1"
        _os.environ["MKL_NUM_THREADS"] = "1"
        _os.environ["OPENBLAS_NUM_THREADS"] = "1"
        _os.environ["NUMEXPR_NUM_THREADS"] = "1"

    def _rebuild_loader(orig_loader):
        return DataLoader(
            orig_loader.dataset,
            batch_size=orig_loader.batch_size,
            shuffle=(orig_loader.sampler is None),
            sampler=orig_loader.sampler,
            num_workers=params['num_workers'],
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=8,
            worker_init_fn=_dl_worker_init_fn,
        )

    # disable the heaviest CPU-side augmentations on the training dataset
    try:
        if hasattr(train_loader, 'dataset'):
            ds = train_loader.dataset
            if hasattr(ds, 'augment'):
                ds.augment = False  # move all augmentations to GPU side
            if hasattr(ds, 'time_warp_prob'):
                ds.time_warp_prob = 0.0
            # override ACC rotation to identity to keep other augmentations
            if hasattr(ds, 'random_rotate_acc'):
                ds.random_rotate_acc = (lambda acc_xyz: acc_xyz)
    except Exception:
        pass

    train_loader = _rebuild_loader(train_loader)
    valid_loader = _rebuild_loader(valid_loader)

    model = WristModel_v7(
        input_size=33,
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        num_transformer_layers=params['num_transformer_layers'],
        num_heads=params['num_heads'],
        attention_dropout=params['attention_dropout'],
        ff_mult=params['ff_mult'],
        dropout=params['dropout'],
        num_classes=3,
        bidirectional=True,
        use_rope=True,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=params['learning_rate'],
        weight_decay=float(params['weight_decay'])
    )

    num_training_steps = len(train_loader) * params['epochs']
    num_warmup_steps = int(num_training_steps * params['warmup_ratio'])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps,
        num_training_steps,
        params['num_cycles']
    )

    # Real counts from dataset for loss
    unique, counts_arr = np.unique(train_loader.dataset.labels, return_counts=True)
    class_counts = {int(u): int(c) for u, c in zip(unique, counts_arr)}
    loss_fn = build_loss(params, class_counts)

    scaler = torch.amp.GradScaler('cuda', enabled=(params['use_amp'] and torch.cuda.is_available()))

    best_macro_f1 = -1.0
    best_state = None
    patience_counter = 0

    for epoch in range(params['epochs']):
        model.train()
        for batch_idx, (data, target, subject) in enumerate(train_loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # GPU-side augmentations (only for training): jitter/scale/shift/mask/channel_drop, optional ACC rotate/time_warp
            if params.get('gpu_augment', True):
                B, T, Fdim = data.shape
                # jitter
                noise_std = 0.01
                data = data + noise_std * torch.randn_like(data)
                # magnitude scale for raw channels indices if available (0..5,6,7 were original raw features)
                scale = (0.95 + 0.1 * torch.rand((B, 1, 1), device=data.device))
                data = data * scale
                # small temporal shift with edge padding
                max_shift = 8
                shifts = torch.randint(-max_shift, max_shift + 1, (B,), device=data.device)
                for b in range(B):
                    s = int(shifts[b].item())
                    if s > 0:
                        src = data[b].clone()
                        data[b, s:, :] = src[:-s, :]
                        data[b, :s, :] = src[:1, :].expand(s, src.size(1))
                    elif s < 0:
                        s = -s
                        src = data[b].clone()
                        data[b, :-s, :] = src[s:, :]
                        data[b, -s:, :] = src[-1:, :].expand(s, src.size(1))
                # time mask (contiguous)
                mask_len = torch.randint(8, 24, (B,), device=data.device)
                starts = torch.randint(0, T - 23, (B,), device=data.device)
                for b in range(B):
                    mlen = int(mask_len[b].item())
                    st = int(starts[b].item())
                    data[b, st:st+mlen, :] = 0.0
                # channel drop (drop one channel per sample)
                drop_idx = torch.randint(0, Fdim, (B,), device=data.device)
                for b in range(B):
                    data[b, :, drop_idx[b]] = 0.0

                # optional ACC rotation (disabled by default to keep cost low)
                if params.get('gpu_acc_rotate', False):
                    # assume acc channels at [0,1,2]
                    acc = data[:, :, 0:3]
                    angles = (torch.rand((B, 3), device=data.device) - 0.5) * (2.0 * math.pi / 36.0)
                    cx, sx = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
                    cy, sy = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
                    cz, sz = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])
                    Rx = torch.stack([torch.ones_like(cx), torch.zeros_like(cx), torch.zeros_like(cx),
                                      torch.zeros_like(cx), cx, -sx,
                                      torch.zeros_like(cx), sx, cx], dim=-1).view(B,3,3)
                    Ry = torch.stack([cy, torch.zeros_like(cy), sy,
                                      torch.zeros_like(cy), torch.ones_like(cy), torch.zeros_like(cy),
                                      -sy, torch.zeros_like(cy), cy], dim=-1).view(B,3,3)
                    Rz = torch.stack([cz, -sz, torch.zeros_like(cz),
                                      sz, cz, torch.zeros_like(cz),
                                      torch.zeros_like(cz), torch.zeros_like(cz), torch.ones_like(cz)], dim=-1).view(B,3,3)
                    R = torch.bmm(Rz, torch.bmm(Ry, Rx))
                    acc = torch.bmm(acc.view(B*T,1,3), R.repeat_interleave(T, dim=0)).view(B,T,3)
                    data[:, :, 0:3] = acc

                # optional time_warp using interpolate (disabled by default)
                if params.get('gpu_time_warp', False):
                    warp = 0.9 + 0.2 * torch.rand((B,), device=data.device)
                    base = torch.linspace(0, 1, T, device=data.device)
                    for b in range(B):
                        new_T = int(torch.round(T * warp[b]).item())
                        x_b = data[b].transpose(0,1).unsqueeze(0)  # [1,F,T]
                        x_w = F.interpolate(x_b, size=new_T, mode='linear', align_corners=False)
                        x_r = F.interpolate(x_w, size=T, mode='linear', align_corners=False)
                        data[b] = x_r.squeeze(0).transpose(0,1)

            with torch.amp.autocast('cuda', enabled=(params['use_amp'] and torch.cuda.is_available())):
                logits = model(data, return_logits=True)
                loss = loss_fn(logits, target)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(params['clip_max_norm']))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        preds, targets = validate(model, valid_loader, device)
        macro_f1 = f1_score(targets, preds, average='macro')

        # Report intermediate value to Optuna and allow pruning
        if trial is not None:
            step = base_step + epoch
            trial.report(float(macro_f1), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        improved = False
        if macro_f1 > best_macro_f1 + params['min_delta']:
            best_macro_f1 = macro_f1
            patience_counter = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            improved = True
        else:
            patience_counter += 1
            if patience_counter >= params['patience']:
                break

        if (epoch % 5 == 0) or improved:
            mlogger = MetricsLogger()
            metrics = mlogger.calculate_metrics(targets, preds, dataset_name='valid')
            logger.info(f"\nEpoch {epoch} detailed metrics:")
            mlogger.print_metrics(metrics, logger=logger)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    return best_macro_f1


def objective(trial):
    set_seeds(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    params = {
        'hidden_size': trial.suggest_int('hidden_size', 128, 320, step=32),
        'num_layers': trial.suggest_categorical('num_layers', [1, 2, 3]),
        'num_transformer_layers': trial.suggest_categorical('num_transformer_layers', [1, 2, 3]),
        'num_heads': trial.suggest_categorical('num_heads', [4, 8]),
        'attention_dropout': trial.suggest_float('attention_dropout', 0.05, 0.30),
        'ff_mult': trial.suggest_categorical('ff_mult', [4, 6]),
        'dropout': trial.suggest_float('dropout', 0.3, 0.4),
        'batch_size': trial.suggest_categorical('batch_size', [48, 64, 96]),
        'learning_rate': trial.suggest_float('learning_rate', 3e-4, 1e-3, log=True),
        'weight_decay': trial.suggest_categorical('weight_decay', [1e-5, 5e-5, 1e-4]),
        'clip_max_norm': trial.suggest_categorical('clip_max_norm', [0.5, 1.0]),
        'use_amp': trial.suggest_categorical('use_amp', [True, False]),
        'warmup_ratio': trial.suggest_float('warmup_ratio', 0.05, 0.2),
        'num_cycles': trial.suggest_categorical('num_cycles', [0.5, 1.0]),
        'patience': trial.suggest_categorical('patience', [12, 15]),
        'min_delta': 1e-4,
        'epochs': 35,
        'overlap_ratio': trial.suggest_categorical('overlap_ratio', [0.5, 0.67]),
        'sampler_type': trial.suggest_categorical('sampler_type', [None, 'weighted']),
        'loss_type': trial.suggest_categorical('loss_type', ['labelsmooth_nll', 'cb_focal']),
        'label_smoothing': trial.suggest_float('label_smoothing', 0.02, 0.06),
        'cb_beta': trial.suggest_float('cb_beta', 0.97, 0.995),
        'focal_gamma': trial.suggest_float('focal_gamma', 1.2, 1.8),
        'num_workers': 12,
        # enable GPU-side augmentations by default (can be toggled off later if needed)
        'gpu_augment': True,
        'gpu_acc_rotate': True,
        'gpu_time_warp': True,
    }

    if params['hidden_size'] % params['num_heads'] != 0:
        raise optuna.TrialPruned()

    # Ensure RoPE compatibility: head_dim must be even
    head_dim = params['hidden_size'] // params['num_heads']
    if (head_dim % 2) != 0:
        raise optuna.TrialPruned()

    # If using cb_focal, disable weighted sampler to avoid double-balancing
    if params['loss_type'] == 'cb_focal' and params['sampler_type'] == 'weighted':
        params['sampler_type'] = None

    data_path_options = [
        "/scratch/xy2593/wesad-main/data/WESAD",
        "/scratch/xy2593/wesad-main/data/WESAD/",
    ]
    data_path = None
    for p in data_path_options:
        if os.path.exists(p):
            data_path = p
            break
    if data_path is None:
        raise optuna.TrialPruned()

    loader = WristDataLoader_v7(data_path)
    all_subjects = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17])

    gkf = GroupKFold(n_splits=5)
    groups = all_subjects
    macro_f1_scores = []

    for fold_idx, (train_idx, valid_idx) in enumerate(gkf.split(all_subjects, groups=groups)):
        train_subjects = all_subjects[train_idx].tolist()
        valid_subjects = all_subjects[valid_idx].tolist()
        logger.info(f"Fold {fold_idx+1}: train={train_subjects}, valid={valid_subjects}")
        # Use a base_step offset to keep steps increasing across folds
        base_step = fold_idx * 1000
        fold_f1 = train_one_split(params, loader, device, train_subjects, valid_subjects, trial=trial, base_step=base_step)
        macro_f1_scores.append(fold_f1)

    mean_macro_f1 = float(np.mean(macro_f1_scores))
    logger.info(f"Trial {trial.number} mean macro-F1 over folds: {mean_macro_f1:.4f}")
    return mean_macro_f1


def _save_results(study, filename_prefix: str):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        'best_trial': {
            'params': study.best_trial.params if study.best_trial else {},
            'value_macro_f1': study.best_value if len(study.trials) > 0 else None
        },
        'all_trials': [
            {
                'number': t.number,
                'params': t.params,
                'value_macro_f1': t.value if t.value is not None else None,
                'state': t.state.name
            }
            for t in study.trials
        ]
    }
    path = os.path.join(RUN_DIR, f'{filename_prefix}_{timestamp}.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=4)
    # Also write/overwrite a latest pointer for resume visibility
    latest_path = os.path.join(RUN_DIR, f'{filename_prefix}_latest.json')
    with open(latest_path, 'w') as f:
        json.dump(results, f, indent=4)
    return path


def _optuna_callback(study, trial):
    try:
        _save_results(study, filename_prefix='tuning_results_v7')
    except Exception:
        pass


def main():
    storage_path = os.path.join(RUN_DIR, 'optuna_v7.sqlite')
    storage_url = f"sqlite:///{storage_path}"
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.HyperbandPruner(min_resource=5, reduction_factor=3),
        storage=storage_url,
        load_if_exists=True,
        study_name="emo_v7_tuning"
    )

    study.optimize(
        objective,
        n_trials=96,
        timeout=259200,
        gc_after_trial=True,
        show_progress_bar=True,
        callbacks=[_optuna_callback],
    )

    logger.info("\nBest trial:")
    trial = study.best_trial
    logger.info(f"  Value (mean macro-F1): {trial.value:.4f}")
    logger.info("  Params: ")
    for key, value in trial.params.items():
        logger.info(f"    {key}: {value}")

    _save_results(study, filename_prefix='tuning_results_v7')


if __name__ == "__main__":
    main()


