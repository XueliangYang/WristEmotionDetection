import os
import sys
import math

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from models.wrist_data_loader_v7_v2 import WristDataLoader_v7
from models.wrist_model_v7_v2 import WristModel_v7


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


def build_labelsmooth_nll_loss(label_smoothing: float):
    eps = float(label_smoothing)

    def loss_fn(logits, target):
        log_probs = torch.nn.functional.log_softmax(logits, dim=1)
        nll = torch.nn.functional.nll_loss(log_probs, target, reduction='none')
        smooth = -log_probs.mean(dim=1)
        return ((1.0 - eps) * nll + eps * smooth).mean()

    return loss_fn


def _rebuild_loader(orig_loader, num_workers: int):
    from torch.utils.data import DataLoader

    def _dl_worker_init_fn(worker_id):
        import os as _os
        _os.environ["OMP_NUM_THREADS"] = "1"
        _os.environ["MKL_NUM_THREADS"] = "1"
        _os.environ["OPENBLAS_NUM_THREADS"] = "1"
        _os.environ["NUMEXPR_NUM_THREADS"] = "1"

    return DataLoader(
        orig_loader.dataset,
        batch_size=orig_loader.batch_size,
        shuffle=(orig_loader.sampler is None),
        sampler=orig_loader.sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=8,
        worker_init_fn=_dl_worker_init_fn,
    )


@torch.no_grad()
def validate(model, valid_loader, device):
    model.eval()
    preds, targets = [], []
    for data, target, subject in valid_loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(data, return_logits=True)
        predicted = logits.argmax(dim=1)
        preds.extend(predicted.cpu().numpy())
        targets.extend(target.cpu().numpy())
    return np.array(preds), np.array(targets)


def train_one_fold(params, loader, device, train_subjects, valid_subjects, fold_idx: int, save_dir: str):
    train_loader, valid_loader, _ = loader.get_data_loaders_by_subject_sets(
        train_subjects=train_subjects,
        valid_subjects=valid_subjects,
        test_subjects=None,
        batch_size=params['batch_size'],
        window_size=320,
        overlap_ratio=params['overlap_ratio'],
        cache_dir=os.path.join(parent_dir, 'cache', 'wesad_v7'),
        output_dir=os.path.join(parent_dir, 'models'),
        windows_cache_dir=os.path.join(parent_dir, 'cache', 'wesad_v7', 'windows'),
        normalization='global',
        augment_train=True,
        augment_prob=0.2,
        sampler_type=params['sampler_type'],
        num_workers=params['num_workers'],
    )

    # Disable heavy CPU-side augmentations on training dataset
    try:
        if hasattr(train_loader, 'dataset'):
            ds = train_loader.dataset
            if hasattr(ds, 'augment'):
                ds.augment = False
            if hasattr(ds, 'time_warp_prob'):
                ds.time_warp_prob = 0.0
            if hasattr(ds, 'random_rotate_acc'):
                ds.random_rotate_acc = (lambda acc_xyz: acc_xyz)
    except Exception:
        pass

    train_loader = _rebuild_loader(train_loader, params['num_workers'])
    valid_loader = _rebuild_loader(valid_loader, params['num_workers'])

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

    loss_fn = build_labelsmooth_nll_loss(params['label_smoothing'])
    scaler = torch.amp.GradScaler('cuda', enabled=(params['use_amp'] and torch.cuda.is_available()))

    best_macro_f1 = -1.0
    best_state = None
    patience_counter = 0
    min_delta = params['min_delta']

    for epoch in range(params['epochs']):
        model.train()
        for batch_idx, (data, target, subject) in enumerate(train_loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # GPU-side lightweight augmentations
            if params.get('gpu_augment', True):
                B, T, Fdim = data.shape
                noise_std = 0.01
                data = data + noise_std * torch.randn_like(data)
                scale = (0.95 + 0.1 * torch.rand((B, 1, 1), device=data.device))
                data = data * scale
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
                mask_len = torch.randint(8, 24, (B,), device=data.device)
                starts = torch.randint(0, T - 23, (B,), device=data.device)
                for b in range(B):
                    mlen = int(mask_len[b].item())
                    st = int(starts[b].item())
                    data[b, st:st+mlen, :] = 0.0
                drop_idx = torch.randint(0, Fdim, (B,), device=data.device)
                for b in range(B):
                    data[b, :, int(drop_idx[b].item())] = 0.0

                if params.get('gpu_acc_rotate', True):
                    acc = data[:, :, 0:3]
                    angles = (torch.rand((B, 3), device=data.device) - 0.5) * (2.0 * math.pi / 36.0)
                    cx, sx = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
                    cy, sy = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
                    cz, sz = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])
                    Rx = torch.stack([torch.ones_like(cx), torch.zeros_like(cx), torch.zeros_like(cx),
                                      torch.zeros_like(cx), cx, -sx,
                                      torch.zeros_like(cx), sx, cx], dim=-1).view(B, 3, 3)
                    Ry = torch.stack([cy, torch.zeros_like(cy), sy,
                                      torch.zeros_like(cy), torch.ones_like(cy), torch.zeros_like(cy),
                                      -sy, torch.zeros_like(cy), cy], dim=-1).view(B, 3, 3)
                    Rz = torch.stack([cz, -sz, torch.zeros_like(cz),
                                      sz, cz, torch.zeros_like(cz),
                                      torch.zeros_like(cz), torch.zeros_like(cz), torch.ones_like(cz)], dim=-1).view(B, 3, 3)
                    R = torch.bmm(Rz, torch.bmm(Ry, Rx))
                    acc = torch.bmm(acc.view(B*T, 1, 3), R.repeat_interleave(T, dim=0)).view(B, T, 3)
                    data[:, :, 0:3] = acc

                # optional time_warp using interpolate (enabled to mirror tuning)
                if params.get('gpu_time_warp', True):
                    warp = 0.9 + 0.2 * torch.rand((B,), device=data.device)
                    for b in range(B):
                        new_T = int(torch.round(T * warp[b]).item())
                        x_b = data[b].transpose(0, 1).unsqueeze(0)  # [1,F,T]
                        x_w = F.interpolate(x_b, size=new_T, mode='linear', align_corners=False)
                        x_r = F.interpolate(x_w, size=T, mode='linear', align_corners=False)
                        data[b] = x_r.squeeze(0).transpose(0, 1)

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

        improved = False
        if macro_f1 > best_macro_f1 + min_delta:
            best_macro_f1 = macro_f1
            patience_counter = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            improved = True
        else:
            patience_counter += 1
            if patience_counter >= params['patience']:
                break

        if (epoch % 5 == 0) or improved:
            print(f"\nFold {fold_idx+1} Epoch {epoch} - Macro-F1: {macro_f1:.4f}")
            print(classification_report(targets, preds))

        if improved:
            os.makedirs(save_dir, exist_ok=True)
            ckpt_path = os.path.join(save_dir, f'fold_{fold_idx+1}_best.pth')
            state_path = os.path.join(save_dir, f'fold_{fold_idx+1}_best_state.pth')
            torch.save({
                'fold': fold_idx + 1,
                'epoch': epoch,
                'macro_f1': float(best_macro_f1),
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, ckpt_path)
            torch.save(model.state_dict(), state_path)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    return float(best_macro_f1)


def main():
    set_seeds(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    params = {
        'hidden_size': 256,
        'num_layers': 3,
        'num_transformer_layers': 2,
        'num_heads': 4,
        'attention_dropout': 0.1800170052944527,
        'ff_mult': 4,
        'dropout': 0.39695846277645586,
        'batch_size': 64,
        'learning_rate': 6.162407954474752e-04,
        'weight_decay': 1e-05,
        'clip_max_norm': 1.0,
        'use_amp': True,
        'warmup_ratio': 0.17431062637278943,
        'num_cycles': 0.5,
        'patience': 12,
        'min_delta': 1e-4,
        'epochs': 35,
        'overlap_ratio': 0.5,
        'sampler_type': None,
        'label_smoothing': 0.05261845713819337,
        'num_workers': 12,
        'gpu_augment': True,
        'gpu_acc_rotate': True,
        'gpu_time_warp': True,
    }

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
        raise RuntimeError("WESAD data path not found.")

    loader = WristDataLoader_v7(data_path)
    all_subjects = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17])

    gkf = GroupKFold(n_splits=5)
    groups = all_subjects
    cv_save_dir = os.path.join(parent_dir, 'models', 'v7_cv')
    os.makedirs(cv_save_dir, exist_ok=True)

    fold_scores = []
    for fold_idx, (train_idx, valid_idx) in enumerate(gkf.split(all_subjects, groups=groups)):
        train_subjects = all_subjects[train_idx].tolist()
        valid_subjects = all_subjects[valid_idx].tolist()
        print(f"Fold {fold_idx+1}: train={train_subjects}, valid={valid_subjects}")
        fold_f1 = train_one_fold(params, loader, device, train_subjects, valid_subjects, fold_idx, cv_save_dir)
        fold_scores.append(fold_f1)

    mean_macro_f1 = float(np.mean(fold_scores)) if fold_scores else float('nan')
    print(f"\n5-fold mean macro-F1: {mean_macro_f1:.4f}")


if __name__ == "__main__":
    main()
