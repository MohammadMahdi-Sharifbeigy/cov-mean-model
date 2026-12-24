from __future__ import annotations

import copy
import os
import random
import pickle
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from torch.utils.data import DataLoader

from tqdm import tqdm
from src.classes import (
    Anscombe,
    ConditionalGaussian,
    History,
    LitModel,
    NeuralDataset,
)

def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=False)


def save_cache(_subdir=None, **variables):
    cache_path = Path(".") / "cache"
    if _subdir is not None:
        cache_path = cache_path / _subdir
    cache_path.mkdir(parents=True, exist_ok=True)

    for name, variable in variables.items():
        file_path = cache_path / f"{name}.pkl"

        with open(file_path, "wb") as file:
            pickle.dump(variable, file)

        print(f"Saved: {name}")


def load_cache(name, subdir=None):
    cache_dir = Path(".") / "cache"
    if subdir is not None:
        cache_dir = cache_dir / subdir
    file_path = cache_dir / f"{name}.pkl"

    if not file_path.exists():
        print(f"Variable '{name}' was not found in cache.")
        return None

    with open(file_path, "rb") as file:
        variable = pickle.load(file)

    print(f"Loaded: {name}")
    return variable


def prepare_dataset(Conf, x_position_vars, x_dense_vars, x_sparse_vars, Y):

    seed_everything(Conf.seed)

    split_rng = np.random.default_rng(Conf.seed)
    train_idx = split_rng.choice(Conf.data.n_trials, size=int(Conf.data.n_trials * 0.8), replace=False)
    valid_idx = np.setdiff1d(np.arange(Conf.data.n_trials), train_idx)

    x_position_vars_train = x_position_vars[train_idx]
    x_position_vars_valid = x_position_vars[valid_idx]

    x_dense_vars_train = x_dense_vars[train_idx]
    x_dense_vars_valid = x_dense_vars[valid_idx]

    x_sparse_vars_train = x_sparse_vars[train_idx]
    x_sparse_vars_valid = x_sparse_vars[valid_idx]

    Y_train = Y[train_idx]
    Y_valid = Y[valid_idx]

    position_Y_mean = x_position_vars_train.mean(axis=0, keepdims=True)
    position_std = x_position_vars_train.std(axis=0, keepdims=True)
    x_position_vars_train = (x_position_vars_train - position_Y_mean) / (position_std + 1e-8)
    x_position_vars_valid = (x_position_vars_valid - position_Y_mean) / (position_std + 1e-8)

    dense_task_Y_mean = x_dense_vars_train.mean(axis=0, keepdims=True)
    dense_task_std = x_dense_vars_train.std(axis=0, keepdims=True)
    x_dense_vars_train = (x_dense_vars_train - dense_task_Y_mean) / (dense_task_std + 1e-8)
    x_dense_vars_valid = (x_dense_vars_valid - dense_task_Y_mean) / (dense_task_std + 1e-8)

    sparse_task_mean = x_sparse_vars_train.mean(axis=0, keepdims=True)
    sparse_task_std = x_sparse_vars_train.std(axis=0, keepdims=True)
    x_sparse_vars_train = (x_sparse_vars_train - sparse_task_mean) / (sparse_task_std + 1e-8)
    x_sparse_vars_valid = (x_sparse_vars_valid - sparse_task_mean) / (sparse_task_std + 1e-8)

    Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32, device=Conf.device).transpose(1, 2)
    anscombe = Anscombe()
    Y_train_anscombed = anscombe.forward(Y_train_tensor)
    Y_mean = torch.mean(Y_train_anscombed, dim=(0, 1), keepdim=True)    

    train_dataset = NeuralDataset(x_position_vars_train, x_dense_vars_train, x_sparse_vars_train, Y_train, Y_mean)
    valid_dataset = NeuralDataset(x_position_vars_valid, x_dense_vars_valid, x_sparse_vars_valid, Y_valid, Y_mean)

    return train_dataset, valid_dataset, Y_mean



def _build_datasets_from_indices(
    Conf,
    x_position_vars,
    x_dense_vars,
    x_sparse_vars,
    Y,
    train_idx,
    valid_idx,
):
    """Shared normalization + NeuralDataset construction for a given train/valid split.

    Used internally by prepare_kfold_datasets. Contains the same normalization
    and Anscombe-transform logic as prepare_dataset, kept separate so that
    prepare_dataset itself remains untouched.

    Returns
    -------
    train_dataset : NeuralDataset
    valid_dataset : NeuralDataset
    Y_mean        : torch.Tensor  shape (1, 1, n_units)
    """
    x_position_vars_train = x_position_vars[train_idx]
    x_position_vars_valid = x_position_vars[valid_idx]

    x_dense_vars_train = x_dense_vars[train_idx]
    x_dense_vars_valid = x_dense_vars[valid_idx]

    x_sparse_vars_train = x_sparse_vars[train_idx]
    x_sparse_vars_valid = x_sparse_vars[valid_idx]

    Y_train = Y[train_idx]
    Y_valid = Y[valid_idx]

    # Normalise using train-split statistics only
    position_mean = x_position_vars_train.mean(axis=0, keepdims=True)
    position_std  = x_position_vars_train.std(axis=0, keepdims=True)
    x_position_vars_train = (x_position_vars_train - position_mean) / (position_std + 1e-8)
    x_position_vars_valid = (x_position_vars_valid - position_mean) / (position_std + 1e-8)

    dense_mean = x_dense_vars_train.mean(axis=0, keepdims=True)
    dense_std  = x_dense_vars_train.std(axis=0, keepdims=True)
    x_dense_vars_train = (x_dense_vars_train - dense_mean) / (dense_std + 1e-8)
    x_dense_vars_valid = (x_dense_vars_valid - dense_mean) / (dense_std + 1e-8)

    sparse_mean = x_sparse_vars_train.mean(axis=0, keepdims=True)
    sparse_std  = x_sparse_vars_train.std(axis=0, keepdims=True)
    x_sparse_vars_train = (x_sparse_vars_train - sparse_mean) / (sparse_std + 1e-8)
    x_sparse_vars_valid = (x_sparse_vars_valid - sparse_mean) / (sparse_std + 1e-8)

    Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32, device=Conf.device).transpose(1, 2)
    anscombe = Anscombe()
    Y_mean = torch.mean(anscombe.forward(Y_train_tensor), dim=(0, 1), keepdim=True)

    train_dataset = NeuralDataset(
        x_position_vars_train, x_dense_vars_train, x_sparse_vars_train, Y_train, Y_mean
    )
    valid_dataset = NeuralDataset(
        x_position_vars_valid, x_dense_vars_valid, x_sparse_vars_valid, Y_valid, Y_mean
    )

    return train_dataset, valid_dataset, Y_mean


def prepare_kfold_datasets(
    Conf,
    x_position_vars,
    x_dense_vars,
    x_sparse_vars,
    Y,
    k: int = 10,
):
    """K-fold cross-validation split with the same seeding and normalization
    discipline as :func:`prepare_dataset`.

    Indices are shuffled once with ``np.random.default_rng(Conf.seed)``, then
    cut into *k* equal (±1) consecutive blocks.  For fold *i*:
    - validation = block *i*
    - training   = all other blocks

    ``prepare_dataset`` is left completely untouched.

    Parameters
    ----------
    Conf : DotDict
        Must have ``Conf.seed``, ``Conf.data.n_trials``, and ``Conf.device``.
    x_position_vars : ndarray  (T, P, B)
    x_dense_vars    : ndarray  (T, D)
    x_sparse_vars   : ndarray  (T, S)
    Y               : ndarray  (T, N, B)
    k               : int, default 10

    Returns
    -------
    folds : list of k tuples ``(train_dataset, valid_dataset, Y_mean)``
        Each element has the same structure as the return value of
        ``prepare_dataset``.
    """
    seed_everything(Conf.seed)

    n_trials = Conf.data.n_trials
    rng = np.random.default_rng(Conf.seed)
    shuffled_idx = rng.permutation(n_trials)

    # Split shuffled indices into k equal (±1) blocks
    fold_sizes = np.full(k, n_trials // k, dtype=int)
    fold_sizes[: n_trials % k] += 1          # distribute the remainder
    fold_blocks = np.split(shuffled_idx, np.cumsum(fold_sizes)[:-1])

    folds = []
    for fold_i in range(k):
        valid_idx = fold_blocks[fold_i]
        train_idx = np.concatenate(
            [fold_blocks[j] for j in range(k) if j != fold_i]
        )
        train_ds, valid_ds, Y_mean = _build_datasets_from_indices(
            Conf,
            x_position_vars,
            x_dense_vars,
            x_sparse_vars,
            Y,
            train_idx,
            valid_idx,
        )
        folds.append((train_ds, valid_ds, Y_mean))

    return folds


def shuffle_dataset(Conf, dataset):

    generator = torch.Generator()
    generator.manual_seed(Conf.seed)

    indices = torch.randperm(len(dataset), generator=generator)

    dataset_shuffle = copy.deepcopy(dataset)
    dataset_shuffle.Y = dataset.Y[indices]

    return dataset_shuffle


def prepare_loader(Conf, train_dataset, valid_dataset):

    seed_everything(Conf.seed)

    train_loader_generator = torch.Generator()
    train_loader_generator.manual_seed(Conf.seed)
    train_loader = DataLoader(train_dataset, batch_size=Conf.training.batch_size, shuffle=True, generator=train_loader_generator, num_workers=0, pin_memory=True, persistent_workers=False)
    valid_loader_generator = torch.Generator()
    valid_loader_generator.manual_seed(Conf.seed)
    valid_loader = DataLoader(valid_dataset, batch_size=Conf.training.batch_size, shuffle=False, generator=valid_loader_generator, num_workers=0, pin_memory=True, persistent_workers=False)

    return train_loader, valid_loader, (train_loader_generator, valid_loader_generator)


def build_lit_model(Conf, loader_generators, mean_model, cov_model, enable_progress_bar_epoch, checkpoint_dir=None):

    train_loader_generator, valid_loader_generator = loader_generators
    seed_everything(Conf.seed)
    train_loader_generator.manual_seed(Conf.seed)
    valid_loader_generator.manual_seed(Conf.seed)


    early_stop = EarlyStopping(
        monitor="valid_loss_epoch",
        mode="min",
        min_delta=Conf.training.min_delta,
        patience=Conf.training.patience,
    )

    history = History()
    
    callbacks = [early_stop, history]
    logger = False
    enable_checkpointing = False

    if checkpoint_dir is not None:
        from lightning.pytorch.callbacks import ModelCheckpoint
        from lightning.pytorch.loggers import CSVLogger
        import os
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_cb = ModelCheckpoint(
            dirpath=os.path.join(checkpoint_dir, "checkpoints"),
            filename="best-{epoch:02d}-{valid_loss_epoch:.4f}",
            monitor="valid_loss_epoch",
            mode="min",
            save_top_k=1,
            save_last=True
        )
        callbacks.append(checkpoint_cb)
        logger = CSVLogger(save_dir=checkpoint_dir, name="logs")
        enable_checkpointing = True

    trainer = L.Trainer(
        max_epochs=Conf.training.max_epoch,
        accelerator="gpu" if Conf.device.type == "cuda" else "cpu",
        devices=1,
        precision="16-mixed",
        deterministic=True,
        num_sanity_val_steps=0,
        logger=logger,
        callbacks=callbacks,
        enable_progress_bar=enable_progress_bar_epoch,
        enable_checkpointing=enable_checkpointing,
        enable_model_summary=False,
        check_val_every_n_epoch=1,
    )
    
    lit_model = LitModel(Conf, mean_model, cov_model).to(Conf.device)
    trainer.history = history
    
    return trainer, lit_model


def compute_shap_values(Conf, lit_model, background_dataset, explain_dataset, n_permutations=100):

    seed = Conf.seed
    seed_everything(seed)
    device = Conf.device
    shap_generator = torch.Generator(device=device)
    shap_generator.manual_seed(Conf.seed)

    n_bins = Conf.data.n_bins
    n_units = Conf.data.n_units
    n_vars = Conf.data.n_vars
    n_states = n_vars + 1
    position_end = Conf.data.n_position_vars
    dense_end = position_end + Conf.data.n_dense_vars
    n_background_trials = len(background_dataset)
    n_explain_trials = len(explain_dataset)

    mean_model = lit_model.full_model.mean_model.to(device).eval()

    background = [background_dataset.x_position_vars.to(device), background_dataset.x_dense_vars.to(device), background_dataset.x_sparse_vars.to(device)]
    explain = [explain_dataset.x_position_vars.to(device), explain_dataset.x_dense_vars.to(device), explain_dataset.x_sparse_vars.to(device)]

    shap_values = torch.empty(n_explain_trials, n_vars, n_bins, n_units, device=device)
    base_values = torch.empty(n_explain_trials, n_bins, n_units, device=device)

    with torch.inference_mode():

        for explain_trial_idx in range(n_explain_trials):

            permutation = torch.rand(n_permutations, n_vars, device=device, generator=shap_generator).argsort(dim=1)
            order = permutation.argsort(dim=1)
            
            included = order[:, None] < torch.arange(n_states, device=device)[None, :, None]

            background_idx = torch.randint(n_background_trials, (n_permutations,), device=device, generator=shap_generator)

            position = torch.where(included[:, :, None, :position_end], explain[0][[explain_trial_idx], None, :, :].clone(), background[0][background_idx, None, :, :].clone())
            dense = torch.where(included[:, :, position_end:dense_end], explain[1][[explain_trial_idx], None, :].clone(), background[1][background_idx, None, :].clone())
            sparse = torch.where(included[:, :, dense_end:], explain[2][[explain_trial_idx], None, :].clone(), background[2][background_idx, None, :].clone())

            outputs = mean_model((position.flatten(0, 1), dense.flatten(0, 1), sparse.flatten(0, 1))).reshape(n_permutations, n_states, n_bins, n_units)

            contributions = outputs[:, 1:] - outputs[:, :-1]

            values = torch.zeros(n_vars, n_bins, n_units, device=device)
            values.index_add_(0, permutation.reshape(-1), contributions.flatten(0, 1))

            shap_values[explain_trial_idx] = values / n_permutations
            base_values[explain_trial_idx] = outputs[:, 0].mean(dim=0)

    return [i.cpu().numpy() for i in background], [i.cpu().numpy() for i in explain], shap_values.cpu().numpy(), base_values.cpu().numpy()


def predict_loader(Conf, lit_model, loader, Y_mean, variant):
    device = Conf.device
    lit_model = lit_model.to(device)
    lit_model.eval()

    conditional_gaussian = ConditionalGaussian(Conf, variant).to(device)
    anscombe = Anscombe().to(device)
    Y_mean = torch.as_tensor(Y_mean, dtype=torch.float32, device=device).mean(dim=0, keepdim=True)

    Y = []
    Y_hat = []

    with torch.inference_mode():
        for x, y in loader:
            x = tuple(t.to(device, non_blocking=True) for t in x)
            y = y.to(device, non_blocking=True)

            mean, L = lit_model(x)
            cov = L @ L.transpose(-1, -2)

            y_hat = torch.stack([
                conditional_gaussian.predict(mean_sample, cov_sample, y_sample)
                for mean_sample, cov_sample, y_sample in zip(mean, cov, y)
            ])

            Y.append(anscombe.inv(y + Y_mean))
            Y_hat.append(anscombe.inv(y_hat + Y_mean))

    Y = torch.cat(Y).cpu().numpy()
    Y_hat = torch.cat(Y_hat).cpu().numpy()

    return Y, Y_hat


import warnings
def compute_correlation(y, y_hat):
    if np.std(y) > 1e-8 and np.std(y_hat) > 1e-8:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.corrcoef(y.flatten(), y_hat.flatten())[0, 1]
    return 0.0
compute_r2 = lambda y, y_hat: (
    1 - np.sum((y.flatten() - y_hat.flatten()) ** 2) / np.sum((y.flatten() - np.mean(y.flatten())) ** 2)
    if np.sum((y.flatten() - np.mean(y.flatten())) ** 2) > 1e-3
    else np.nan
)
compute_mse = lambda y, y_hat: np.mean((y - y_hat) ** 2)


def compute_pooled_r2(Y, Y_hat):
    # One R^2 per unit over all trials and bins together, so trial-to-trial differences count (Y: trials, bins, units)
    y = np.asarray(Y, dtype=float).reshape(-1, Y.shape[-1])
    y_hat = np.asarray(Y_hat, dtype=float).reshape(-1, Y.shape[-1])
    residual = np.sum((y - y_hat) ** 2, axis=0)
    total = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1 - residual / np.where(total > 1e-3, total, np.nan)


def compute_metrics(Conf, Y, Y_hat):
    n_units = Conf.data.n_units

    correlation_trial = []
    r2_trial = []
    mse_trial = []

    for unit_idx in range(n_units):
        y = Y[:, :, unit_idx]
        y_hat = Y_hat[:, :, unit_idx]

        corr = [
            compute_correlation(y_trial, y_hat_trial)
            for y_trial, y_hat_trial in zip(y, y_hat)
        ]
        r2 = [
            compute_r2(y_trial, y_hat_trial)
            for y_trial, y_hat_trial in zip(y, y_hat)
        ]
        mse = [
            compute_mse(y_trial, y_hat_trial)
            for y_trial, y_hat_trial in zip(y, y_hat)
        ]

        correlation_trial.append(corr)
        r2_trial.append(r2)
        mse_trial.append(mse)

    return correlation_trial, r2_trial, mse_trial

class MetricHistory(L.Callback):
    def __init__(self):
        super().__init__()
        self.history = {}

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.global_rank != 0:
            return

        metrics = trainer.callback_metrics

        if 'epoch' not in self.history:
            self.history['epoch'] = []
        self.history['epoch'].append(int(trainer.current_epoch))

        # Safely extract learning rate
        lr = float('nan')
        if trainer.optimizers and len(trainer.optimizers[0].param_groups) > 0:
            lr = trainer.optimizers[0].param_groups[0].get('lr', float('nan'))
            
        if 'learning_rate' not in self.history:
            self.history['learning_rate'] = []
        self.history['learning_rate'].append(float(lr))

        current_len = len(self.history['epoch'])

        # Store current metrics safely
        for k, v in metrics.items():
            try:
                if hasattr(v, 'detach'):
                    val = float(v.detach().cpu().item())
                elif hasattr(v, 'item'):
                    val = float(v.item())
                else:
                    val = float(v)
            except Exception:
                continue

            if k not in self.history:
                self.history[k] = [float('nan')] * (current_len - 1)
            self.history[k].append(val)

        # Pad any metrics that were not logged in the current epoch
        for k, lst in self.history.items():
            if k not in ['epoch', 'learning_rate']:
                while len(lst) < current_len:
                    lst.append(float('nan'))

    def state_dict(self):
        return {'history': self.history}

    def load_state_dict(self, state_dict):
        self.history = state_dict.get('history', {}).copy()

    @property
    def train_loss(self):
        return self.history.get('train_loss_epoch', self.history.get('train_loss', []))

    @property
    def valid_loss(self):
        return self.history.get('valid_loss_epoch', self.history.get('valid_loss', []))

    @property
    def lr(self):
        return self.history.get('learning_rate', [])

def compute_group_metrics(Y, Y_hat):
    n_trials, _, n_units = Y.shape
    correlations_trial = []
    r2s_trial = []
    mses_trial = []

    for unit_idx in range(n_units):
        y = Y[:, :, unit_idx]
        y_hat = Y_hat[:, :, unit_idx]

        correlations_trial.append([
            compute_correlation(y_trial, y_hat_trial)
            for y_trial, y_hat_trial in zip(y, y_hat)
        ])
        r2s_trial.append([
            compute_r2(y_trial, y_hat_trial)
            for y_trial, y_hat_trial in zip(y, y_hat)
        ])
        mses_trial.append([
            compute_mse(y_trial, y_hat_trial)
            for y_trial, y_hat_trial in zip(y, y_hat)
        ])

    return (
        np.asarray(correlations_trial),
        np.asarray(r2s_trial),
        np.asarray(mses_trial),
    )


def predict_loader_group_conditionings(Conf, lit_model, loader, Y_mean, group_names, baseline="mean"):
    device = Conf.device
    lit_model = lit_model.to(device)
    lit_model.eval()
    anscombe = Anscombe().to(device)
    Y_mean = torch.as_tensor(
        Y_mean,
        dtype=torch.float32,
        device=device,
    ).mean(dim=0, keepdim=True)

    unit_groups = np.asarray(Conf.data.unit_groups)
    group_indices = {
        group_name: np.where(unit_groups == group_name)[0]
        for group_name in group_names
    }

    Y = {group_name: [] for group_name in group_names}
    Y_hat_baseline = {group_name: [] for group_name in group_names}
    Y_hat_model = {
        (target_group, source_group): []
        for target_group in group_names
        for source_group in group_names
    }

    progress_bar = tqdm(total=len(loader.dataset), desc=f"Group conditioning ({baseline})")

    with torch.inference_mode():
        for x, y in loader:
            x = tuple(t.to(device, non_blocking=True) for t in x)
            y = y.to(device, non_blocking=True)

            mean, L = lit_model(x)
            cov = L @ L.transpose(-1, -2)

            baseline_predictions = {
                target_group: mean.clone()
                for target_group in group_names
            }

            model_predictions = {
                (target_group, source_group): mean.clone()
                for target_group in group_names
                for source_group in group_names
            }

            for sample_idx, (mean_sample, cov_sample, y_sample) in enumerate(zip(mean, cov, y)):
                y_flat = y_sample.reshape(-1)
                mean_flat = mean_sample.reshape(-1)

                for time_idx in range(Conf.data.n_bins):
                    for target_group in group_names:
                        target_indices = group_indices[target_group]

                        if baseline == "within":
                            baseline_source_indices = group_indices[target_group]
                        elif baseline == "mean":
                            baseline_source_indices = np.array([], dtype=int)
                        else:
                            raise ValueError(f"Baseline is not supported: {baseline}")

                        for target_idx in target_indices:
                            target_flat_idx = time_idx * Conf.data.n_units + target_idx

                            if baseline_source_indices.size > 0:
                                conditioning_indices = baseline_source_indices[
                                    baseline_source_indices != target_idx
                                ]

                                if conditioning_indices.size > 0:
                                    conditioning_flat_indices = torch.as_tensor(
                                        time_idx * Conf.data.n_units + conditioning_indices,
                                        dtype=torch.long,
                                        device=device,
                                    )

                                    cross_cov = cov_sample[
                                        target_flat_idx,
                                        conditioning_flat_indices,
                                    ]

                                    partial_cov = cov_sample[
                                        conditioning_flat_indices[:, None],
                                        conditioning_flat_indices[None, :],
                                    ]

                                    diff = (
                                        y_flat[conditioning_flat_indices]
                                        - mean_flat[conditioning_flat_indices]
                                    )

                                    baseline_predictions[target_group][
                                        sample_idx,
                                        time_idx,
                                        target_idx,
                                    ] += cross_cov @ torch.linalg.solve(partial_cov, diff)

                            for source_group in group_names:
                                if baseline == "within":
                                    source_indices = np.unique(
                                        np.concatenate([
                                            group_indices[target_group],
                                            group_indices[source_group],
                                        ])
                                    )
                                else:
                                    source_indices = group_indices[source_group]

                                conditioning_indices = source_indices[
                                    source_indices != target_idx
                                ]

                                if conditioning_indices.size == 0:
                                    continue

                                conditioning_flat_indices = torch.as_tensor(
                                    time_idx * Conf.data.n_units + conditioning_indices,
                                    dtype=torch.long,
                                    device=device,
                                )

                                cross_cov = cov_sample[
                                    target_flat_idx,
                                    conditioning_flat_indices,
                                ]

                                partial_cov = cov_sample[
                                    conditioning_flat_indices[:, None],
                                    conditioning_flat_indices[None, :],
                                ]

                                diff = (
                                    y_flat[conditioning_flat_indices]
                                    - mean_flat[conditioning_flat_indices]
                                )

                                model_predictions[target_group, source_group][
                                    sample_idx,
                                    time_idx,
                                    target_idx,
                                ] += cross_cov @ torch.linalg.solve(partial_cov, diff)

                progress_bar.update(1)

            for target_group in group_names:
                target_indices = group_indices[target_group]

                Y[target_group].append(
                    anscombe.inv(y[:, :, target_indices] + Y_mean[:, :, target_indices])
                )

                Y_hat_baseline[target_group].append(
                    anscombe.inv(
                        baseline_predictions[target_group][:, :, target_indices]
                        + Y_mean[:, :, target_indices]
                    )
                )

                for source_group in group_names:
                    Y_hat_model[target_group, source_group].append(
                        anscombe.inv(
                            model_predictions[target_group, source_group][:, :, target_indices]
                            + Y_mean[:, :, target_indices]
                        )
                    )

    progress_bar.close()

    Y = {
        group_name: torch.cat(values).cpu().numpy()
        for group_name, values in Y.items()
    }

    Y_hat_baseline = {
        group_name: torch.cat(values).cpu().numpy()
        for group_name, values in Y_hat_baseline.items()
    }

    Y_hat_model = {
        group_pair: torch.cat(values).cpu().numpy()
        for group_pair, values in Y_hat_model.items()
    }

    return Y, Y_hat_baseline, Y_hat_model


def compute_group_influence_matrix(
    Conf,
    lit_model,
    loader,
    Y_mean,
    group_names,
    baseline="mean",
    alpha=0.05,
):
    n_groups = len(group_names)

    correlation_matrix = np.full((n_groups, n_groups), np.nan)
    r2_matrix = np.full((n_groups, n_groups), np.nan)
    mse_matrix = np.full((n_groups, n_groups), np.nan)

    Y, Y_hat_baseline, Y_hat_model = predict_loader_group_conditionings(
        Conf=Conf,
        lit_model=lit_model,
        loader=loader,
        Y_mean=Y_mean,
        group_names=group_names,
        baseline=baseline,
    )

    for target_group_idx, target_group in enumerate(group_names):
        correlation_trial_baseline, r2_trial_baseline, mse_trial_baseline = (
            compute_group_metrics(
                Y[target_group],
                Y_hat_baseline[target_group],
            )
        )

        for source_group_idx, source_group in enumerate(group_names):
            correlation_trial_model, r2_trial_model, mse_trial_model = (
                compute_group_metrics(
                    Y[target_group],
                    Y_hat_model[target_group, source_group],
                )
            )

            correlation_p_values = []
            r2_p_values = []
            mse_p_values = []

            correlation_better = []
            r2_better = []
            mse_better = []

            for unit_idx in range(correlation_trial_baseline.shape[0]):
                try:
                    _, correlation_p_value = wilcoxon(
                        correlation_trial_baseline[unit_idx],
                        correlation_trial_model[unit_idx],
                    )
                except ValueError:
                    correlation_p_value = 1.0

                try:
                    _, r2_p_value = wilcoxon(
                        r2_trial_baseline[unit_idx],
                        r2_trial_model[unit_idx],
                    )
                except ValueError:
                    r2_p_value = 1.0

                try:
                    _, mse_p_value = wilcoxon(
                        mse_trial_baseline[unit_idx],
                        mse_trial_model[unit_idx],
                    )
                except ValueError:
                    mse_p_value = 1.0

                correlation_p_values.append(correlation_p_value)
                r2_p_values.append(r2_p_value)
                mse_p_values.append(mse_p_value)

                correlation_better.append(
                    np.nanmean(correlation_trial_model[unit_idx])
                    > np.nanmean(correlation_trial_baseline[unit_idx])
                )

                r2_better.append(
                    np.nanmean(r2_trial_model[unit_idx])
                    > np.nanmean(r2_trial_baseline[unit_idx])
                )

                mse_better.append(
                    np.nanmean(mse_trial_model[unit_idx])
                    < np.nanmean(mse_trial_baseline[unit_idx])
                )

            correlation_reject, _, _, _ = multipletests(
                correlation_p_values,
                alpha=alpha,
                method="fdr_bh",
            )

            r2_reject, _, _, _ = multipletests(
                r2_p_values,
                alpha=alpha,
                method="fdr_bh",
            )

            mse_reject, _, _, _ = multipletests(
                mse_p_values,
                alpha=alpha,
                method="fdr_bh",
            )

            correlation_matrix[target_group_idx, source_group_idx] = np.mean(
                correlation_reject & np.asarray(correlation_better)
            )

            r2_matrix[target_group_idx, source_group_idx] = np.mean(
                r2_reject & np.asarray(r2_better)
            )

            mse_matrix[target_group_idx, source_group_idx] = np.mean(
                mse_reject & np.asarray(mse_better)
            )

    return correlation_matrix, r2_matrix, mse_matrix


def condition_on_groups(cov, Y, mean, unit_groups, group_names, baseline="mean"):
    """Conditional-mean predictions of every target group from every source group, as predict_loader_group_conditionings,
    for a covariance that is the same for all trials (the functional-group covariance does not depend on the inputs).

    One regression per (bin, target unit, conditioning set) is solved once and applied to all trials. `cov` is the
    (bins * units)^2 covariance in (bin, unit) order; `Y` and `mean` are (trials, bins, units) in model space. Conditioning
    uses the other units of the same bin. baseline "mean": the baseline is the mean and a source conditions on its own
    units; "within": the baseline conditions on the other units of the target group, a source on target and source group.
    Returns ({target: (trials, bins, n_target)}, {(target, source): (trials, bins, n_target)})."""
    cov, Y, mean = (np.asarray(a, dtype=np.float64) for a in (cov, Y, mean))
    n_trials, n_bins, n_units = Y.shape
    unit_groups = np.asarray(unit_groups)
    idx = {g: np.where(unit_groups == g)[0] for g in group_names}
    if baseline not in ("mean", "within"):
        raise ValueError(f"Baseline is not supported: {baseline}")
    residual = Y - mean

    def predict(b, i, S):
        S = S[S != i]
        if S.size == 0:
            return mean[:, b, i]
        fS = b * n_units + S
        w = np.linalg.solve(cov[np.ix_(fS, fS)], cov[fS, b * n_units + i])
        return mean[:, b, i] + residual[:, b, S] @ w

    base = {g: mean[:, :, idx[g]].copy() for g in group_names}
    model = {(t, s): mean[:, :, idx[t]].copy() for t in group_names for s in group_names}
    for b in range(n_bins):
        for t in group_names:
            for k, i in enumerate(idx[t]):
                if baseline == "within":
                    base[t][:, b, k] = predict(b, i, idx[t])
                for s in group_names:
                    S = np.union1d(idx[t], idx[s]) if baseline == "within" else idx[s]
                    model[t, s][:, b, k] = predict(b, i, S)
    return base, model


def predict_loader_group_conditionings_fast(Conf, lit_model, loader, Y_mean, group_names, baseline="mean"):
    """Same outputs as predict_loader_group_conditionings (counts per bin, after the inverse Anscombe transform), computed
    with condition_on_groups: the functional-group covariance is the same for every trial, so each regression is solved once."""
    device = Conf.device
    lit_model = lit_model.to(device)
    lit_model.eval()
    anscombe = Anscombe()
    Y_mean = torch.as_tensor(Y_mean, dtype=torch.float32).cpu().mean(dim=0, keepdim=True)   # Y_mean may be on the GPU
    ys, means, cov = [], [], None
    with torch.inference_mode():
        for x, y in loader:
            x = tuple(t.to(device, non_blocking=True) for t in x)
            mean, L = lit_model(x)
            if cov is None:
                cov = (L[0] @ L[0].T).double().cpu().numpy()
            ys.append(y.cpu())
            means.append(mean.cpu())
    y, mean = torch.cat(ys), torch.cat(means)
    unit_groups = np.asarray(Conf.data.unit_groups)
    base, model = condition_on_groups(cov, y.numpy(), mean.numpy(), unit_groups, group_names, baseline)
    idx = {g: np.where(unit_groups == g)[0] for g in group_names}

    def counts(values, g):
        return anscombe.inv(torch.as_tensor(values, dtype=torch.float32) + Y_mean[:, :, idx[g]]).numpy()

    Y = {g: counts(y.numpy()[:, :, idx[g]], g) for g in group_names}
    Y_hat_baseline = {g: counts(base[g], g) for g in group_names}
    Y_hat_model = {(t, s): counts(model[t, s], t) for t in group_names for s in group_names}
    return Y, Y_hat_baseline, Y_hat_model


def group_trial_metrics(Y, Y_hat_baseline, Y_hat_model, group_names):
    """Trial-level (correlation, R^2, MSE) arrays (units x trials) of every target group: the baseline per target and the
    model per (target, source)."""
    def metrics(y, y_hat):
        n_trials, _, n_units = y.shape          # an empty group still gives (0, trials) arrays, so folds can be joined
        return tuple(np.asarray(m, dtype=float).reshape(n_units, n_trials) for m in compute_group_metrics(y, y_hat))

    baseline = {t: metrics(Y[t], Y_hat_baseline[t]) for t in group_names}
    model = {(t, s): metrics(Y[t], Y_hat_model[t, s]) for t in group_names for s in group_names}
    return baseline, model


def group_influence_from_trial_metrics(baseline_metrics, model_metrics, group_names, alpha=0.05):
    """Units of each target group improved by conditioning on each source group, from the trial-level metrics of all folds.

    The test is the notebook's (paper_data.improved_units, as plot_model_metric_improvement): a paired Wilcoxon over trials
    per unit, BH-FDR over the units of the target group, improved = significant and better on average (MSE lower is better).
    Returns ({metric: {(target, source): bool array over target units}}, {metric: (groups, groups) fraction improved;
    NaN where the target group has no units})."""
    from src.paper_data import improved_units

    n = len(group_names)
    flags, matrices = {}, {}
    for m, metric in enumerate(("correlation", "r2", "mse")):
        flags[metric], matrices[metric] = {}, np.full((n, n), np.nan)
        for ti, t in enumerate(group_names):
            base = np.asarray(baseline_metrics[t][m], dtype=float)
            for si, s in enumerate(group_names):
                model = np.asarray(model_metrics[t, s][m], dtype=float)
                if base.shape[0] == 0:
                    flags[metric][t, s] = np.zeros(0, dtype=bool)
                    continue
                f = improved_units(list(base), list(model), lower_is_better=metric == "mse")
                flags[metric][t, s] = f
                matrices[metric][ti, si] = f.mean()
    return flags, matrices


class EpochProgressBar(L.Callback):
    def __init__(self, max_epochs, model_name):
        super().__init__()
        self.max_epochs = max_epochs
        self.model_name = model_name
        self.pbar = None

    def on_fit_start(self, trainer, pl_module):
        # Initialize tqdm progress bar
        self.pbar = tqdm(total=self.max_epochs, desc=f"Training {self.model_name}", initial=trainer.current_epoch, leave=False)

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        
        train_loss = metrics.get("train_loss_epoch")
        val_loss = metrics.get("valid_loss_epoch")
        
        postfix = {}
        if train_loss is not None:
            postfix["train_loss"] = f"{train_loss.item():.4f}"
        if val_loss is not None:
            postfix["val_loss"] = f"{val_loss.item():.4f}"
            
        self.pbar.set_postfix(postfix)
        self.pbar.update(1)

    def on_fit_end(self, trainer, pl_module):
        if getattr(self, 'pbar', None) is not None:
            if getattr(trainer, 'should_stop', False):
                self.pbar.total = self.pbar.n
                self.pbar.refresh()
        if self.pbar is not None:
            self.pbar.close()

# ======================================================================================================================
# Multi-session real-data analysis (mean-cov-model-real-analysis.ipynb)
# ======================================================================================================================
def load_sessions_data(paths):
    """Load one or several data files made by filter_data.m (data_tony.mat, data_gin.mat) into one dict of sessions.
    Files that do not exist are skipped with a message; session numbers must be unique across files."""
    import scipy.io as sio

    paths = [paths] if isinstance(paths, str) else list(paths)
    loaded = []
    for path in paths:
        if not Path(path).exists():
            print(f"{path} not found, skipped")
            continue
        loaded.append(sio.loadmat(path, squeeze_me=True, struct_as_record=False))
        print(f"loaded {path}: sessions {[int(n) for n in np.atleast_1d(loaded[-1]['session_names'])]}")
    if not loaded:
        raise FileNotFoundError(f"None of {paths} exists; build them with filter_data.m")

    def per_session(data, key):
        return [data[key]] if int(data["num_sessions"]) == 1 else list(data[key])

    merged = dict(loaded[0])
    for key in ("spikes", "position_vars", "task_vars", "unit_names", "channel_names", "unit_types", "events"):
        merged[key] = [x for d in loaded for x in per_session(d, key)]
    merged["session_names"] = np.concatenate([np.atleast_1d(d["session_names"]) for d in loaded]).astype(int)
    merged["num_sessions"] = len(merged["session_names"])
    for d in loaded[1:]:
        if not np.allclose(d["bin_times"], merged["bin_times"]) or d["bin_size"] != merged["bin_size"]:
            raise ValueError("bin_times / bin_size differ between data files")
        if list(d["task_var_names"]) != list(merged["task_var_names"]):
            raise ValueError("task_var_names differ between data files")
    if len(set(merged["session_names"])) != len(merged["session_names"]):
        raise ValueError("a session number appears in more than one data file")
    return merged


def trial_loss_report(spikes, position_vars, task_vars, unit_names, task_var_names):
    """Why trials are lost before cleaning: non-finite values (and the units that cause them), an all-zero position and
    `tunp`/`tslp` outside 2-60 s. A unit with non-finite values in many trials costs all of them."""
    task_var_names = list(task_var_names)
    bad_by_unit = (~np.isfinite(spikes)).any(axis=2).sum(axis=0)
    order = np.argsort(-bad_by_unit)
    interval = 0
    for name in ("tunp", "tslp"):
        values = task_vars[:, task_var_names.index(name)]
        interval += int(((values <= 2) | (values >= 60)).sum())
    return {
        "n_trials": int(spikes.shape[0]),
        "non_finite_spikes": int((~np.isfinite(spikes).all(axis=(1, 2))).sum()),
        "non_finite_position": int((~np.isfinite(position_vars).all(axis=(1, 2))).sum()),
        "non_finite_task": int((~np.isfinite(task_vars).all(axis=1)).sum()),
        "zero_position": int((position_vars == 0).all(axis=(1, 2)).sum()),
        "interval": interval,
        "units_with_non_finite": {int(unit_names[i]): int(bad_by_unit[i]) for i in order if bad_by_unit[i] > 0},
    }


def fold_validation_indices(n_trials, seed, k):
    """Validation trial indices of every fold, the same blocks as prepare_kfold_datasets."""
    shuffled = np.random.default_rng(seed).permutation(n_trials)
    sizes = np.full(k, n_trials // k, dtype=int)
    sizes[: n_trials % k] += 1
    return np.split(shuffled, np.cumsum(sizes)[:-1])


def session_fingerprint(Conf, unit_names, trial_indices, k, extra=""):
    """Identity of the data a cached result was computed from: the units, the kept trials, the number of folds and the seed.
    A result with another fingerprint (different cleaning, folds or seed) is not reused."""
    import hashlib
    import json

    h = hashlib.sha1()
    h.update(np.asarray(unit_names, dtype=np.float64).tobytes())
    h.update(np.asarray(trial_indices, dtype=np.int64).tobytes())
    h.update(f"{k}|{Conf.seed}|{Conf.data.n_bins}|{extra}".encode())
    training = {key: value for key, value in Conf.training.items() if key not in ("n_shuffles", "n_permutations")}
    h.update(json.dumps([training, Conf.model_type, Conf.optimization], sort_keys=True, default=str).encode())
    return h.hexdigest()


def state_signature(state_dict):
    """A number that changes when the weights change (tells whether a mean-cov result started from this mean model)."""
    return float(sum(v.double().abs().sum().item() for v in state_dict.values() if torch.is_floating_point(v)))


def fold_is_trained(checkpoint_dir, fingerprint, weights="final"):
    """True when the fold in `checkpoint_dir` was trained to the end on data with this fingerprint and the files needed for
    `weights` ('final' = the weights after the last epoch, as in mean-cov-model.ipynb; 'best' = lowest validation loss) exist."""
    import glob
    import json

    marker = Path(checkpoint_dir) / "trained.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved.get("fingerprint") != fingerprint or "history" not in saved:
        return False
    if weights == "final":
        return (Path(checkpoint_dir) / "final.pt").exists()
    return bool(glob.glob(os.path.join(checkpoint_dir, "checkpoints", "best-*.ckpt")))


def mark_fold_trained(checkpoint_dir, fingerprint, lit_model, trainer):
    """Record that a fold was trained to the end: the data fingerprint, the complete training history and the weights after the
    last epoch (the best checkpoint is written by the trainer itself)."""
    import json

    (Path(checkpoint_dir) / "trained.json").write_text(json.dumps({"fingerprint": fingerprint, "history": trainer.history.history}))
    torch.save({k: v.detach().cpu() for k, v in lit_model.state_dict().items()}, Path(checkpoint_dir) / "final.pt")


def clear_checkpoint_dir(checkpoint_dir):
    import shutil

    shutil.rmtree(checkpoint_dir, ignore_errors=True)


def restore_fold_weights(lit_model, trainer, checkpoint_dir, weights="final"):
    """Load the weights of a trained fold into the model and its complete training history into the trainer.
    weights: 'final' (after the last epoch, what mean-cov-model.ipynb evaluates) or 'best' (checkpoint with the lowest validation loss)."""
    import glob
    import json

    saved = json.loads((Path(checkpoint_dir) / "trained.json").read_text())
    trainer.history.history = saved["history"]
    if weights == "final":
        state = torch.load(Path(checkpoint_dir) / "final.pt", map_location=lit_model.device, weights_only=False)
        lit_model.load_state_dict(state, strict=True)
    else:
        best = sorted(glob.glob(os.path.join(checkpoint_dir, "checkpoints", "best-*.ckpt")))
        checkpoint = torch.load(best[0], map_location=lit_model.device, weights_only=False)
        lit_model.load_state_dict(checkpoint["state_dict"], strict=False)


# ---------------------------------------------------------------- streaming SHAP runs
def shap_accumulator(n_trials, n_vars, n_bins, n_units, n_runs):
    """Sums, sums of squares and counts per (trial, variable, bin, unit) over the runs, and the per-run unit selectivity."""
    return {
        "sum": np.zeros((n_trials, n_vars, n_bins, n_units)),
        "sumsq": np.zeros((n_trials, n_vars, n_bins, n_units)),
        "count": np.zeros((n_trials, n_vars, n_bins, n_units), dtype=np.int32),
        "sel": np.full((n_runs, n_vars, n_units), np.nan),
        "n_done": 0,
    }


def update_shap_accumulator(accumulator, shap_values, time_mask):
    """Add the SHAP values of one run; selectivity = maximum over the window of the trial-averaged absolute SHAP."""
    import warnings

    values = np.asarray(shap_values, dtype=np.float64)
    finite = np.isfinite(values)
    accumulator["sum"] += np.where(finite, values, 0.0)
    accumulator["sumsq"] += np.where(finite, values * values, 0.0)
    accumulator["count"] += finite
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        accumulator["sel"][accumulator["n_done"]] = np.nanmax(np.nanmean(np.abs(values[:, :, time_mask, :]), axis=0), axis=1)
    accumulator["n_done"] += 1


def save_shap_accumulator(path, accumulator, fingerprint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, sum=accumulator["sum"], sumsq=accumulator["sumsq"], count=accumulator["count"],
             sel=accumulator["sel"], n_done=accumulator["n_done"], fp=np.array(fingerprint))
    os.replace(tmp, path)


def load_shap_accumulator(path, fingerprint, shape, n_runs):
    """Resume from `path` if it was made from the same data; otherwise start a new accumulator of `shape`
    (trials, variables, bins, units)."""
    path = Path(path)
    if path.exists():
        saved = np.load(path)
        if "fp" in saved.files and str(saved["fp"]) == fingerprint:
            sel = saved["sel"]
            if sel.shape[0] != n_runs:
                sel = np.concatenate([sel, np.full((max(n_runs - sel.shape[0], 0), *sel.shape[1:]), np.nan)])[:n_runs]
            return {"sum": saved["sum"], "sumsq": saved["sumsq"], "count": saved["count"], "sel": sel,
                    "n_done": int(saved["n_done"])}
        print(f"{path.name}: saved runs were made from other data (cleaning, folds, seed), starting again")
    return shap_accumulator(shape[0], shape[1], shape[2], shape[3], n_runs)


def shap_accumulator_moments(accumulator):
    """Mean and variance (ddof = 1) over the runs, per (trial, variable, bin, unit)."""
    count = accumulator["count"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = accumulator["sum"] / count
        var = np.maximum((accumulator["sumsq"] - count * mean ** 2) / (count - 1), 0.0)
    return mean, var


# ---------------------------------------------------------------- selectivity
def find_knee(effect, min_points=3, min_slope_ratio=2.0):
    """Start of the U shape of a ranked-selectivity curve.

    Two straight lines that meet at the knee are fitted to the sorted values: y = a + b1 x + (b2 - b1) max(0, x - k), searched
    over k. The left line has slope b1 and the right line slope b2; the knee k is where they intersect by construction. The
    curve must turn upward: b2 > 0 and b2 >= min_slope_ratio * max(b1, 0), otherwise there is no knee (None).
    """
    y = np.sort(np.asarray(effect, dtype=float)[np.isfinite(effect)])
    n = len(y)
    if n < 2 * min_points + 1:
        return None
    x = np.arange(1, n + 1, dtype=float)
    single = np.polyfit(x, y, 1)
    sse_single = float(np.sum((y - np.polyval(single, x)) ** 2))
    best = None
    for k in range(min_points, n - min_points + 1):
        design = np.column_stack([np.ones(n), x, np.maximum(0.0, x - k)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        a, b1, b2 = coef
        slope_left, slope_right = b1, b1 + b2
        if slope_right <= 0 or slope_right < min_slope_ratio * max(slope_left, 0.0):
            continue
        sse = float(np.sum((y - design @ coef) ** 2))
        if best is None or sse < best[0]:
            best = (sse, k, a, slope_left, slope_right)
    if best is None:
        return None
    sse, k, a, slope_left, slope_right = best
    knee_y = a + slope_left * k
    return {"rank": int(k), "effect": float(y[k - 1]), "fitted_effect": float(knee_y), "n": n,
            "left": (float(slope_left), float(a)),
            "right": (float(slope_right), float(knee_y - slope_right * k)),
            "gain": 1.0 - sse / sse_single if sse_single > 0 else 0.0}


def selectivity_thresholds(effects, min_effect):
    """Minimum effect size of every variable for every session, from {session name: (variables, units) effect sizes}.

    min_effect: a number, the same for every variable and session, or "knee": the knee (find_knee) of the ranked curve of
    all units of the session's monkey (the name before the first "_"); a variable without a knee has no selective unit (inf).
    """
    if min_effect != "knee":
        return {name: np.full(len(effect), float(min_effect)) for name, effect in effects.items()}
    monkey = lambda name: name.split("_")[0]
    knees = {}
    for m in {monkey(name) for name in effects}:
        pooled = np.concatenate([effect for name, effect in effects.items() if monkey(name) == m], axis=1)
        knees[m] = np.array([np.inf if (knee := find_knee(e)) is None else knee["effect"] for e in pooled])
    return {name: knees[monkey(name)] for name in effects}


def compute_fold_metrics(Conf, Y_folds, Y_hat_folds):
    """Metrics of a model over the folds of one session. Y_folds / Y_hat_folds: one (trials, bins, units) array per fold.
    Returns the trial-level correlation, R2 and MSE of all folds side by side (units x trials) and the unit-level
    correlation, R2 and MSE (mean over the trials of a fold, then over the folds)."""
    import warnings

    per_fold = [compute_metrics(Conf, y, y_hat) for y, y_hat in zip(Y_folds, Y_hat_folds)]
    trial = [np.concatenate([np.asarray(m[i]) for m in per_fold], axis=1) for i in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        unit = [np.nanmean(np.stack([np.nanmean(np.asarray(m[i]), axis=1) for m in per_fold]), axis=0) for i in range(3)]
    return (*trial, *unit)
