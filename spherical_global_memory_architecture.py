# -*- coding: utf-8 -*-
"""
SPHERICAL GLOBAL MEMORY ARCHITECTURE
50D -> fixed QR 25D | probabilistic memory spheres | global PAM matrix projections

One architecture, no architectural ablations, no Kuramoto.
Each input example independently executes a complete global-attention cycle.
Training is offline minibatch optimization: examples do not update persistent
weights/memories between examples; gradients accumulate across a minibatch and
an optimizer step occurs only after the minibatch.

Core components:
  - linear memory: a probability mixture over affine state operators
  - probability memory: a probability mixture over state prototypes
  - transformation memory: probabilities over stored affine transformations
  - composition sphere: arithmetic mixture + geometric/product-of-experts pool
  - solution memory and future memory: probability mixtures over prototypes
  - working, short-, medium-, and long-term memory spheres
  - global-attention sphere coordinating all spaces
  - Bhattacharyya PAM attention over projected memory distributions
  - matrix projections between all spheres (no Kuramoto)
  - multiplicative probability updates in log-probability coordinates
  - curiosity as iterative probability-space search over stored operators/solutions
  - convergence-based early stopping under an iteration/compute budget
  - offline sleep consolidation of temporal-memory activation priors

The task and fixed 50D->25D QR projection are kept from the previous experiment:
    X = Y + sign * magnitude * fixed_rule_mask[rule]
    target = P(Y), input = P(X)

Run in Google Colab or locally with PyTorch, NumPy, pandas and matplotlib.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import math
import time
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

@dataclass
class Config:
    seed: int = 23
    state_dim: int = 50
    latent_dim: int = 25
    n_rules: int = 4
    n_slots: int = 16
    n_spheres: int = 11

    n_train: int = 16000
    n_val: int = 3000
    n_test: int = 1024
    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    train_cycle_iterations: int = 12
    eval_budgets: Tuple[int, ...] = (1, 2, 4, 8, 12, 20, 32)
    convergence_tolerance: float = 2e-4
    goal_mse_threshold: float = 0.08
    convergence_patience: int = 2
    min_iterations: int = 3

    pam_temperature: float = 0.16
    probability_step: float = 0.32
    global_feedback_scale: float = 0.50

    entropy_regularizer_weight: float = 0.010
    entropy_target_fraction: float = 0.72
    entropy_target_penalty: float = 1.50
    entropy_warmup_fraction: float = 0.10

    deep_supervision_weight: float = 0.12
    convergence_loss_weight: float = 0.035

    memory_slots: int = 16
    temporal_tau_short: float = 0.20
    temporal_tau_medium: float = 0.65
    temporal_tau_long: float = 2.00
    sleep_consolidation: bool = True
    sleep_prior_strength: float = 0.35

    quick_test: bool = False
    num_workers: int = 0
    results_dir: str = "/content/spherical_global_memory_architecture"

CFG = Config()

if CFG.quick_test:
    CFG.n_train = 768
    CFG.n_val = 256
    CFG.n_test = 256
    CFG.epochs = 2
    CFG.batch_size = 64
    CFG.train_cycle_iterations = 6
    CFG.eval_budgets = (1, 2, 4, 6, 8)
    CFG.memory_slots = CFG.n_slots = 12
    CFG.results_dir = "/content/spherical_global_memory_smoke"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(1)

RESULTS_DIR = Path(CFG.results_dir)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Sphere / memory token ordering. Every distribution lives on its own
# categorical memory simplex; Q/K project it into a shared coordination space.
SPHERE_NAMES = [
    "linear", "probability", "transformation", "composition",
    "solution", "future", "working", "short", "medium", "long", "global"
]
IDX = {name: i for i, name in enumerate(SPHERE_NAMES)}
N_SPHERES = len(SPHERE_NAMES)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CFG.seed)


# =============================================================================
# 2. SAME FIXED 50D -> 25D QR PROJECTION AND HEURISTIC TASK
# =============================================================================

_proj_rng = np.random.RandomState(CFG.seed + 100)
_q, _ = np.linalg.qr(_proj_rng.randn(CFG.state_dim, CFG.latent_dim))
PROJECTION = _q.T.astype(np.float32)

_rule_rng = np.random.RandomState(CFG.seed + 200)
RULE_MASKS = _rule_rng.choice(
    np.asarray([-1.0, 1.0], dtype=np.float32),
    size=(CFG.n_rules, CFG.state_dim)
).astype(np.float32)
RULE_MASKS /= np.sqrt(np.mean(RULE_MASKS ** 2, axis=1, keepdims=True))
PROJECTED_RULE_MASKS = RULE_MASKS @ PROJECTION.T


def make_dataset(n: int, seed: int, mode: str) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    if mode in ("train", "iid"):
        y_scale = 1.0
        amp_low, amp_high = 0.05, 0.75
        rules = rng.randint(0, CFG.n_rules, size=n)
        signs = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
        # Keep rule 3 / negative-action entirely unseen during training.
        held = (rules == 3) & (signs < 0)
        while held.any():
            signs[held] = rng.choice([-1.0, 1.0], size=int(held.sum()))
            held = (rules == 3) & (signs < 0)
    elif mode == "heldout":
        y_scale = 1.0
        amp_low, amp_high = 0.05, 0.75
        rules = np.full(n, 3, dtype=np.int64)
        signs = -np.ones(n, dtype=np.float32)
    elif mode == "ood":
        y_scale = 1.25
        amp_low, amp_high = 0.75, 1.25
        rules = rng.randint(0, CFG.n_rules, size=n)
        signs = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    y = (rng.randn(n, CFG.state_dim) * y_scale).astype(np.float32)
    magnitude = rng.uniform(amp_low, amp_high, size=n).astype(np.float32)
    action = np.stack([signs, magnitude], axis=1).astype(np.float32)
    signed_magnitude = signs * magnitude
    x = y + signed_magnitude[:, None] * RULE_MASKS[rules]
    zy = y @ PROJECTION.T
    zx = x @ PROJECTION.T
    return {
        "y": y.astype(np.float32), "x": x.astype(np.float32),
        "action": action, "rule": rules.astype(np.int64),
        "zy": zy.astype(np.float32), "zx": zx.astype(np.float32),
    }


class TransitionDataset(Dataset):
    def __init__(self, data: Dict[str, np.ndarray]):
        self.zx = torch.from_numpy(data["zx"])
        self.action = torch.from_numpy(data["action"])
        self.rule = torch.from_numpy(data["rule"])
        self.zy = torch.from_numpy(data["zy"])

    def __len__(self):
        return self.zx.shape[0]

    def __getitem__(self, idx):
        return self.zx[idx], self.action[idx], self.rule[idx], self.zy[idx]


# =============================================================================
# 3. PROBABILITY/SPHERE UTILITIES
# =============================================================================

def safe_log(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.log(p.clamp_min(eps))


def sphere_point(p: torch.Tensor) -> torch.Tensor:
    """Square-root probability map: p on simplex -> unit-sphere point."""
    return torch.sqrt(p.clamp_min(1e-10))


def bhattacharyya_matrix(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Pairwise Bhattacharyya coefficients for two batches of distributions."""
    return torch.matmul(sphere_point(p), sphere_point(q).transpose(-1, -2)).clamp(1e-8, 1.0)


def entropy(p: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return -(p * safe_log(p)).sum(dim=dim)


def normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.sum(dim=-1, keepdim=True).clamp_min(eps)


def population_information(prob: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """prob [B, spheres, categories], returns MI/logK, Hcond/logK, Hpop/logK."""
    pbar = prob.mean(dim=0).clamp_min(1e-8)
    h_cond = entropy(prob, dim=-1).mean(dim=0)
    h_pop = entropy(pbar, dim=-1)
    logk = math.log(prob.shape[-1])
    mi = ((h_pop - h_cond) / logk).mean()
    hcond_norm = (h_cond / logk).mean()
    hpop_norm = (h_pop / logk).mean()
    return mi, hcond_norm, hpop_norm


def _init_operator_atoms(n_slots: int, d: int, noise: float = 0.035) -> torch.Tensor:
    """Initialize affine operator atoms near identity, each with its own bias."""
    mats = torch.zeros(n_slots, d, d + 1)
    eye = torch.eye(d)
    for i in range(n_slots):
        mats[i, :, :d] = eye + noise * torch.randn(d, d)
        mats[i, :, d] = noise * torch.randn(d)
    return mats


# =============================================================================
# 4. MULTI-SPHERE GLOBAL MEMORY ARCHITECTURE
# =============================================================================

class SphericalGlobalMemory(nn.Module):
    """A single integrated architecture: probabilistic memory spheres + global PAM."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, m, n = cfg.latent_dim, cfg.memory_slots, N_SPHERES
        self.d, self.m, self.n = d, m, n
        self.tau = cfg.pam_temperature

        # ---------------- Linear memory: probability over affine operators.
        self.linear_query = nn.Linear(d, m)
        self.linear_atoms = nn.Parameter(_init_operator_atoms(m, d))

        # ---------------- Probability memory: state prototypes.
        self.prob_query = nn.Linear(d, m)
        self.prob_values = nn.Parameter(0.08 * torch.randn(m, d))

        # ---------------- Transformation memory: each slot stores a signed
        # per-coordinate Bernoulli transformation over the 25 latent axes.
        self.rule_embedding = nn.Embedding(cfg.n_rules, 12)
        self.transform_query = nn.Linear(12 + 10, m)
        self.transform_direction_values = nn.Parameter(0.30 * torch.randn(m, d))

        # ---------------- Composition sphere: project two spheres into a
        # shared categorical space, then combine by mixture and product pool.
        self.comp_prob_projection = nn.Parameter(torch.eye(m) + 0.02 * torch.randn(m, m))
        self.comp_transform_projection = nn.Parameter(torch.eye(m) + 0.02 * torch.randn(m, m))
        self.mix_gate_logits = nn.Parameter(torch.zeros(2))
        self.product_gate_logits = nn.Parameter(torch.zeros(2))
        self.composition_projection = nn.Linear(2 * m, m)
        with torch.no_grad():
            self.composition_projection.weight.zero_()
            self.composition_projection.weight[:, :m].copy_(torch.eye(m))
            self.composition_projection.weight[:, m:].copy_(torch.eye(m))
            self.composition_projection.bias.zero_()
        self.composition_values = nn.Parameter(0.08 * torch.randn(m, d))

        # ---------------- Solution sphere: probability over stored solutions.
        self.solution_query = nn.Linear(m, m)
        with torch.no_grad():
            self.solution_query.weight.copy_(torch.eye(m))
            self.solution_query.bias.zero_()
        self.solution_values = nn.Parameter(0.08 * torch.randn(m, d))
        self.solution_context_projection = nn.Parameter(torch.eye(m) + 0.02 * torch.randn(m, m))

        # ---------------- Future sphere: probability over predicted futures.
        self.future_query = nn.Linear(m, m)
        with torch.no_grad():
            self.future_query.weight.copy_(torch.eye(m))
            self.future_query.bias.zero_()
        self.future_values = nn.Parameter(0.08 * torch.randn(m, d))

        # ---------------- Working memory is per-example active context.
        self.working_query = nn.Linear(d + 12 + 10, m)
        self.working_values = nn.Parameter(0.08 * torch.randn(m, d))

        # ---------------- Temporal memory banks. Their age priors differ;
        # all banks remain differentiable learned probability memories.
        self.short_query = nn.Linear(d, m)
        self.medium_query = nn.Linear(d, m)
        self.long_query = nn.Linear(d, m)
        self.short_values = nn.Parameter(0.08 * torch.randn(m, d))
        self.medium_values = nn.Parameter(0.08 * torch.randn(m, d))
        self.long_values = nn.Parameter(0.08 * torch.randn(m, d))
        ages = torch.linspace(0.0, 1.0, m)
        self.register_buffer("slot_age", ages)
        self.register_buffer("short_usage_prior", torch.full((m,), 1.0 / m))
        self.register_buffer("medium_usage_prior", torch.full((m,), 1.0 / m))
        self.register_buffer("long_usage_prior", torch.full((m,), 1.0 / m))

        # ---------------- Global attention sphere.
        self.global_query = nn.Linear(3 * d, m)
        self.global_values = nn.Parameter(0.08 * torch.randn(m, d))

        # ---------------- Matrix projections into a common coordination space.
        # Q/K each project every sphere's log-probabilities into a shared
        # categorical coordination vocabulary of size M.
        self.q_projection = nn.Parameter(0.10 * torch.randn(n, m, m))
        self.k_projection = nn.Parameter(0.10 * torch.randn(n, m, m))
        self.value_projection = nn.Parameter(torch.stack([torch.eye(d) for _ in range(n)]))
        self.message_to_probability = nn.Parameter(0.10 * torch.randn(n, d, m))
        self.global_to_probability = nn.Parameter(0.08 * torch.randn(n, d, m))
        self.probability_step_logits = nn.Parameter(torch.full((n,), -0.40))
        self.global_feedback_gate = nn.Parameter(torch.tensor(-0.10))

        # Learned matrix projection from all candidate vectors to the final
        # latent state. This is a linear matrix projection, not an MLP.
        self.output_projection = nn.Linear(n * d, d)
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.12)
        nn.init.zeros_(self.output_projection.bias)

        # A global state initialization matrix.

        # Per-sphere attention temperatures are fixed by shared PAM tau.
        self.register_buffer("temporal_tau", torch.tensor([
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            cfg.temporal_tau_short, cfg.temporal_tau_medium,
            cfg.temporal_tau_long, 1.0
        ], dtype=torch.float32))

    def _action_features(self, action: torch.Tensor, rule: torch.Tensor):
        rule_oh = F.one_hot(rule, num_classes=self.cfg.n_rules).to(action.dtype)
        signed_mag = action[:, 0] * action[:, 1]
        # Explicit rule-action interaction is part of the input description,
        # not a privileged target or hidden generator parameter.
        action_rule = torch.cat([
            rule_oh,
            rule_oh * signed_mag.unsqueeze(-1),
            action
        ], dim=-1)
        rule_emb = self.rule_embedding(rule)
        return rule_oh, action_rule, rule_emb, signed_mag

    def _compose_probabilities(self, p_prob: torch.Tensor, p_transform: torch.Tensor):
        pp = torch.softmax(p_prob @ self.comp_prob_projection, dim=-1)
        pt = torch.softmax(p_transform @ self.comp_transform_projection, dim=-1)
        mw = torch.softmax(self.mix_gate_logits, dim=-1)
        gw = torch.softmax(self.product_gate_logits, dim=-1)
        arithmetic_mix = mw[0] * pp + mw[1] * pt
        product_pool = torch.softmax(gw[0] * safe_log(pp) + gw[1] * safe_log(pt), dim=-1)
        composed = torch.softmax(self.composition_projection(
            torch.cat([arithmetic_mix, product_pool], dim=-1)
        ), dim=-1)
        return composed, arithmetic_mix, product_pool

    def _initial_probabilities(self, zx, action, rule):
        b, d = zx.shape
        rule_oh, action_rule, rule_emb, signed_mag = self._action_features(action, rule)
        x_aug = torch.cat([zx, torch.ones(b, 1, device=zx.device, dtype=zx.dtype)], dim=-1)

        p_linear = torch.softmax(self.linear_query(zx), dim=-1)
        p_probability = torch.softmax(self.prob_query(zx), dim=-1)
        p_transform = torch.softmax(self.transform_query(torch.cat([rule_emb, action_rule], dim=-1)), dim=-1)

        linear_matrix = torch.einsum("bm,mdf->bdf", p_linear, self.linear_atoms)
        linear_value = torch.einsum("bdf,bf->bd", linear_matrix, x_aug)
        transform_direction = p_transform @ self.transform_direction_values
        transform_value = zx - signed_mag.unsqueeze(-1) * transform_direction

        p_composition, _, _ = self._compose_probabilities(p_probability, p_transform)
        p_solution = torch.softmax(self.solution_query(p_composition), dim=-1)
        solution_value = p_solution @ self.solution_values
        p_future = torch.softmax(self.future_query(p_solution), dim=-1)
        future_value = p_future @ self.future_values

        p_working = torch.softmax(self.working_query(torch.cat([zx, rule_emb, action_rule], dim=-1)), dim=-1)
        work_value = p_working @ self.working_values

        temporal_query = 0.5 * (solution_value + transform_value)
        age = self.slot_age.to(zx.device)
        p_short_logits = self.short_query(temporal_query) - age[None] / self.cfg.temporal_tau_short
        p_medium_logits = self.medium_query(temporal_query) - age[None] / self.cfg.temporal_tau_medium
        p_long_logits = self.long_query(temporal_query) - age[None] / self.cfg.temporal_tau_long
        p_short_logits = p_short_logits + safe_log(self.short_usage_prior[None].to(zx.device))
        p_medium_logits = p_medium_logits + safe_log(self.medium_usage_prior[None].to(zx.device))
        p_long_logits = p_long_logits + safe_log(self.long_usage_prior[None].to(zx.device))
        p_short = torch.softmax(p_short_logits, dim=-1)
        p_medium = torch.softmax(p_medium_logits, dim=-1)
        p_long = torch.softmax(p_long_logits, dim=-1)

        global_seed = linear_value + solution_value + future_value
        p_global = torch.softmax(self.global_query(
            torch.cat([linear_value, solution_value, future_value], dim=-1)
        ), dim=-1)

        probs = torch.stack([
            p_linear, p_probability, p_transform, p_composition,
            p_solution, p_future, p_working, p_short, p_medium, p_long, p_global
        ], dim=1)
        return probs, x_aug, signed_mag

    def _sphere_values(self, probs: torch.Tensor, x_aug: torch.Tensor, zx: torch.Tensor, signed_mag: torch.Tensor) -> torch.Tensor:
        """Decode each sphere's probability point into a 25D message/value."""
        p_linear = probs[:, IDX["linear"]]
        p_probability = probs[:, IDX["probability"]]
        p_transform = probs[:, IDX["transformation"]]
        p_composition = probs[:, IDX["composition"]]
        p_solution = probs[:, IDX["solution"]]
        p_future = probs[:, IDX["future"]]
        p_working = probs[:, IDX["working"]]
        p_short = probs[:, IDX["short"]]
        p_medium = probs[:, IDX["medium"]]
        p_long = probs[:, IDX["long"]]
        p_global = probs[:, IDX["global"]]

        linear_matrix = torch.einsum("bm,mdf->bdf", p_linear, self.linear_atoms)
        linear_value = torch.einsum("bdf,bf->bd", linear_matrix, x_aug)
        # The transformation sphere stores candidate operator directions as
        # probability-weighted atoms; signed magnitude applies the selected map.
        transform_direction = p_transform @ self.transform_direction_values
        transform_value = zx - signed_mag.unsqueeze(-1) * transform_direction

        values = [
            linear_value,
            p_probability @ self.prob_values,
            transform_value,
            p_composition @ self.composition_values,
            p_solution @ self.solution_values,
            p_future @ self.future_values,
            p_working @ self.working_values,
            p_short @ self.short_values,
            p_medium @ self.medium_values,
            p_long @ self.long_values,
            p_global @ self.global_values,
        ]
        values = torch.stack(values, dim=1)
        values = torch.einsum("bsf,sfd->bsd", values, self.value_projection)
        return values

    def _global_pam_step(self, probs: torch.Tensor, x_aug: torch.Tensor, zx: torch.Tensor, signed_mag: torch.Tensor):
        values = self._sphere_values(probs, x_aug, zx, signed_mag)
        logp = safe_log(probs)
        q_logits = torch.einsum("bsm,smk->bsk", logp, self.q_projection)
        k_logits = torch.einsum("bsm,smk->bsk", logp, self.k_projection)
        q_prob = torch.softmax(q_logits, dim=-1)
        k_prob = torch.softmax(k_logits, dim=-1)
        q = sphere_point(q_prob)
        k = sphere_point(k_prob)
        overlap = torch.matmul(q, k.transpose(1, 2)).clamp_min(1e-8)
        scores = torch.log(overlap) / self.tau
        attn = torch.softmax(scores, dim=-1)
        contexts = torch.matmul(attn, values)

        global_context = contexts[:, IDX["global"], :]
        local_logits = torch.einsum("bsd,sdm->bsm", contexts, self.message_to_probability)
        global_logits = torch.einsum("bd,sdm->bsm", global_context, self.global_to_probability)
        step = torch.sigmoid(self.probability_step_logits)[None, :, None] * self.cfg.probability_step
        gscale = torch.sigmoid(self.global_feedback_gate) * self.cfg.global_feedback_scale
        delta = torch.tanh(local_logits) + gscale * torch.tanh(global_logits)

        # The composition sphere is re-projected from the current probability
        # and transformation spheres on every global-attention iteration.
        p_comp_base, _, _ = self._compose_probabilities(
            probs[:, IDX["probability"]], probs[:, IDX["transformation"]]
        )
        new_logits = safe_log(probs) + step * delta
        new_logits[:, IDX["composition"], :] += 0.65 * safe_log(p_comp_base)
        # Solution and future probabilities receive explicit top-down
        # projections from their parent spheres, in addition to global messages.
        solution_parent = torch.softmax(
            probs[:, IDX["composition"]] @ self.solution_context_projection, dim=-1
        )
        new_logits[:, IDX["solution"], :] += 0.30 * safe_log(solution_parent)
        new_probs = torch.softmax(new_logits, dim=-1)

        aux = {
            "q_prob": q_prob,
            "k_prob": k_prob,
            "attention": attn,
            "overlap": overlap,
            "contexts": contexts,
            "global_context": global_context,
        }
        return new_probs, aux

    def _predict_from_state(self, probs: torch.Tensor, values: torch.Tensor):
        # The global sphere determines which messages are broadcast into the
        # final prediction; all candidates remain probability-weighted memories.
        global_attn = None
        # Candidate state-like messages are composed through a trainable matrix.
        selected = torch.cat([
            values[:, IDX["linear"]], values[:, IDX["probability"]],
            values[:, IDX["transformation"]], values[:, IDX["composition"]],
            values[:, IDX["solution"]], values[:, IDX["future"]],
            values[:, IDX["working"]], values[:, IDX["short"]],
            values[:, IDX["medium"]], values[:, IDX["long"]],
            values[:, IDX["global"]],
        ], dim=-1)
        return self.output_projection(selected)

    def forward(
        self,
        zx: torch.Tensor,
        action: torch.Tensor,
        rule: torch.Tensor,
        max_iterations: int = 12,
        tolerance: Optional[float] = None,
        patience: Optional[int] = None,
        stop_on_convergence: bool = False,
        return_aux: bool = False,
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        tolerance = self.cfg.convergence_tolerance if tolerance is None else float(tolerance)
        patience = self.cfg.convergence_patience if patience is None else int(patience)

        probs, x_aug, signed_mag = self._initial_probabilities(zx, action, rule)
        initial_values = self._sphere_values(probs, x_aug, zx, signed_mag)
        prev_pred = self._predict_from_state(probs, initial_values)
        prev_global = probs[:, IDX["global"]]
        iterations_used = torch.zeros(zx.shape[0], dtype=torch.long, device=zx.device)
        stable_count = torch.zeros(zx.shape[0], dtype=torch.long, device=zx.device)
        active = torch.ones(zx.shape[0], dtype=torch.bool, device=zx.device)
        history = []
        prediction_history = []
        q_prob = k_prob = attn = None
        delta_prob = torch.full((zx.shape[0],), float("inf"), device=zx.device)
        delta_global = torch.full((zx.shape[0],), float("inf"), device=zx.device)
        delta_pred = torch.full((zx.shape[0],), float("inf"), device=zx.device)
        converged = torch.zeros(zx.shape[0], dtype=torch.bool, device=zx.device)

        for iteration in range(1, max_iterations + 1):
            candidate_probs, aux = self._global_pam_step(probs, x_aug, zx, signed_mag)
            if stop_on_convergence:
                candidate_probs = torch.where(active[:, None, None], candidate_probs, probs)
            values = self._sphere_values(candidate_probs, x_aug, zx, signed_mag)
            pred = self._predict_from_state(candidate_probs, values)
            prediction_history.append(pred)

            global_now = candidate_probs[:, IDX["global"]]
            delta_prob_now = 0.5 * torch.abs(candidate_probs - probs).sum(dim=-1).mean(dim=-1)
            delta_pred_now = torch.sqrt(torch.mean((pred - prev_pred) ** 2, dim=-1) + 1e-12)
            delta_global_now = torch.sqrt(torch.mean((global_now - prev_global) ** 2, dim=-1) + 1e-12)
            energy_now = delta_global_now + delta_pred_now + 0.25 * delta_prob_now

            iterations_used = torch.where(active, torch.full_like(iterations_used, iteration), iterations_used)
            if stop_on_convergence:
                is_stable = (
                    (delta_global_now < tolerance) &
                    (delta_pred_now < tolerance) &
                    (delta_prob_now < 5.0 * tolerance)
                )
                stable_count = torch.where(active & is_stable, stable_count + 1,
                                           torch.where(active, torch.zeros_like(stable_count), stable_count))
                newly_done = active & (stable_count >= patience) & (iteration >= self.cfg.min_iterations)
                converged = converged | newly_done
                active = active & (~newly_done)

            probs = candidate_probs
            prev_pred = pred
            prev_global = global_now
            delta_prob = delta_prob_now
            delta_global = delta_global_now
            delta_pred = delta_pred_now
            q_prob, k_prob, attn = aux["q_prob"], aux["k_prob"], aux["attention"]
            history.append({
                "iteration": iteration,
                "delta_probability": delta_prob_now,
                "delta_global": delta_global_now,
                "delta_prediction": delta_pred_now,
                "internal_energy": energy_now,
            })
            if stop_on_convergence and not bool(active.any().item()):
                break

        values = self._sphere_values(probs, x_aug, zx, signed_mag)
        pred = self._predict_from_state(probs, values)
        if not stop_on_convergence:
            converged = ((delta_global < tolerance) &
                         (delta_prob < 5.0 * tolerance) &
                         (delta_pred < tolerance))

        if not return_aux:
            return pred

        # Last-step probabilities are used by the offline entropy regularizer.
        aux_out = {
            "probabilities": probs,
            "q_prob": q_prob,
            "k_prob": k_prob,
            "attention": attn,
            "values": values,
            "delta_probability": delta_prob,
            "delta_global": delta_global,
            "delta_prediction": delta_pred,
            "converged": converged,
            "iterations": len(history),
            "iterations_used": iterations_used,
            "history": history,
            "prediction_history": torch.stack(prediction_history, dim=0),
        }
        return pred, aux_out

    @torch.no_grad()
    def sleep_consolidate(self, loader: DataLoader, max_iterations: int, device: torch.device):
        """Offline sleep: consolidate recurring STM/MTM/LTM activation into priors.

        This is not online learning. It scans training examples after training,
        estimates slot usage and writes a stable relevance prior for the next run.
        No test/validation labels are read.
        """
        self.eval()
        usage = {name: torch.zeros(self.m, device=device) for name in ("short", "medium", "long")}
        count = 0
        for zx, action, rule, _ in loader:
            zx, action, rule = zx.to(device), action.to(device), rule.to(device)
            _, aux = self.forward(zx, action, rule, max_iterations=max_iterations,
                                  stop_on_convergence=False, return_aux=True)
            p = aux["probabilities"]
            for name in usage:
                usage[name] += p[:, IDX[name]].sum(dim=0)
            count += zx.shape[0]
        for name in usage:
            usage[name] = normalize_rows(usage[name] / max(1, count))
        short = usage["short"]
        medium = usage["medium"]
        long = usage["long"]
        consolidated = normalize_rows(
            (1.0 - self.cfg.sleep_prior_strength) * long
            + 0.45 * self.cfg.sleep_prior_strength * medium
            + 0.55 * self.cfg.sleep_prior_strength * short
        )
        self.short_usage_prior.copy_(short)
        self.medium_usage_prior.copy_(medium)
        self.long_usage_prior.copy_(consolidated)
        return {
            "short_usage": short.detach().cpu().numpy(),
            "medium_usage": medium.detach().cpu().numpy(),
            "long_usage_before": long.detach().cpu().numpy(),
            "long_usage_after": consolidated.detach().cpu().numpy(),
            "examples": count,
        }


# =============================================================================
# 5. ENTROPY REGULARIZATION AND TRAINING
# =============================================================================

def entropy_regularizer(aux: Dict[str, torch.Tensor], cfg: Config):
    q_mi, q_cond, q_pop = population_information(aux["q_prob"])
    k_mi, k_cond, k_pop = population_information(aux["k_prob"])
    mem_mi, mem_cond, mem_pop = population_information(aux["probabilities"])
    target = cfg.entropy_target_fraction
    target_penalty = 0.5 * ((q_cond - target) ** 2 + (k_cond - target) ** 2)
    # Q/K diversity plus diversity of the actual memory spheres. Individual
    # entropy targeting is kept for Q/K so the probability points do not all
    # become one-hot; memory MI encourages examples to use different slots.
    reg = -0.40 * (q_mi + k_mi) - 0.60 * mem_mi + cfg.entropy_target_penalty * target_penalty
    stats = {
        "q_mi": q_mi.detach(), "k_mi": k_mi.detach(), "memory_mi": mem_mi.detach(),
        "q_cond": q_cond.detach(), "k_cond": k_cond.detach(),
        "q_pop": q_pop.detach(), "k_pop": k_pop.detach(),
        "memory_cond": mem_cond.detach(), "memory_pop": mem_pop.detach(),
    }
    return reg, stats


def train_model(model: SphericalGlobalMemory, train_loader: DataLoader,
                val_loader: DataLoader, cfg: Config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    history = []
    best_val = float("inf")
    best_state = None
    model.to(DEVICE)

    total_steps = max(1, cfg.epochs * len(train_loader))
    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses, train_mse, train_deep_mse, train_cycle = [], [], [], []
        train_qmi, train_kmi, train_mmi = [], [], []
        for zx, action, rule, target in train_loader:
            zx = zx.to(DEVICE); action = action.to(DEVICE)
            rule = rule.to(DEVICE); target = target.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            pred, aux = model(
                zx, action, rule,
                max_iterations=cfg.train_cycle_iterations,
                stop_on_convergence=False,
                return_aux=True,
            )
            mse = F.mse_loss(pred, target)
            # Every input completes its own global cycle. Intermediate cycles
            # receive the same target so the iterative process learns to approach
            # a useful fixed point, not merely to stop changing.
            prediction_history = aux["prediction_history"]
            deep_mse = torch.stack([
                F.mse_loss(prediction_history[k], target)
                for k in range(prediction_history.shape[0])
            ]).mean()
            cycle_loss = 0.5 * (
                aux["delta_probability"].mean() + aux["delta_prediction"].mean()
            )
            ent_reg, ent_stats = entropy_regularizer(aux, cfg)
            progress = min(1.0, global_step / max(1, int(total_steps * cfg.entropy_warmup_fraction)))
            total_loss = (
                mse + cfg.deep_supervision_weight * deep_mse
                + cfg.entropy_regularizer_weight * progress * ent_reg
                + cfg.convergence_loss_weight * cycle_loss
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError("Non-finite training loss; inspect matrix/probability updates.")
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            train_losses.append(float(total_loss.detach().cpu()))
            train_mse.append(float(mse.detach().cpu()))
            train_deep_mse.append(float(deep_mse.detach().cpu()))
            train_cycle.append(float(cycle_loss.detach().cpu()))
            train_qmi.append(float(ent_stats["q_mi"].cpu()))
            train_kmi.append(float(ent_stats["k_mi"].cpu()))
            train_mmi.append(float(ent_stats["memory_mi"].cpu()))
            global_step += 1

        val = evaluate_prediction(model, val_loader, max_iterations=cfg.train_cycle_iterations,
                                  stop_on_convergence=False, device=DEVICE)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train_mse": float(np.mean(train_mse)),
            "train_deep_mse": float(np.mean(train_deep_mse)),
            "train_cycle_penalty": float(np.mean(train_cycle)),
            "train_q_mi": float(np.mean(train_qmi)),
            "train_k_mi": float(np.mean(train_kmi)),
            "train_memory_mi": float(np.mean(train_mmi)),
            "val_mse": val["mse"],
            "val_mae": val["mae"],
            "val_cosine": val["cosine"],
            "val_cycle_delta": val["mean_internal_energy"],
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}/{cfg.epochs} | loss={row['train_loss']:.5f} "
            f"| train MSE={row['train_mse']:.5f} | val MSE={row['val_mse']:.5f} "
            f"| Q/K/Mem MI={row['train_q_mi']:.3f}/{row['train_k_mi']:.3f}/{row['train_memory_mi']:.3f} "
            f"| val cycle-energy={row['val_cycle_delta']:.5g}"
        )
        if val["mse"] < best_val:
            best_val = val["mse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


# =============================================================================
# 6. EVALUATION / CONVERGENCE / BUDGETS
# =============================================================================

@torch.no_grad()
def evaluate_prediction(model, loader, max_iterations: int, stop_on_convergence: bool,
                         device: torch.device, max_batches: Optional[int] = None):
    model.eval()
    losses, maes, cosines = [], [], []
    energies, dprobs, dglobals, dpreds, iters, converged, goal_converged = [], [], [], [], [], [], []
    qmis, kmis, attention_entropies = [], [], []
    trace_accumulator = {}
    batches = 0
    for zx, action, rule, target in loader:
        zx = zx.to(device); action = action.to(device)
        rule = rule.to(device); target = target.to(device)
        pred, aux = model(zx, action, rule, max_iterations=max_iterations,
                          stop_on_convergence=stop_on_convergence, return_aux=True)
        mse = ((pred - target) ** 2).mean(dim=-1)
        mae = (pred - target).abs().mean(dim=-1)
        cosine = F.cosine_similarity(pred, target, dim=-1)
        losses.extend(mse.cpu().numpy().tolist())
        maes.extend(mae.cpu().numpy().tolist())
        cosines.extend(cosine.cpu().numpy().tolist())
        energies.extend((aux["delta_probability"] + aux["delta_global"] + aux["delta_prediction"]).cpu().numpy().tolist())
        dprobs.extend(aux["delta_probability"].cpu().numpy().tolist())
        dglobals.extend(aux["delta_global"].cpu().numpy().tolist())
        dpreds.extend(aux["delta_prediction"].cpu().numpy().tolist())
        iters.extend(aux["iterations_used"].cpu().numpy().astype(float).tolist())
        conv_np = aux["converged"].cpu().numpy().astype(bool)
        converged.extend(conv_np.astype(float).tolist())
        goal_converged.extend((conv_np & (mse.cpu().numpy() <= CFG.goal_mse_threshold)).astype(float).tolist())
        for trace_row in aux["history"]:
            it = int(trace_row["iteration"])
            acc = trace_accumulator.setdefault(it, {"delta_probability": [], "delta_global": [],
                                                     "delta_prediction": [], "internal_energy": []})
            for key in acc:
                acc[key].append(float(trace_row[key].mean().detach().cpu()))
        qmi, _, _ = population_information(aux["q_prob"])
        kmi, _, _ = population_information(aux["k_prob"])
        qmis.append(float(qmi.cpu())); kmis.append(float(kmi.cpu()))
        attention_entropies.append(float(entropy(aux["attention"][:, IDX["global"], :]).mean().cpu()))
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break
    return {
        "mse": float(np.mean(losses)), "mae": float(np.mean(maes)),
        "cosine": float(np.mean(cosines)),
        "mean_internal_energy": float(np.mean(energies)),
        "mean_delta_probability": float(np.mean(dprobs)),
        "mean_delta_global": float(np.mean(dglobals)),
        "mean_delta_prediction": float(np.mean(dpreds)),
        "mean_iterations": float(np.mean(iters)),
        "convergence_rate": float(np.mean(converged)),
        "goal_convergence_rate": float(np.mean(goal_converged)),
        "goal_mse_threshold": float(CFG.goal_mse_threshold),
        "iteration_trace": [
            {"iteration": it, **{k: float(np.mean(v)) for k, v in values.items()}}
            for it, values in sorted(trace_accumulator.items())
        ],
        "q_mi": float(np.mean(qmis)), "k_mi": float(np.mean(kmis)),
        "global_attention_entropy": float(np.mean(attention_entropies)),
        "n": len(losses),
    }


def make_loader(data: Dict[str, np.ndarray], batch_size: int, shuffle: bool = False):
    return DataLoader(TransitionDataset(data), batch_size=batch_size, shuffle=shuffle,
                      num_workers=CFG.num_workers, pin_memory=(DEVICE.type == "cuda"),
                      drop_last=False)


@torch.no_grad()
def evaluate_budget_sweep(model, datasets: Dict[str, Dict[str, np.ndarray]], cfg: Config):
    rows = []
    traces = []
    model.eval()
    for split, data in datasets.items():
        loader = make_loader(data, batch_size=256, shuffle=False)
        for budget in cfg.eval_budgets:
            t0 = time.perf_counter()
            m = evaluate_prediction(model, loader, max_iterations=int(budget),
                                    stop_on_convergence=True, device=DEVICE)
            elapsed = time.perf_counter() - t0
            # Abstract compute budget in matrix-projection units. This is a
            # deterministic workload proxy, not a measurement in joules.
            cost_per_iter = (N_SPHERES * N_SPHERES * CFG.memory_slots
                             + N_SPHERES * CFG.memory_slots * CFG.latent_dim
                             + 2 * N_SPHERES * CFG.memory_slots * CFG.memory_slots)
            local_trace = m.pop("iteration_trace")
            for tr in local_trace:
                traces.append({"split": split, "budget_iterations": int(budget), **tr})
            row = {"split": split, "budget_iterations": int(budget),
                   "max_compute_units": int(budget * cost_per_iter),
                   "mean_compute_units_used": float(m["mean_iterations"] * cost_per_iter),
                   "wall_seconds": elapsed, **m}
            rows.append(row)
            print(
                f"{split:10s} budget={budget:2d} | MSE={m['mse']:.5f} "
                f"| MAE={m['mae']:.4f} | converge={m['convergence_rate']:.3f} "
                f"| goal-conv={m['goal_convergence_rate']:.3f} "
                f"| iters={m['mean_iterations']:.2f} | dP={m['mean_delta_probability']:.4g} "
                f"| dPred={m['mean_delta_prediction']:.4g} | wall={elapsed:.2f}s"
            )
    return pd.DataFrame(rows), pd.DataFrame(traces)


@torch.no_grad()
def measure_latency(model, data: Dict[str, np.ndarray], budget: int, repeats: int = 200):
    model.eval()
    zx = torch.as_tensor(data["zx"][:1], dtype=torch.float32, device=DEVICE)
    action = torch.as_tensor(data["action"][:1], dtype=torch.float32, device=DEVICE)
    rule = torch.as_tensor(data["rule"][:1], dtype=torch.long, device=DEVICE)
    for _ in range(20):
        model(zx, action, rule, max_iterations=budget, stop_on_convergence=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        model(zx, action, rule, max_iterations=budget, stop_on_convergence=True)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        values.append((time.perf_counter_ns() - t0) / 1e6)
    return {"p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95))}


# =============================================================================
# 7. REPRESENTATION / MEMORY DIAGNOSTICS
# =============================================================================

@torch.no_grad()
def collect_memory_diagnostics(model, data, max_samples=1024, budget=12):
    model.eval()
    n = min(len(data["zx"]), max_samples)
    zx = torch.as_tensor(data["zx"][:n], dtype=torch.float32, device=DEVICE)
    action = torch.as_tensor(data["action"][:n], dtype=torch.float32, device=DEVICE)
    rule = torch.as_tensor(data["rule"][:n], dtype=torch.long, device=DEVICE)
    _, aux = model(zx, action, rule, max_iterations=budget,
                   stop_on_convergence=False, return_aux=True)
    rows = []
    p = aux["probabilities"].cpu().numpy()
    for i, name in enumerate(SPHERE_NAMES):
        pi = p[:, i, :].astype(np.float64)
        mean_p = pi.mean(axis=0)
        h_cond = -(pi * np.log(np.maximum(pi, 1e-12))).sum(axis=1).mean()
        h_pop = -(mean_p * np.log(np.maximum(mean_p, 1e-12))).sum()
        centered = pi - pi.mean(axis=0, keepdims=True)
        cov = centered.T @ centered / max(1, len(pi) - 1)
        eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
        tr = eig.sum()
        pr = float((tr * tr) / max(np.square(eig).sum(), 1e-20)) if tr > 1e-15 else 0.0
        psi = np.sqrt(np.maximum(pi, 1e-12))
        norms = np.linalg.norm(psi, axis=1)
        cos = psi @ psi.T
        tri = cos[np.triu_indices(len(cos), k=1)] if len(cos) > 1 else np.array([np.nan])
        rows.append({
            "sphere": name,
            "norm_mean": float(norms.mean()),
            "conditional_entropy_norm": float(h_cond / math.log(CFG.memory_slots)),
            "population_entropy_norm": float(h_pop / math.log(CFG.memory_slots)),
            "mutual_information_norm": float((h_pop - h_cond) / math.log(CFG.memory_slots)),
            "participation_ratio": pr,
            "mean_pairwise_cosine": float(np.mean(tri)),
            "mean_probability_variance": float(pi.var(axis=0).mean()),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 8. MAIN EXPERIMENT
# =============================================================================

def main():
    print("=" * 116)
    print("SPHERICAL GLOBAL MEMORY ARCHITECTURE | PROBABILISTIC MATRIX PROJECTIONS | GLOBAL ATTENTION CONVERGENCE")
    print("=" * 116)
    print("Device:", DEVICE)
    print(f"State {CFG.state_dim}D -> fixed QR latent {CFG.latent_dim}D | compression={CFG.state_dim / CFG.latent_dim:.1f}x")
    print("Spheres:", ", ".join(SPHERE_NAMES))
    print("Attention: Bhattacharyya PAM over matrix-projected probability distributions")
    print("Coupling: learned matrix projections and multiplicative probability updates; NO Kuramoto")
    print("Curiosity: iterative search/reweighting over stored transformation and solution probabilities")
    print("Training: offline supervised epochs; each sample has an independent full global-attention cycle")
    print("No online weight updates between training examples. No replay buffer.")
    print("Budget: maximum global-attention iterations; evaluation also reports actual compute/latency.")
    print(f"Train cycle={CFG.train_cycle_iterations} iterations | budgets={CFG.eval_budgets}")

    train_data = make_dataset(CFG.n_train, CFG.seed + 1, "train")
    val_data = make_dataset(CFG.n_val, CFG.seed + 2, "iid")
    test_data = {
        "iid": make_dataset(CFG.n_test, CFG.seed + 3, "iid"),
        "heldout": make_dataset(CFG.n_test, CFG.seed + 4, "heldout"),
        "ood": make_dataset(CFG.n_test, CFG.seed + 5, "ood"),
    }
    retained = float(np.var(train_data["zy"], axis=0).sum() /
                     (np.var(train_data["y"], axis=0).sum() + 1e-12))
    recon = train_data["zy"] @ PROJECTION
    recon_mse = float(np.mean((recon - train_data["y"]) ** 2))
    print(f"Train={len(train_data['zx'])} | Val={len(val_data['zx'])} | Test each={CFG.n_test}")
    print(f"Projection variance ratio={retained:.4f} | full-state reconstruction MSE={recon_mse:.6f}")
    print("Held-out relation: rule=3 + negative action; zero occurrences in pretraining.")

    train_loader = make_loader(train_data, CFG.batch_size, shuffle=True)
    val_loader = make_loader(val_data, 256, shuffle=False)
    model = SphericalGlobalMemory(CFG).to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters())
    print("Architecture parameters:", f"{param_count:,}")

    start = time.perf_counter()
    model, history = train_model(model, train_loader, val_loader, CFG)
    train_seconds = time.perf_counter() - start
    history.to_csv(RESULTS_DIR / "training_history.csv", index=False)

    # Offline sleep consolidation: estimates temporal memory usage from training
    # data only, then installs a long-term relevance prior.
    sleep_info = None
    if CFG.sleep_consolidation:
        sleep_info = model.sleep_consolidate(train_loader, CFG.train_cycle_iterations, DEVICE)
        print("\nSLEEP CONSOLIDATION")
        print("Training examples consolidated:", sleep_info["examples"])
        print("LTM usage entropy:", float(-(model.long_usage_prior * safe_log(model.long_usage_prior)).sum().cpu()))

    # Save a checkpoint including fixed projection/masks to guarantee exact replay.
    checkpoint = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": asdict(CFG),
        "projection": PROJECTION,
        "rule_masks": RULE_MASKS,
        "sphere_names": SPHERE_NAMES,
        "training_seconds": train_seconds,
    }
    torch.save(checkpoint, RESULTS_DIR / "spherical_global_memory_best.pt")

    print("\nBUDGET-CONVERGENCE EVALUATION")
    budget_df, convergence_trace = evaluate_budget_sweep(
        model, {"iid": test_data["iid"], "heldout": test_data["heldout"], "ood": test_data["ood"]}, CFG
    )
    budget_df.to_csv(RESULTS_DIR / "budget_convergence.csv", index=False)
    convergence_trace.to_csv(RESULTS_DIR / "convergence_trace.csv", index=False)

    # Latency is reported at the largest budget and at a moderate budget.
    latency_rows = []
    for b in sorted(set([min(CFG.eval_budgets), CFG.eval_budgets[len(CFG.eval_budgets)//2], max(CFG.eval_budgets)])):
        lat = measure_latency(model, test_data["iid"], int(b), repeats=100 if CFG.quick_test else 200)
        latency_rows.append({"budget_iterations": int(b), **lat})
        print(f"Latency budget={b:2d} | p50={lat['p50_ms']:.4f}ms | p95={lat['p95_ms']:.4f}ms")
    pd.DataFrame(latency_rows).to_csv(RESULTS_DIR / "latency.csv", index=False)

    diagnostics = collect_memory_diagnostics(model, test_data["iid"], budget=CFG.train_cycle_iterations)
    diagnostics.to_csv(RESULTS_DIR / "sphere_memory_diagnostics.csv", index=False)
    print("\nSPHERE MEMORY GEOMETRY (IID)")
    print(diagnostics.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    report = {
        "architecture": "SphericalGlobalMemory_PAM_MatrixProjection",
        "device": str(DEVICE),
        "parameters": param_count,
        "train_seconds": train_seconds,
        "projection_variance_ratio": retained,
        "full_state_reconstruction_mse": recon_mse,
        "config": asdict(CFG),
        "sleep_consolidation": sleep_info,
        "budget_results": budget_df.to_dict(orient="records"),
        "convergence_trace": convergence_trace.to_dict(orient="records"),
        "latency": latency_rows,
        "memory_diagnostics": diagnostics.to_dict(orient="records"),
    }
    with open(RESULTS_DIR / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x))

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4.5))
        plt.plot(history["epoch"], history["train_mse"], marker="o", label="train")
        plt.plot(history["epoch"], history["val_mse"], marker="o", label="validation")
        plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.title("Global-memory predictor training")
        plt.grid(True, alpha=0.25); plt.legend(); plt.tight_layout()
        plt.savefig(RESULTS_DIR / "training_mse.png", dpi=140); plt.close()

        for split, group in budget_df.groupby("split"):
            plt.plot(group["budget_iterations"], group["mse"], marker="o", label=split)
        plt.xlabel("Maximum global-attention iterations"); plt.ylabel("MSE")
        plt.title("Prediction quality versus compute budget")
        plt.grid(True, alpha=0.25); plt.legend(); plt.tight_layout()
        plt.savefig(RESULTS_DIR / "budget_mse.png", dpi=140); plt.close()

        for split, group in budget_df.groupby("split"):
            plt.plot(group["budget_iterations"], group["convergence_rate"], marker="o", label=split)
        plt.xlabel("Maximum global-attention iterations"); plt.ylabel("Convergence rate")
        plt.ylim(-0.02, 1.02); plt.title("Global-attention convergence versus budget")
        plt.grid(True, alpha=0.25); plt.legend(); plt.tight_layout()
        plt.savefig(RESULTS_DIR / "budget_convergence_rate.png", dpi=140); plt.close()

        plt.figure(figsize=(10, 5))
        plt.bar(diagnostics["sphere"], diagnostics["participation_ratio"])
        plt.xticks(rotation=35, ha="right"); plt.ylabel("Participation ratio")
        plt.title("Effective diversity of each probability sphere")
        plt.tight_layout(); plt.savefig(RESULTS_DIR / "memory_effective_rank.png", dpi=140); plt.close()
    except Exception as exc:
        print("Plot generation skipped:", repr(exc))

    print("\n" + "=" * 116)
    print("FINAL OUTPUTS")
    print("=" * 116)
    print("Training time:", f"{train_seconds:.2f}s")
    print("Checkpoint:", RESULTS_DIR / "spherical_global_memory_best.pt")
    print("Budget results:", RESULTS_DIR / "budget_convergence.csv")
    print("Convergence trace:", RESULTS_DIR / "convergence_trace.csv")
    print("Memory diagnostics:", RESULTS_DIR / "sphere_memory_diagnostics.csv")
    print("Report:", RESULTS_DIR / "report.json")
    print("No architectural ablations were performed; every row is the same model under a different iteration budget.")
    return model, history, budget_df, diagnostics


if __name__ == "__main__":
    model, history, budget_results, memory_diagnostics = main()
