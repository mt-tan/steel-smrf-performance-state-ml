"""Predictor of the GUI in plain numpy (no scikit-learn at run time): the single-stage classifier and the capacity
module of the paper.

Classifier: 21 inputs (the 19 design variables, the steel grade code, S_DS and S_D1 of the soil class and hazard
level; no demand ratio, no first stage). The class probabilities are the mean of the softmax outputs of five networks
that differ only in their random initialization (random_state 42, 1, 2, 3, 4), divided by their sum; the predicted
state is the state of the largest probability (IO, LS, CP, C).

Capacity module: 20 inputs (the 19 design variables and the steel grade code without the soil and hazard codes, plus
S_DS). For each of the seven quantities V_y, delta_y, V_max, delta_max, delta_u, T_1 and c there are 25 networks
(5 random initializations x 5 cross-validation folds); the output of every network is brought back to physical units
(V = exp(z) - 1 for V_y and V_max; delta = exp(z) H_tot for the displacements; c = exp(z); T_1 unchanged) and the 25
values are averaged in the stored order.

Target displacement: delta_t = c S_de(T_1), S_de = S_ae(T_1) g (T_1 / 2 pi)^2 (TBEC 2018 Eq. 2.2, T_L = 6 s,
g = 9.80665 m/s2), with T_1 bounded below by 1e-9. The base shear at the target displacement V(delta_t) is read from
the curve (0, 0)-(delta_y, V_y)-(delta_max, V_max)-(delta_u, 0.8 V_max), continued beyond delta_u with the same slope
and not below zero (core/curve.py, trilinear_shear).

Flags (definitions of the paper):
- beyond-peak estimate: delta_t > delta_max; the beyond-peak warning is shown when the estimate is beyond peak and the
  predicted state is not C;
- low confidence: the largest class probability is below the screening threshold of the classifier (the 5th percentile
  of the largest probability in the internal validation of the classifier).

The arrays in assets/models/classifier_capacity_weights.npz are the fitted StandardScaler and MLP of every network
(exported from the trained models of the study; provenance in assets/models/model_metadata.json). The forward pass repeats
scikit-learn's operations in the same order (x - mean, / scale, then per layer x @ W + b with the hidden activation in
place, identity output for the capacity networks, softmax output for the classifier).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .curve import trilinear_shear
from .frame import (CAPACITY_ORDER, HAZARDS, CLASSIFIER_ORDER, FrameInput, capacity_vector, derived, classifier_vector,
                    seismic_weight, spectral)

MODEL_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'models'
WEIGHTS_FILE = 'classifier_capacity_weights.npz'
CAP_TARGETS = ['Vy', 'dy', 'Vmax', 'dmax', 'du', 'T1', 'c']
TARGETS = ['Vy', 'dy', 'Vmax', 'dmax', 'du', 'T1', 'dt', 'V_at_dt']          # rows of the results table
RATIOS = ['theta_t', 'DCR_delta', 'mu_d', 'V_at_dt_over_Vmax', 'Vy_over_W_Sa']
STATES = ['IO', 'LS', 'CP', 'C']
TL_SPECTRUM = 6.0        # s, long-period transition of the design spectrum
G_SDE = 9.80665          # m/s2, spectral displacement
EPS = 1e-9


def sae_g(T, SDS, SD1, TL=TL_SPECTRUM):
    """Horizontal elastic design spectrum [g] (TBEC 2018 Eq. 2.2)."""
    TB = SD1 / SDS
    TA = 0.2 * TB
    T = max(float(T), 1e-6)
    if T <= TA:
        return SDS * (0.4 + 0.6 * T / TA)
    if T <= TB:
        return SDS
    if T <= TL:
        return SD1 / T
    return SD1 * TL / (T * T)


def sa_vector(T, SDS, SD1):
    return np.array([sae_g(t, s, s1) for t, s, s1 in zip(T, SDS, SD1)])


def sde_vector(T, SDS, SD1, g=G_SDE):
    """Elastic spectral displacement [m] at the periods T."""
    T = np.asarray(T, float)
    return sa_vector(T, SDS, SD1) * g * (T / (2 * np.pi)) ** 2


def demand_ratios(cap: dict, dt, V_at_dt, H, W, SDS, SD1) -> dict:
    """The five demand ratios from the capacity module and the spectral demand (information only; not inputs of the
    classifier)."""
    Vy = np.maximum(cap['Vy'], EPS)
    Vmax = np.maximum(cap['Vmax'], EPS)
    Vat = np.asarray(V_at_dt, float)
    dy = np.maximum(cap['dy'], EPS)
    dt = np.maximum(dt, EPS)
    du = np.maximum(cap['du'], EPS)
    Sa = sa_vector(np.maximum(cap['T1'], EPS), SDS, SD1)
    H = np.maximum(H, EPS)
    return {'theta_t': dt / H, 'DCR_delta': dt / du, 'mu_d': dt / dy, 'V_at_dt_over_Vmax': Vat / Vmax,
            'Vy_over_W_Sa': Vy / (np.maximum(W, EPS) * np.maximum(Sa, EPS))}


def _forward(L: dict, X: np.ndarray) -> np.ndarray:
    a = np.array(X, dtype=np.float64, copy=True)
    a -= L['mean']
    a /= L['scale']
    n = len(L['W'])
    for i in range(n):
        a = a @ L['W'][i]
        a += L['b'][i]
        if i != n - 1:
            if L['act'] == 'tanh':
                np.tanh(a, out=a)
            elif L['act'] == 'relu':
                np.maximum(a, 0, out=a)
            else:
                raise ValueError(L['act'])
    if L['out'] == 'softmax':
        tmp = a - a.max(axis=1)[:, np.newaxis]
        np.exp(tmp, out=a)
        a /= a.sum(axis=1)[:, np.newaxis]
        return a
    return a.ravel()


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / 'model_metadata.json').read_text(encoding='utf-8'))
        cl, cp = self.meta['classifier'], self.meta['capacity']
        assert cl['input_order'] == CLASSIFIER_ORDER, 'input order of the classifier differs from the GUI'
        assert cp['input_order'] == CAPACITY_ORDER, 'input order of the capacity module differs from the GUI'
        assert cl['states'] == STATES and cp['targets'] == CAP_TARGETS
        arr = np.load(model_dir / WEIGHTS_FILE)
        self.clf_seeds = list(cl['seeds'])
        self.clf = [self._layers(arr, f'clf__s{s}', cl['n_layers'], cl['activation'], 'softmax') for s in self.clf_seeds]
        self.transform = {t: cp['transforms'][t] for t in CAP_TARGETS}
        self.cap_members = {t: cp['members'][t] for t in CAP_TARGETS}         # [[seed, fold], ...] in stored order
        self.cap = {t: [self._layers(arr, f'cap__{t}__m{i}', cp['layout'][t]['n_layers'], cp['layout'][t]['activation'],
                                     'identity') for i in range(len(self.cap_members[t]))] for t in CAP_TARGETS}
        self.threshold = float(self.meta['low_confidence']['threshold'])
        chk = self.meta.get('export_check', {}).get('interface_vs_reference', {})
        bad = sum(int(q.get('rows_outside_tolerance', q.get('rows_different', 0)) or 0)
                  for q in chk.get('quantities', {}).values())
        self.gate = (f"release check: {int(chk['rows']):,} test analyses compared, "
                     f"{'no row' if bad == 0 else str(bad) + ' rows'} outside tolerance"
                     if chk.get('rows') else 'release check not recorded')

    @staticmethod
    def _layers(arr, pre, n, act, out):
        return dict(mean=arr[f'{pre}__mean'], scale=arr[f'{pre}__scale'],
                    W=[arr[f'{pre}__W{k}'] for k in range(n)], b=[arr[f'{pre}__b{k}'] for k in range(n)],
                    act=act, out=out)

    def _inverse(self, t: str, z: np.ndarray, H: np.ndarray) -> np.ndarray:
        tt = self.transform[t]
        if tt == 'log1p':
            return np.expm1(z)
        if tt == 'lognormH':
            return np.exp(z) * H
        if tt == 'log':
            return np.exp(z)
        if tt == 'raw':
            return z
        raise ValueError(tt)

    def classify(self, Xk: np.ndarray) -> tuple:
        """(probabilities normalized to sum 1, index of the predicted state) for rows of the 21 classifier inputs."""
        Xk = np.asarray(Xk, dtype=np.float64)
        pr = np.mean([_forward(L, Xk) for L in self.clf], axis=0)
        pr = pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-12)
        return pr, np.argmax(pr, axis=1)

    def capacity(self, Xc: np.ndarray) -> dict:
        """target -> mean of the 25 networks in physical units, for rows of the 20 capacity inputs."""
        Xc = np.asarray(Xc, dtype=np.float64)
        H = Xc[:, CAPACITY_ORDER.index('Htot')]
        return {t: np.mean([self._inverse(t, _forward(L, Xc), H) for L in self.cap[t]], axis=0) for t in CAP_TARGETS}

    def predict_rows(self, Xk: np.ndarray, Xc: np.ndarray, W, SDS, SD1) -> dict:
        """Full prediction for rows of the classifier inputs Xk and the capacity inputs Xc with the seismic weight W [kN]
        (demand ratio r_W only) and the spectral parameters of each row."""
        SDS, SD1 = np.asarray(SDS, float), np.asarray(SD1, float)
        prob, cls = self.classify(Xk)
        cap = self.capacity(Xc)
        T1 = np.maximum(cap['T1'], 1e-9)
        dt = cap['c'] * sde_vector(T1, SDS, SD1)
        V = trilinear_shear(dt, cap['dy'], cap['Vy'], cap['dmax'], cap['Vmax'], cap['du'])
        H = np.asarray(Xc, float)[:, CAPACITY_ORDER.index('Htot')]
        rat = demand_ratios(cap, dt, V, H, np.asarray(W, float), SDS, SD1)
        beyond = dt > cap['dmax']
        return dict(prob=prob, cls=cls, cap=cap, dt=dt, V_at_dt=V, ratios=rat, beyond_peak=beyond,
                    beyond_peak_warning=beyond & (cls != STATES.index('C')),
                    low_confidence=prob.max(axis=1) < self.threshold)


@dataclass
class FramePrediction:
    frame: FrameInput
    derived: dict
    values: dict = field(default_factory=dict)      # hazard -> quantity -> value (capacity module, dt, V_at_dt)
    ratios: dict = field(default_factory=dict)      # hazard -> ratio -> value (information only)
    prob: dict = field(default_factory=dict)        # hazard -> state -> probability
    state: dict = field(default_factory=dict)       # hazard -> predicted state
    beyond_peak: dict = field(default_factory=dict)          # hazard -> dt > dmax
    beyond_peak_warning: dict = field(default_factory=dict)  # hazard -> beyond peak and state not C
    low_confidence: dict = field(default_factory=dict)       # hazard -> largest probability below the threshold
    extra: dict = field(default_factory=dict)       # W, S_DS, S_D1, S_a(T1), c per hazard
    warnings: list = field(default_factory=list)


BEYOND_PEAK_MSG = ('Beyond-peak case: the estimated target displacement exceeds the displacement at maximum base shear. '
                   'The pushover-based state is not reliable in this range; a nonlinear time-history analysis is '
                   'required.')
LOW_CONFIDENCE_MSG = ('Low-confidence prediction: the highest class probability is below the screening threshold. '
                      'Verification by nonlinear analysis is recommended.')
VY_ABOVE_VMAX_MSG = 'the predicted yield base shear exceeds the predicted peak base shear.'


def predict_frame(model: Predictor, f: FrameInput) -> FramePrediction:
    """Both hazard levels of one frame (the hazard level is not an input of the GUI; it enters through S_DS and S_D1)."""
    der = derived(f)
    Xk = np.array([classifier_vector(f, h, der) for h in HAZARDS])
    Xc = np.array([capacity_vector(f, h, der) for h in HAZARDS])
    W = np.array([seismic_weight(f)] * len(HAZARDS))
    sp = [spectral(f, h) for h in HAZARDS]
    SDS, SD1 = np.array([s[0] for s in sp]), np.array([s[1] for s in sp])
    r = model.predict_rows(Xk, Xc, W, SDS, SD1)
    out = FramePrediction(frame=f, derived=der)
    for i, h in enumerate(HAZARDS):
        v = {t: float(r['cap'][t][i]) for t in CAP_TARGETS if t != 'c'}
        v['dt'], v['V_at_dt'] = float(r['dt'][i]), float(r['V_at_dt'][i])
        out.values[h] = v
        out.ratios[h] = {k: float(r['ratios'][k][i]) for k in RATIOS}
        out.prob[h] = {s: float(r['prob'][i, j]) for j, s in enumerate(STATES)}
        out.state[h] = STATES[int(r['cls'][i])]
        out.beyond_peak[h] = bool(r['beyond_peak'][i])
        out.beyond_peak_warning[h] = bool(r['beyond_peak_warning'][i])
        out.low_confidence[h] = bool(r['low_confidence'][i])
        out.extra[h] = dict(W=float(W[i]), SDS=float(SDS[i]), SD1=float(SD1[i]), c=float(r['cap']['c'][i]),
                            Sa_T1=float(sae_g(max(v['T1'], EPS), SDS[i], SD1[i])),
                            Sde_T1=float(sde_vector([max(v['T1'], 1e-9)], [SDS[i]], [SD1[i]])[0]),
                            max_probability=float(r['prob'][i].max()))
        if out.beyond_peak_warning[h]:
            out.warnings.append(f'{h}: {BEYOND_PEAK_MSG}')
        if out.low_confidence[h]:
            out.warnings.append(f'{h}: {LOW_CONFIDENCE_MSG}')
        if v['Vy'] > v['Vmax']:
            out.warnings.append(f'{h}: {VY_ABOVE_VMAX_MSG}')
    return out
