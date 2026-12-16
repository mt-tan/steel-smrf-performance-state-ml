"""Prediction path of the GUI against the test predictions of the paper (fixture: 500 test rows of 250 frames;
all 62,152 test analyses are covered by the export check in model_metadata.json).

1. Data-column path: the numpy predictor on the dataset inputs reproduces the four class probabilities to an absolute
   difference below 1e-12, the seven capacity quantities and delta_t to a relative difference below 1e-12, and the
   predicted state, the beyond-peak estimate, the beyond-peak warning and the low-confidence flag on every row;
2. the full GUI path (predict_frame) from the raw frame inputs (H_tot, B_tot, M, the section dimensions, S_DS and S_D1
   computed by the GUI): the same tolerances and identical states and flags;
3. the curve reading of V(delta_t): linear branches through the predicted points, the same slope beyond delta_u, not
   below zero;
4. the numpy forward pass against the fitted scikit-learn pipelines (only where the pickles are available; skipped in
   the package);
5. the command-line option `python app.py --self-test out.json` (no window) against the same test predictions.
Run: python tests/test_prediction.py
"""
import numpy as np

from _common import (CAP_TARGETS, GUI_DIR, EXP_BOOL, MODEL_CODE, MODELS, OLD_INPUTS, SKIP_SKLEARN, STATES, Skip, fixture_rows,
                     frame_of, notebook_W, rel)

TOL = 1e-12
FLAGS = {'exp_beyond_peak': 'beyond_peak', 'exp_beyond_peak_warning': 'beyond_peak_warning',
         'exp_low_confidence': 'low_confidence'}


def _inputs(recs):
    from core.frame import CAPACITY_ORDER, CLASSIFIER_ORDER
    X = {c: recs[c].values.astype(float) for c in OLD_INPUTS if c != 'hazard_ord'}
    X['SDS'], X['SD1'] = recs['SDS'].values.astype(float), recs['SD1'].values.astype(float)
    return np.column_stack([X[c] for c in CLASSIFIER_ORDER]), np.column_stack([X[c] for c in CAPACITY_ORDER])


def _check(prob, cls, cap, dt, flags, recs):
    d = {f'P_{s}': float(np.max(np.abs(prob[:, j] - recs[f'exp_P_{s}'].values))) for j, s in enumerate(STATES)}
    dc = {t: rel(cap[t], recs[f'exp_{t}']) for t in CAP_TARGETS}
    dc['dt'] = rel(dt, recs['exp_dt'])
    same = int(np.sum(np.array(STATES)[cls] == recs['exp_state'].values))
    fl = {k: int(np.sum(flags[v] == recs[k].values)) for k, v in FLAGS.items()}
    assert max(d.values()) < TOL and max(dc.values()) < TOL, (d, dc)
    assert same == len(recs) and all(v == len(recs) for v in fl.values()), (same, fl)
    return max(d.values()), max(dc.values()), same, fl


def test_data_columns_fixture():
    from core.predictor import Predictor
    recs = fixture_rows()
    Xk, Xc = _inputs(recs)
    r = Predictor().predict_rows(Xk, Xc, notebook_W(recs), recs['SDS'].values, recs['SD1'].values)
    mp, mc, same, fl = _check(r['prob'], r['cls'], r['cap'], r['dt'], r, recs)
    return dict(rows=len(recs), max_abs_diff_probability=mp, max_rel_diff_capacity=mc, identical_states=same,
                identical_flags=fl, flagged={k: int(recs[k].sum()) for k in EXP_BOOL})


def test_raw_path_fixture():
    from core.frame import CAPACITY_ORDER, CLASSIFIER_ORDER, capacity_vector, classifier_vector
    from core.predictor import Predictor, predict_frame
    recs = fixture_rows()
    P = Predictor()
    res = {}
    for _, q in recs.drop_duplicates('frame_id').iterrows():
        res[q['frame_id']] = predict_frame(P, frame_of(q))
    rows = [(res[f], h) for f, h in zip(recs['frame_id'], recs['hazard_level'])]
    prob = np.array([[p.prob[h][s] for s in STATES] for p, h in rows])
    cls = np.array([STATES.index(p.state[h]) for p, h in rows])
    cap = {t: np.array([p.extra[h]['c'] if t == 'c' else p.values[h][t] for p, h in rows]) for t in CAP_TARGETS}
    dt = np.array([p.values[h]['dt'] for p, h in rows])
    flags = {v: np.array([getattr(p, v)[h] for p, h in rows]) for v in FLAGS.values()}
    Xk, Xc = _inputs(recs)
    Xk_g = np.array([classifier_vector(p.frame, h, p.derived) for p, h in rows])
    Xc_g = np.array([capacity_vector(p.frame, h, p.derived) for p, h in rows])
    in_rel = max(rel(Xk_g, Xk), rel(Xc_g, Xc))
    assert in_rel == 0.0, in_rel
    mp, mc, same, fl = _check(prob, cls, cap, dt, flags, recs)
    assert len(CLASSIFIER_ORDER) == Xk.shape[1] and len(CAPACITY_ORDER) == Xc.shape[1]
    return dict(frames=len(res), rows=len(recs), max_rel_input_diff=in_rel, max_abs_diff_probability=mp,
                max_rel_diff_capacity=mc, identical_states=same, identical_flags=fl)


def test_curve_reading():
    from core.curve import trilinear_shear
    dy, Vy, dmax, Vmax, du = 0.10, 300.0, 0.30, 360.0, 0.50
    cases = {0.05: 150.0, 0.10: 300.0, 0.20: 330.0, 0.30: 360.0, 0.40: 324.0, 0.50: 288.0, 0.60: 252.0, 2.0: 0.0}
    got = {d: float(trilinear_shear(d, dy, Vy, dmax, Vmax, du)) for d in cases}
    assert all(abs(got[d] - v) < 1e-9 for d, v in cases.items()), got
    recs = fixture_rows()
    from core.predictor import Predictor
    Xk, Xc = _inputs(recs)
    r = Predictor().predict_rows(Xk, Xc, notebook_W(recs), recs['SDS'].values, recs['SD1'].values)
    c = r['cap']
    on = r['dt'] <= c['du']
    # beyond delta_u: the slope of the last segment, floored at zero
    slope = -0.2 * c['Vmax'] / (c['du'] - c['dmax'])
    exp = np.maximum(c['Vmax'] + slope * (r['dt'] - c['dmax']), 0.0)
    far = r['dt'] > c['dmax']
    assert np.allclose(r['V_at_dt'][far], exp[far], rtol=1e-12, atol=1e-9)
    return dict(cases=len(cases), rows=len(recs), beyond_ultimate_rows=int((~on).sum()),
                beyond_peak_rows=int(far.sum()))


def test_sklearn_identical():
    if MODELS is None or MODEL_CODE is None:
        raise Skip(SKIP_SKLEARN)
    import pickle
    import sys
    sys.path.insert(0, str(MODEL_CODE))
    from core.predictor import Predictor, _forward
    recs = fixture_rows()
    Xk, Xc = _inputs(recs)
    P = Predictor()
    with open(MODELS / 'classifier_models.pkl', 'rb') as fh:
        clf = pickle.load(fh)['fin']
    with open(MODELS / 'capacity_module.pkl', 'rb') as fh:
        CM = pickle.load(fh)
    n = 0
    for L, m in zip(P.clf, clf.members):
        assert np.array_equal(_forward(L, Xk), m.predict_proba(Xk))
        n += 1
    for t in CAP_TARGETS:
        for L, m in zip(P.cap[t], CM['models'][t]):
            assert np.array_equal(_forward(L, Xc), m.predict(Xc)), t
            n += 1
    return dict(rows=len(recs), networks_compared=n, identical=True)


def test_self_test_option():
    """python app.py --self-test out.json (no window) gives the test predictions of the fixture for every frame."""
    import json
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    recs = fixture_rows()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'self_test.json'
        subprocess.run([sys.executable, str(GUI_DIR / 'app.py'), '--self-test', str(out)], check=True, timeout=300)
        got = json.loads(out.read_text(encoding='utf-8'))
    assert got['states'] == STATES
    worst = 0.0
    for _, q in recs.iterrows():
        g = got['frames'][str(q['frame_id'])][q['hazard_level']]
        assert g['state'] == q['exp_state'], (q['frame_id'], q['hazard_level'])
        worst = max(worst, max(abs(g['prob'][j] - q[f'exp_P_{s}']) for j, s in enumerate(STATES)))
    assert worst < TOL, worst
    return dict(frames=len(got['frames']), rows=len(recs), max_abs_diff_probability=worst)


if __name__ == '__main__':
    for fn in (test_data_columns_fixture, test_raw_path_fixture, test_curve_reading, test_sklearn_identical,
               test_self_test_option):
        try:
            print(fn.__name__, fn())
        except Skip as e:
            print(fn.__name__, 'SKIP', e)
