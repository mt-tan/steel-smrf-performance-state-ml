"""Joint-domain check of the GUI (core/domain.py, assets/domain_reference.npz, unchanged from release v1.0).

- the distance computed by the GUI from the frame inputs reproduces the stored nearest-training-frame distance of the
  test frames (500 test frames drawn with seed 42 with the dataset; the test frames of the fixture without it; the GUI
  recomputes the derived inputs from the raw inputs); the vector of the distance carries the soil class code, not S_DS;
- a training frame of the database lies at distance zero;
- the default example passes, and a frame whose inputs are each inside the ranges of Table 2 but whose combination
  is not in the database (the default frame with an HE500A column and an IPE500 beam) fails the check.
Run: python tests/test_domain.py
"""
from dataclasses import replace

import numpy as np

from _common import SOURCE, default_frame, frame_of, frames


def _npz():
    from core.frame import ASSETS
    return np.load(ASSETS / 'domain_reference.npz')


def test_test_frame_distances():
    from core.domain import check
    z = _npz()
    ids, d_ref = z['test_model_id'].astype(int), z['d_test'].astype(float)
    f = frames().set_index('model_id')
    have = np.flatnonzero(np.isin(ids, f.index.values))
    pick = np.random.default_rng(42).choice(have, min(500, len(have)), replace=False)
    diff = [abs(check(frame_of(f.loc[int(ids[i])]))['distance'] - d_ref[i]) for i in pick]
    assert max(diff) < 1e-4, max(diff)
    return dict(source=SOURCE, frames=len(pick), max_abs_difference=float(max(diff)))


def test_training_frame_at_zero():
    from core.domain import check
    f = frames()
    mid = set(_npz()['test_model_id'].tolist())
    tr = f[~f['model_id'].isin(mid)]
    tr = tr.sample(min(200, len(tr)), random_state=42)
    d = [check(frame_of(r))['distance'] for _, r in tr.iterrows()]
    assert len(d) >= 100 and max(d) < 1e-3, (len(d), max(d))
    return dict(source=SOURCE, frames=len(d), max_distance=float(max(d)))


def test_default_inside_and_odd_combination_outside():
    from core.domain import check
    from core.frame import spec
    from core.screens import range_check
    ok = check(default_frame())
    odd = replace(default_frame(), col_profile='HE500A', beam_profile='IPE500')
    out = check(odd)
    inside_ranges = all(r['inside'] for r in range_check(odd, spec()['realized_ranges']))
    assert ok['inside'] and not out['inside'] and inside_ranges, (ok, out, inside_ranges)
    return dict(default=round(ok['distance'], 3), odd_combination=round(out['distance'], 3), limit=round(ok['limit'], 3),
                odd_inside_table2_ranges=inside_ranges)


if __name__ == '__main__':
    for t in (test_test_frame_distances, test_training_frame_at_zero, test_default_inside_and_odd_combination_outside):
        print(t.__name__, t())
