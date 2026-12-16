"""Derived inputs of the GUI against the dataset (every frame with the dataset, the frames of the fixture without it;
data source: tests/_common.py).

- seismic mass M of the GUI (pure-Python copy of the generator's nodal masses, no leaning column) against M_building,
  total height and width against Htot and B_tot, and the eight section dimensions from the catalogue against the dataset
  columns: equal;
- seismic weight W of the ratio r_W: the GUI value equals the classification notebook's formula on the dataset columns;
- spectral parameters: the GUI values of S_DS and S_D1 for the soil class and hazard level equal the dataset values of
  every fixture test row (all ten soil-hazard combinations);
- input vectors: S_DS and S_D1 stand at the places of the soil and hazard codes of the classifier input, S_DS last in the
  capacity input, and the joint-domain vector keeps the soil code (it is not the first 20 classifier inputs).
Run: python tests/test_frame.py
"""
import numpy as np

from _common import N_FRAMES, SOURCE, fixture_rows, frame_of, frames, notebook_W

DIMS = ['d_col', 'bf_col', 'tf_col', 'tw_col', 'd_beam', 'bf_beam', 'tf_beam', 'tw_beam']


def test_derived_inputs():
    from core.frame import seismic_mass, section_dims, total_height, total_width
    f = frames()
    fr = [frame_of(r) for _, r in f.iterrows()]
    M = np.array([seismic_mass(x) for x in fr])
    H = np.array([total_height(x) for x in fr])
    B = np.array([total_width(x) for x in fr])
    D = np.array([[section_dims(x)[k] for k in DIMS] for x in fr])
    assert SOURCE == 'fixture' or len(f) == N_FRAMES
    n_m = int((M != f['M_building'].values).sum())
    n_h = int((H != f['Htot'].values).sum())
    n_b = int((B != f['B_tot'].values).sum())
    n_d = int((D != f[DIMS].values.astype(float)).sum())
    assert n_m == 0 and n_h == 0 and n_b == 0 and n_d == 0, (n_m, n_h, n_b, n_d)
    return dict(source=SOURCE, frames=len(f), unequal_M=n_m, unequal_Htot=n_h, unequal_Btot=n_b, unequal_dimensions=n_d)


def test_seismic_weight():
    from core.frame import seismic_weight
    f = frames()
    W = np.array([seismic_weight(frame_of(r)) for _, r in f.iterrows()])
    ref = notebook_W(f)
    assert np.array_equal(W, ref), float(np.max(np.abs(W / ref - 1)))
    return dict(source=SOURCE, frames=len(f), identical=True)


def test_spectral_values():
    from core.frame import spectral
    r = fixture_rows()
    sp = np.array([spectral(frame_of(q), q['hazard_level']) for _, q in r.iterrows()])
    assert np.array_equal(sp[:, 0], r['SDS'].values.astype(float)) and np.array_equal(sp[:, 1], r['SD1'].values.astype(float))
    combos = r.groupby(['soil', 'hazard_level']).size()
    assert len(combos) == 10, combos
    return dict(rows=len(r), soil_hazard_combinations=len(combos))


def test_input_vectors():
    from core.frame import (CAPACITY_ORDER, DOMAIN_ORDER, CLASSIFIER_ORDER, SOIL_ORD, capacity_vector, domain_vector,
                            classifier_vector, spectral)
    r = fixture_rows()
    n = 0
    for _, q in r.iterrows():
        f, h = frame_of(q), q['hazard_level']
        xk, xc, xd = classifier_vector(f, h), capacity_vector(f, h), domain_vector(f)
        SDS, SD1 = spectral(f, h)
        assert xk[CLASSIFIER_ORDER.index('SDS')] == SDS and xk[CLASSIFIER_ORDER.index('SD1')] == SD1 and xc[-1] == SDS
        assert xd[DOMAIN_ORDER.index('soil_ord')] == SOIL_ORD[f.soil] == q['soil_ord']
        assert xd != xk[:20]
        same = [k for k in DOMAIN_ORDER if k in CLASSIFIER_ORDER]
        assert all(xd[DOMAIN_ORDER.index(k)] == xk[CLASSIFIER_ORDER.index(k)] for k in same)
        assert all(xc[CAPACITY_ORDER.index(k)] == xk[CLASSIFIER_ORDER.index(k)] for k in CAPACITY_ORDER)
        n += 1
    return dict(rows=n)


if __name__ == '__main__':
    for fn in (test_derived_inputs, test_seismic_weight, test_spectral_values, test_input_vectors):
        print(fn.__name__, fn())
