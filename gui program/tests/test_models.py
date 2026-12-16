"""Model loading: the numpy arrays and the metadata of the classifier and the capacity module (assets/models/).

- 5 classifier networks and 7 x 25 capacity networks load; every layer shape follows the recorded layout;
- the input orders are those of the GUI (classifier: S_DS in place of the soil code, S_D1 in place of the hazard code;
  capacity module: no soil or hazard code, S_DS last); the states are IO, LS, CP, C;
- the SHA-256 of the weight file equals the value recorded by the export, the sources are the fixed models of the paper
  (SHA-256 recorded), the export check found identical member outputs, and the comparison of the interface output with the reference of the paper (export_check) has no difference.
Run: python tests/test_models.py
"""
import hashlib

from _common import CAP_TARGETS, GUI_DIR, STATES  # noqa: F401  (puts the GUI folder on the path)

CLASSIFIER_SHA = '504c371a3464a9352d26a0834bdecfd7069b2e29a1626bebbfcc8716186182b1'
CAP_SHA = '0d16556c722ad87dce457d18cf6202f99d90dc080d1e753156ef50b9c8362ef6'


def test_model_loading():
    from core.frame import CAPACITY_ORDER, CLASSIFIER_ORDER
    from core.predictor import WEIGHTS_FILE, Predictor
    m = Predictor()
    meta = m.meta
    assert CLASSIFIER_ORDER[11] == 'SDS' and CLASSIFIER_ORDER[20] == 'SD1' and 'soil_ord' not in CLASSIFIER_ORDER + CAPACITY_ORDER
    assert CAPACITY_ORDER[-1] == 'SDS' and len(CLASSIFIER_ORDER) == 21 and len(CAPACITY_ORDER) == 20
    cl = meta['classifier']
    sizes = [len(CLASSIFIER_ORDER)] + cl['hidden_layer_sizes'] + [len(STATES)]
    assert m.clf_seeds == [42, 1, 2, 3, 4] and cl['states'] == STATES
    for L in m.clf:
        assert [w.shape for w in L['W']] == list(zip(sizes[:-1], sizes[1:])) and L['act'] == cl['activation']
    n = len(m.clf)
    for t in CAP_TARGETS:
        lay = meta['capacity']['layout'][t]
        sizes = [len(CAPACITY_ORDER)] + lay['hidden_layer_sizes'] + [1]
        assert len(m.cap[t]) == 25 and sorted(map(tuple, m.cap_members[t])) == [(s, k) for s in (1, 2, 3, 4, 42)
                                                                                for k in range(5)]
        for L in m.cap[t]:
            assert [w.shape for w in L['W']] == list(zip(sizes[:-1], sizes[1:])), t
            assert L['mean'].shape == (len(CAPACITY_ORDER),) and L['act'] == lay['activation']
            n += 1
    npz = GUI_DIR / 'assets' / 'models' / WEIGHTS_FILE
    assert hashlib.sha256(npz.read_bytes()).hexdigest() == meta['files'][WEIGHTS_FILE]
    assert meta['sources']['classifier_models.pkl']['sha256'] == CLASSIFIER_SHA
    assert meta['sources']['capacity_module.pkl']['sha256'] == CAP_SHA
    assert meta['export_check']['identical_member_outputs'] and meta['export_check']['rows'] == 62152
    ic = meta['export_check']['interface_vs_reference']
    assert ic['failed'] == [] and ic['rows'] == 62152, ic['failed']
    assert m.threshold == 0.8161165681458271
    return dict(networks=n, classifier_layout=cl['hidden_layer_sizes'],
                capacity_layouts={t: meta['capacity']['layout'][t]['hidden_layer_sizes'] for t in CAP_TARGETS},
                transforms=m.transform, interface_vs_reference_failed=ic['failed'])


if __name__ == '__main__':
    print(test_model_loading())
