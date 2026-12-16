"""Validity checks of the GUI.

- every frame of the dataset (103,593 with the dataset, the frames of the fixture without it; data source:
  tests/_common.py) passes every closed-form screen of the GUI, and the Table 9.3 levels agree with the ductility system
  of the frame (high-ductility frames: both members high);
- every frame is inside the realized ranges (no range warning);
- a range warning is raised for each continuous input pushed outside the ranges of Table 2 and for a derived input
  (H_tot), and a failing screen is reported for frames built to violate it.
Run: python tests/test_validity.py
"""
from dataclasses import replace

from _common import N_FRAMES, SOURCE, default_frame as _default, frame_of, frames


def test_dataset_passes_screens():
    from core.screens import screens
    f = frames()
    fails, mism = {}, 0
    for _, r in f.iterrows():
        rows = screens(frame_of(r))
        for s in rows:
            if not s['passed']:
                fails[s['key']] = fails.get(s['key'], 0) + 1
        if r['duct_system'] == 'high' and not (rows[0]['value'] == 'high' and rows[1]['value'] == 'high'):
            mism += 1
    assert (SOURCE == 'fixture' or len(f) == N_FRAMES) and not fails and mism == 0, (fails, mism)
    return dict(source=SOURCE, frames=len(f), failures=0, high_ductility_frames_with_a_limited_member=mism)


def test_dataset_inside_ranges():
    from core.frame import spec
    from core.screens import range_check
    f = frames()
    n_out = sum(1 for _, r in f.iterrows() for c in range_check(frame_of(r), spec()['realized_ranges'])
                if not c['inside'])
    assert n_out == 0, n_out
    return dict(source=SOURCE, frames=len(f), outside=0)


def test_range_warnings_trigger():
    from core.frame import spec
    from core.screens import range_check
    rr = spec()['realized_ranges']
    base = _default()
    assert all(c['inside'] for c in range_check(base, rr))
    cases = {'L_bay': [3.9, 7.1], 'h1': [3.4, 4.6], 'h_typ': [2.9, 4.1], 'G_line': [7.9, 25.1], 'Q_line': [1.9, 8.1]}
    flagged = {}
    for k, vals in cases.items():
        for v in vals:
            res = {c['key']: c['inside'] for c in range_check(replace(base, **{k: v}), rr)}
            assert res[k] is False, (k, v)
            flagged[f'{k}={v}'] = True
    tall = replace(base, n_story=8, h1=4.5, h_typ=4.0)
    res = {c['key']: c['inside'] for c in range_check(tall, rr)}
    assert res['Htot'] is False
    flagged['Htot (7 x 4.0 m + 4.5 m)'] = True
    return dict(cases=len(flagged))


def test_screen_failures_reported():
    from core.frame import CATALOGUE, GRADES
    from core.screens import ductility_level, screens
    base = _default()
    bad = {'height': replace(base, n_story=8, h1=4.5, h_typ=4.0),
           'axial': replace(base, n_story=8, G_line=25.0, Q_line=8.0, L_bay=7.0, col_profile='HE100A'),
           'gravity_pc': replace(base, n_story=8, G_line=25.0, Q_line=8.0, L_bay=7.0, col_profile='HE100A'),
           'beam_gravity': replace(base, G_line=25.0, Q_line=8.0, L_bay=7.0, beam_profile='IPE120'),
           'clear': replace(base, h_typ=0.6, beam_profile='IPE500')}
    for key, fr in bad.items():
        st = {s['key']: s['passed'] for s in screens(fr)}
        assert st[key] is False, (key, st)
    # a catalogue profile outside Table 9.3 (level none), if the catalogue holds one, is reported as a failure
    none = [(n, g) for n, p in CATALOGUE.items() if p['family'] in ('HEA', 'HEB') for g in GRADES
            if ductility_level(p, g, 0.0)['level'] == 'none']
    if none:
        n, g = none[0]
        st = {s['key']: s['passed'] for s in screens(replace(base, col_profile=n, grade=g))}
        assert st['duct_column'] is False
    return dict(cases=len(bad), column_profile_outside_table_9_3=(none[0] if none else None))


if __name__ == '__main__':
    for fn in (test_dataset_passes_screens, test_dataset_inside_ranges, test_range_warnings_trigger,
               test_screen_failures_reported):
        print(fn.__name__, fn())
