"""Headless start-up of the GUI: the window is built withdrawn (never shown) and frames are predicted.

- start-up: the state cells, the eight quantities and the five ratios of both hazard levels equal the predictor output,
  the default example (a test frame of the database) is predicted as its database labels without any warning, and a
  changed input updates the results;
- curve: its vertices for the default example equal the predictions; a target displacement beyond the ultimate
  displacement is a marker only (V(delta_t) read from the continued curve) and its warning appears; points out of
  physical order give their warning;
- warnings, on frames of the fixture: the beyond-peak warning, the low-confidence flag (also in the probability plot)
  and the yield base shear above the peak base shear; inputs outside the ranges of Table 2 and a failing screen;
- row level: the warnings of delta_t > delta_u and V_y > V_max appear on exactly the fixture rows where the paper's
  predictions have them;
- help window: it opens and states the label definition and the scope;
- CSV export: every prediction, probability, state and flag round-trips.
Run: python tests/test_gui_headless.py
"""
import csv
import os
import tempfile

from _common import CAP_TARGETS, GUI_DIR, STATES, fixture_rows  # noqa: F401  (puts the GUI folder on the path)


def _app():
    from app import App
    app = App(hidden=True)
    app.update_idletasks()
    app.update()
    return app


def _refresh(app):
    app.update_all()
    app.update_idletasks()
    app.update()


def _load(app, row):
    """Type the frame of a fixture row into the input fields (floats as their repr, so the values are exact)."""
    for k in ('n_story', 'n_bay'):
        app.vars[k].set(str(int(row[k])))
    for k in ('L_bay', 'h1', 'h_typ', 'G_line', 'Q_line'):
        app.vars[k].set(repr(float(row[k])))
    for k in ('grade', 'soil', 'col_profile', 'beam_profile'):
        app.vars[k].set(str(row[k]))
    _refresh(app)


def _shift(app, fn):
    """Replace the capacity output of the running app by fn(result dict), then recompute delta_t and V(delta_t) as the
    predictor does."""
    from core.curve import trilinear_shear
    orig = app.model.predict_rows

    def shifted(Xk, Xc, W, SDS, SD1):
        r = orig(Xk, Xc, W, SDS, SD1)
        r['cap'] = {t: a.copy() for t, a in r['cap'].items()}
        r['dt'] = r['dt'].copy()
        fn(r)
        c = r['cap']
        r['V_at_dt'] = trilinear_shear(r['dt'], c['dy'], c['Vy'], c['dmax'], c['Vmax'], c['du'])
        return r
    app.model.predict_rows = shifted
    _refresh(app)


def test_headless_startup():
    from core.frame import spec
    from core.predictor import RATIOS, TARGETS, predict_frame
    from ui import theme as T
    app = _app()
    try:
        res = predict_frame(app.model, app.frame_input())
        for h in ('DD-2', 'DD-1'):
            assert app.state_cells[h].cget('text').split(' ')[0] == res.state[h]
            for t in TARGETS:
                assert app.cells[(t, h)].cget('text') == T.fmt(t, res.values[h][t]), (t, h)
            for k in RATIOS:
                assert app.cells[(k, h)].cget('text') == T.fmt(k, res.ratios[h][k]), (k, h)
            assert abs(sum(res.prob[h].values()) - 1.0) < 1e-12
        d = spec()['default']
        assert res.state == d['labels'], (res.state, d['labels'])
        assert app.warning_text() == 'No warning for this frame.', app.warning_text()
        assert not any(app.state_cells[h].cget('text').endswith(T.FLAG_MARK) for h in ('DD-2', 'DD-1'))
        r_ = app.fig_p.canvas.get_renderer()
        for ax in app.ax_p:                                   # the probability titles stay in the figure
            bb = ax.title.get_window_extent(r_)
            assert bb.x0 >= 0 and bb.x1 <= app.fig_p.bbox.width, (ax.get_title(loc='left'), bb.bounds)
        before = app.cells[('Vmax', 'DD-2')].cget('text')
        app.vars['n_story'].set('6')
        _refresh(app)
        assert app.cells[('Vmax', 'DD-2')].cget('text') != before
        app.load_default()
        assert app.cells[('Vmax', 'DD-2')].cget('text') == before
        return dict(default_frame=d['frame_id'], states=res.state,
                    probabilities={h: {s: round(p, 4) for s, p in res.prob[h].items()} for h in res.prob},
                    beyond_peak_warning=res.beyond_peak_warning, low_confidence=res.low_confidence,
                    cells=len(app.cells) + len(app.state_cells))
    finally:
        app.destroy()


def test_curve_default_example():
    import numpy as np
    from core.predictor import predict_frame
    app = _app()
    try:
        res = predict_frame(app.model, app.frame_input())
        n = {}
        for h in ('DD-2', 'DD-1'):
            v = res.values[h]
            assert 0.0 < v['dy'] < v['dmax'] < v['du'] and 0.0 < v['dt'] <= v['du'], v
            got = [(float(x), float(y)) for x, y in app.curve_lines[h].get_xydata()]
            xs = [p[0] for p in got]
            assert all(a < b for a, b in zip(xs, xs[1:])), xs
            exp = sorted([(0.0, 0.0), (v['dy'] * 1000, v['Vy']), (v['dmax'] * 1000, v['Vmax']),
                          (v['du'] * 1000, 0.8 * v['Vmax']), (v['dt'] * 1000, v['V_at_dt'])])
            assert got == exp, (h, got, exp)
            tm = app.target_markers[h].get_xydata()[0]
            assert (float(tm[0]), float(tm[1])) == (v['dt'] * 1000, v['V_at_dt'])
            n[h] = len(got)
        ax, fig = app.ax, app.fig
        r = fig.canvas.get_renderer()
        tb, mb = ax.get_tightbbox(r), app.marker_legend.get_window_extent(r)
        assert mb.x0 >= tb.x1 - 1 and mb.x1 <= fig.bbox.width and mb.y0 >= 0 and mb.y1 <= fig.bbox.height, \
            (mb.bounds, tb.bounds)
        pts = ax.transData.transform(np.vstack([ln.get_xydata() for ln in ax.get_lines()]))
        box = app.curve_legend.get_window_extent(r).padded(0.5 * 15 * fig.dpi / 72.0)
        under = (pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1) & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1)
        assert not under.any(), pts[under]
        return dict(vertices=n, marker_legend_right_of_axes=True, points_clear_of_curve_legend=True)
    finally:
        app.destroy()


def test_curve_target_beyond_ultimate():
    from core.curve import NOT_IN_ORDER, TARGET_BEYOND_ULTIMATE, trilinear_shear
    from ui import theme as T
    app = _app()
    try:
        def beyond(r):                          # DD-2 row: target displacement 1.25 times delta_u
            r['dt'][0] = 1.25 * r['cap']['du'][0]
        _shift(app, beyond)
        v = app.result.values['DD-2']
        assert v['dt'] > v['du']
        xs = [float(x) for x in app.curve_lines['DD-2'].get_xydata()[:, 0]]
        assert len(xs) == 4 and v['dt'] * 1000 not in xs and max(xs) == v['du'] * 1000, xs
        V = float(trilinear_shear(v['dt'], v['dy'], v['Vy'], v['dmax'], v['Vmax'], v['du']))
        assert abs(V - (v['Vmax'] - 0.2 * v['Vmax'] * (v['dt'] - v['dmax']) / (v['du'] - v['dmax']))) < 1e-9 * v['Vmax']
        tm = app.target_markers['DD-2'].get_xydata()[0]
        assert (float(tm[0]), float(tm[1])) == (v['dt'] * 1000, v['V_at_dt']) and v['V_at_dt'] == V
        assert app.cells[('V_at_dt', 'DD-2')].cget('text') == T.fmt('V_at_dt', V)
        assert len(app.curve_lines['DD-1'].get_xydata()) == 5
        text = app.warning_text()
        assert f'DD-2: {TARGET_BEYOND_ULTIMATE}.' in text and f'DD-1: {TARGET_BEYOND_ULTIMATE}' not in text, text
        del app.model.predict_rows              # back to the class method

        def disorder(r):                        # DD-1 row: yield displacement beyond the peak displacement
            r['cap']['dy'][1] = 1.1 * r['cap']['dmax'][1]
        _shift(app, disorder)
        text2 = app.warning_text()
        assert f'DD-1: {NOT_IN_ORDER}.' in text2, text2
        return dict(dd2_vertices=len(xs), V_at_dt_beyond_ultimate=round(V, 3),
                    warnings=[f'DD-2: {TARGET_BEYOND_ULTIMATE}.', f'DD-1: {NOT_IN_ORDER}.'])
    finally:
        app.destroy()


def test_warnings_fixture_frames():
    from core.predictor import BEYOND_PEAK_MSG, LOW_CONFIDENCE_MSG, VY_ABOVE_VMAX_MSG
    from ui import theme as T
    recs = fixture_rows()
    app = _app()
    out = {}
    try:
        cases = {'beyond-peak warning': (recs['exp_beyond_peak_warning'] & ~recs['exp_low_confidence'], BEYOND_PEAK_MSG),
                 'low confidence': (recs['exp_low_confidence'] & ~recs['exp_beyond_peak_warning'], LOW_CONFIDENCE_MSG),
                 'yield above peak': (recs['exp_Vy'] > recs['exp_Vmax'], VY_ABOVE_VMAX_MSG)}
        for name, (mask, msg) in cases.items():
            row = recs[mask].iloc[0]
            h, other = row['hazard_level'], ('DD-1' if row['hazard_level'] == 'DD-2' else 'DD-2')
            _load(app, row)
            text = app.warning_text()
            assert f'{h}: {msg}' in text, (name, text)
            assert app.result.state[h] == row['exp_state']
            if name != 'yield above peak':
                assert app.state_cells[h].cget('text').endswith(T.FLAG_MARK)
                flagged_other = app.result.beyond_peak_warning[other] or app.result.low_confidence[other]
                assert app.state_cells[other].cget('text').endswith(T.FLAG_MARK) == flagged_other
            if name == 'low confidence':
                ax = app.ax_p[['DD-2', 'DD-1'].index(h)]
                assert ax.get_title(loc='left') == f"{h}: {row['exp_state']} (low confidence)", ax.get_title(loc='left')
                r_ = app.fig_p.canvas.get_renderer()
                assert ax.title.get_window_extent(r_).x1 <= app.fig_p.bbox.width        # the title stays in the figure
            out[name] = dict(model_id=int(row['model_id']), hazard=h)
        app.load_default()
        app.vars['L_bay'].set('7.5')
        _refresh(app)
        text = app.warning_text()
        assert 'outside the ranges of Table 2' in text and 'Lbay' in text, text
        assert 'Outside the Table 2 ranges' in app.range_label.cget('text')
        app.load_default()
        app.vars['col_profile'].set('HE100A')
        app.vars['G_line'].set('25.00')
        app.vars['Q_line'].set('8.00')
        _refresh(app)
        text = app.warning_text()
        assert 'A screen of the database fails' in text, text
        assert any(lab.cget('text') == 'fail' for lab in app.screen_labels)
        out.update(range_warning=True, screen_warning=True)
        return out
    finally:
        app.destroy()


def test_order_warnings_row_level():
    """The warnings 'target displacement beyond the predicted ultimate displacement' and 'yield base shear above the peak
    base shear' of the GUI's own warning list appear on exactly the fixture rows where the predictions of the paper have
    delta_t > delta_u and V_y > V_max (no more, no fewer; also on the rows whose state is not C)."""
    from types import SimpleNamespace
    from _common import frame_of
    from app import App
    from core.curve import TARGET_BEYOND_ULTIMATE
    from core.domain import nearest_distance
    from core.frame import spec
    from core.predictor import VY_ABOVE_VMAX_MSG, Predictor, predict_frame
    from core.screens import range_check, screens
    recs = fixture_rows()
    P, rr = Predictor(), spec()['realized_ranges']
    warn = {}
    for _, q in recs.drop_duplicates('frame_id').iterrows():
        f = frame_of(q)
        res = predict_frame(P, f)
        ns = SimpleNamespace(screen_rows=screens(f), range_rows=range_check(f, rr, res.derived),
                             domain=nearest_distance(f, res.derived))
        warn[q['frame_id']] = App.warnings(ns, res)

    def shown(row, msg):
        return any(w.startswith(f"{row['hazard_level']}: ") and msg in w for w in warn[row['frame_id']])
    got_u = {int(r['model_id']) for _, r in recs.iterrows() if shown(r, TARGET_BEYOND_ULTIMATE)}
    got_vy = {int(r['model_id']) for _, r in recs.iterrows() if shown(r, VY_ABOVE_VMAX_MSG)}
    exp_u = set(recs.loc[recs['exp_dt'] > recs['exp_du'], 'model_id'].astype(int))
    exp_vy = set(recs.loc[recs['exp_Vy'] > recs['exp_Vmax'], 'model_id'].astype(int))
    nonc = set(recs.loc[recs['exp_state'] != 'C', 'model_id'].astype(int))
    assert got_u == exp_u and got_vy == exp_vy, (exp_u ^ got_u, exp_vy ^ got_vy)
    assert len(exp_vy) == 1 and len(exp_u & nonc) > 0
    return dict(rows=len(recs), target_beyond_ultimate_rows=len(exp_u), of_which_state_not_C=len(exp_u & nonc),
                yield_above_peak_rows=len(exp_vy), identical_rows=True)


def test_help_window():
    """The help window opens with the label definition and the scope, and README.md carries the same sentences."""
    from core.help import LABEL_DEFINITION, SCOPE
    app = _app()
    try:
        win = app.show_help()
        app.update_idletasks()
        app.update()
        box = [w for w in win.winfo_children()][0]
        text = box.get('1.0', 'end')
        assert LABEL_DEFINITION in text and SCOPE in text and 'differs from that of the first submission' in text
        assert 'Help' in app.note_label.cget('text')
        win.destroy()
        readme = ' '.join((GUI_DIR / 'README.md').read_text(encoding='utf-8').split())
        assert LABEL_DEFINITION in readme, 'label sentences of README.md and the help text differ'
        assert SCOPE.removeprefix('Scope: ')[1:] in readme, 'scope sentences of README.md and the help text differ'
        return dict(characters=len(text), label_definition=True, scope=True, readme_same_sentences=True)
    finally:
        app.destroy()


def test_csv_export():
    from core.predictor import RATIOS
    app = _app()
    try:
        res = app.result
        path = os.path.join(tempfile.mkdtemp(), 'export.csv')
        app.export_csv(path)
        rows = list(csv.reader(open(path, encoding='utf-8')))
        cap = {(r[1], r[2]): float(r[3]) for r in rows if r[0] == 'capacity module'}
        tg = {(r[1], r[2]): float(r[3]) for r in rows if r[0] == 'target'}
        rt = {(r[1], r[2]): float(r[3]) for r in rows if r[0] == 'demand ratio'}
        pr = {(r[1], r[2]): float(r[3]) for r in rows if r[0] == 'class probability'}
        st = {r[2]: r[1] for r in rows if r[0] == 'predicted state'}
        fl = {(r[1], r[2]): r[3] == 'True' for r in rows if r[0] == 'flag'}
        assert len(cap) == 14 and len(tg) == 4 and len(rt) == 10 and len(pr) == 8 and len(fl) == 6
        for h in ('DD-2', 'DD-1'):
            v = res.values[h]
            assert all(cap[(t, h)] == (res.extra[h]['c'] if t == 'c' else v[t]) for t in CAP_TARGETS)
            assert tg[('dt', h)] == v['dt'] and tg[('V_at_dt', h)] == v['V_at_dt']
            assert all(rt[(k, h)] == res.ratios[h][k] for k in RATIOS)
            assert all(pr[(s, h)] == res.prob[h][s] for s in STATES)
            assert st[h] == res.state[h]
            assert fl[('beyond-peak estimate', h)] == res.beyond_peak[h]
            assert fl[('beyond-peak warning', h)] == res.beyond_peak_warning[h]
            assert fl[('low confidence', h)] == res.low_confidence[h]
        scr = [r for r in rows if r[0] == 'screen']
        assert len(scr) == 9 and sum(r[3] == 'pass' for r in scr) == 7 and sum(r[3] == 'not checked' for r in scr) == 2
        assert any(r[0] == 'note' and 'Annex 5C limits' in r[1] for r in rows)
        return dict(csv_rows=len(rows), capacity=len(cap), target=len(tg), ratios=len(rt), probabilities=len(pr),
                    flags=len(fl), screens=len(scr))
    finally:
        app.destroy()


if __name__ == '__main__':
    for fn in (test_headless_startup, test_curve_default_example, test_curve_target_beyond_ultimate,
               test_warnings_fixture_frames, test_order_warnings_row_level, test_help_window, test_csv_export):
        print(fn.__name__, fn())
