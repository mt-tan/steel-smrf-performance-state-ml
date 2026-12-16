"""Invalid inputs: no stale results.

When an input is empty, not a number, NaN, infinite, or zero or negative where that is physically meaningless (bay width,
story heights, line loads, counts), the previous prediction must disappear: the result is None, every cell of the tables
and every plot shows no value, the Export CSV button is disabled and the export writes nothing; the message names the
field. After the input is corrected the prediction is back (button enabled, results equal to those of a fresh start).
Inputs outside the ranges of the database but physically valid are still predicted (range warning).
Export CSV reads the fields again before it writes (a value typed without Return or leaving the field is used; an invalid one
writes no file and opens no dialog); the message for zero or negative values gives the range of the database.
Run: python tests/test_input_validation.py
"""
import csv
import math
import os
import tempfile

from _common import GUI_DIR  # noqa: F401  (puts the GUI folder on the path)

BAD = [  # (field, text, expected part of the problem)
    ('L_bay', '', 'enter a value'), ('h1', '   ', 'enter a value'), ('h_typ', '', 'enter a value'),
    ('G_line', '', 'enter a value'), ('Q_line', '', 'enter a value'),
    ('L_bay', 'abc', 'not a number'), ('h1', '5,5', 'not a number'), ('G_line', '1.2.3', 'not a number'),
    ('Q_line', '5 kN', 'not a number'),
    ('L_bay', 'nan', 'finite'), ('h1', 'NaN', 'finite'), ('h_typ', 'inf', 'finite'), ('G_line', '-inf', 'finite'),
    ('Q_line', 'infinity', 'finite'), ('L_bay', '1e999', 'finite'),
    ('L_bay', '0', 'greater than zero'), ('h1', '0.0', 'greater than zero'), ('h_typ', '-3.2', 'greater than zero'),
    ('G_line', '0', 'greater than zero'), ('Q_line', '-1', 'greater than zero'), ('L_bay', '-0.0', 'greater than zero'),
    ('n_story', '', 'enter a value'), ('n_story', 'x', 'whole number'), ('n_story', '0', 'at least 1'),
    ('n_bay', '-2', 'at least 1'), ('n_bay', '2.5', 'whole number'),
    ('grade', '', 'select'), ('soil', 'ZZ', 'select'), ('col_profile', 'IPE999', 'select'),
    ('beam_profile', '', 'select'),
]


def test_parse_frame_input_cases():
    from core.frame import FIELD_LABELS, InputError, parse_frame_input
    from _common import default_frame
    d = default_frame().as_dict()
    ok = parse_frame_input({k: str(v) for k, v in d.items()})
    assert ok == default_frame()
    for field, text, part in BAD:
        vals = {k: str(v) for k, v in d.items()}
        vals[field] = text
        try:
            parse_frame_input(vals)
        except InputError as exc:
            assert exc.field == field and exc.label == FIELD_LABELS[field] and part in exc.problem, (field, text, exc)
            assert isinstance(exc, ValueError) and FIELD_LABELS[field] in str(exc)
        else:
            raise AssertionError(f'accepted: {field}={text!r}')
    # physically valid values outside the database ranges are accepted
    vals = {k: str(v) for k, v in d.items()}
    vals.update(L_bay='7.5', G_line='0.1', n_story='12', h_typ='1e-3')
    f = parse_frame_input(vals)
    assert f.L_bay == 7.5 and f.n_story == 12 and f.h_typ == 1e-3
    return dict(rejected_cases=len(BAD), accepted_out_of_range=True)


def _app():
    from _common import invisible_app
    return invisible_app()


def _refresh(app):
    app.update_all()
    app.update_idletasks()
    app.update()


def _cleared(app, field):
    from ui import theme as T
    assert app.result is None and app.screen_rows is None
    assert app.btn_export.cget('state') == 'disabled'
    for h in ('DD-2', 'DD-1'):
        assert app.state_cells[h].cget('text') == T.NO_VALUE, app.state_cells[h].cget('text')
    assert all(c.cget('text') == T.NO_VALUE for c in app.cells.values())
    assert all(c.cget('text') == T.NO_VALUE for c in app.der_labels.values())
    assert all(c.cget('text') == T.NO_VALUE for c in app.screen_labels) and app.domain_label.cget('text') == T.NO_VALUE
    assert app.range_label.cget('text') == 'No valid prediction.'
    text = app.warning_text()
    assert text.startswith('No valid prediction.') and app.invalid in text, text
    assert 'Invalid input' in app.status.cget('text')
    assert app.curve_lines == {} and app.target_markers == {} and not app.ax.get_lines() and not app.fig.legends
    assert not any(ax.patches for ax in app.ax_p)                      # no probability bars
    if field in app.entries:
        assert app.entries[field].cget('border_color') == T.FAIL
    assert app.export_rows() == []
    path = os.path.join(tempfile.mkdtemp(), 'x.csv')
    assert app.export_csv(path) is False and not os.path.exists(path)


def test_invalid_input_clears_results():
    """Valid prediction, then each kind of invalid input: results cleared, export disabled and silent; then the corrected
    input predicts again and equals the first prediction."""
    from tkinter import filedialog
    from ui import theme as T
    app = _app()
    try:
        first = {k: c.cget('text') for k, c in app.cells.items()}
        first_state = {h: app.state_cells[h].cget('text') for h in ('DD-2', 'DD-1')}
        assert app.result is not None and app.btn_export.cget('state') == 'normal'
        assert all(c.cget('text') != T.NO_VALUE for c in app.cells.values())
        opened = []
        orig = filedialog.asksaveasfilename
        filedialog.asksaveasfilename = lambda *a, **k: opened.append(1) or ''
        try:
            seen = set()
            for field, text, part in BAD:
                old = app.vars[field].get()
                app.vars[field].set(text)
                _refresh(app)
                _cleared(app, field)
                label = {'L_bay': 'bay width', 'n_story': 'number of stories', 'grade': 'steel grade'}.get(field)
                if label:
                    assert label in app.warning_text().lower() + app.status.cget('text').lower()
                app.export_dialog()                                    # nothing to export: no dialog, no file
                assert not opened and 'No valid prediction' in app.status.cget('text')
                seen.add(field)
                app.vars[field].set(old)                               # corrected input: predicts again
                _refresh(app)
                assert app.result is not None and app.btn_export.cget('state') == 'normal'
                assert {k: c.cget('text') for k, c in app.cells.items()} == first
                assert {h: app.state_cells[h].cget('text') for h in ('DD-2', 'DD-1')} == first_state
                assert app.status.cget('text') == '' and len(app.export_rows()) > 100
                assert all(e.cget('border_color') != T.FAIL for e in app.entries.values())
                assert app.ax.get_lines() and any(ax.patches for ax in app.ax_p)
        finally:
            filedialog.asksaveasfilename = orig
        # two invalid fields: the first one in the order of the window is named; fixing it names the next
        app.vars['h1'].set('abc')
        app.vars['Q_line'].set('-4')
        _refresh(app)
        assert 'first-story height' in app.warning_text().lower()
        app.vars['h1'].set('4.0')
        _refresh(app)
        assert app.result is None and 'live line load' in app.warning_text().lower()
        app.vars['Q_line'].set('3.0')
        _refresh(app)
        assert app.result is not None
        return dict(invalid_cases=len(BAD), fields=len(seen), result_cleared=True, export_disabled=True,
                    recovery_equals_first_prediction=True)
    finally:
        app.destroy()


def test_invalid_input_after_new_prediction_and_export():
    """A prediction of another frame, a CSV export, then an invalid input: the export no longer writes the old results;
    a physically valid input outside the database ranges is still predicted, with the range warning."""
    from ui import theme as T
    app = _app()
    try:
        app.vars['n_story'].set('6')
        _refresh(app)
        v6 = app.cells[('Vmax', 'DD-2')].cget('text')
        path = os.path.join(tempfile.mkdtemp(), 'ok.csv')
        assert app.export_csv(path) is True and os.path.getsize(path) > 1000
        app.vars['G_line'].set('')
        _refresh(app)
        assert app.result is None and app.cells[('Vmax', 'DD-2')].cget('text') == T.NO_VALUE
        gone = os.path.join(tempfile.mkdtemp(), 'stale.csv')
        assert app.export_csv(gone) is False and not os.path.exists(gone)
        app.load_default()
        app.vars['n_story'].set('6')
        _refresh(app)
        assert app.cells[('Vmax', 'DD-2')].cget('text') == v6 and app.btn_export.cget('state') == 'normal'
        app.vars['L_bay'].set('7.5')                                   # outside Table 2, physically valid
        _refresh(app)
        assert app.result is not None and 'outside the ranges of Table 2' in app.warning_text()
        app.vars['L_bay'].set('1e300')                                 # absurd but positive and finite: never a stale result
        _refresh(app)
        assert (app.result is None) == (app.btn_export.cget('state') == 'disabled')
        if app.result is None:
            assert all(c.cget('text') == T.NO_VALUE for c in app.cells.values())
            outcome = 'no valid prediction (non-finite output)'
        else:
            assert all(math.isfinite(x) for h in ('DD-2', 'DD-1') for x in app.result.values[h].values())
            outcome = 'predicted'
        return dict(export_after_invalid_writes_nothing=True, out_of_range_predicted=True, huge_value=outcome)
    finally:
        app.destroy()


def _csv_rows(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.reader(fh))


def _patched_dialog(path=''):
    """Replace filedialog.asksaveasfilename; returns (calls list, restore function)."""
    from tkinter import filedialog
    calls, orig = [], filedialog.asksaveasfilename
    filedialog.asksaveasfilename = lambda *a, **k: calls.append(1) or path
    return calls, lambda: setattr(filedialog, 'asksaveasfilename', orig)


def test_export_uses_current_fields():
    """Fields changed by setting the variables only (no Return, no FocusOut, no Predict): (c) unchanged inputs give the
    same CSV rows as before; (a) a valid other value gives the CSV of the fresh prediction of that value, not the old one;
    (b) an invalid value writes no file, opens no dialog, clears the results and disables Export CSV. export_csv (called
    from a program) re-evaluates the fields too."""
    from ui import theme as T
    app = _app()
    try:
        tmp = tempfile.mkdtemp()
        # (c) no change: same rows through the dialog and through export_csv
        base = os.path.join(tmp, 'base.csv')
        assert app.export_csv(base) is True
        base_rows = _csv_rows(base)
        c_path = os.path.join(tmp, 'c.csv')
        calls, restore = _patched_dialog(c_path)
        try:
            app.export_dialog()
        finally:
            restore()
        assert len(calls) == 1 and _csv_rows(c_path) == base_rows and len(base_rows) > 100
        old_vmax = app.cells[('Vmax', 'DD-2')].cget('text')
        old_n = app.vars['n_story'].get()
        # (a) another valid value, not confirmed by any event
        app.vars['n_story'].set('6' if old_n != '6' else '5')
        a_path = os.path.join(tmp, 'a.csv')
        calls, restore = _patched_dialog(a_path)
        try:
            app.export_dialog()
        finally:
            restore()
        assert len(calls) == 1 and os.path.exists(a_path)
        a_rows = _csv_rows(a_path)
        assert a_rows != base_rows
        assert ['input', 'n_story', '', app.vars['n_story'].get(), '', ''] in a_rows
        assert ['input', 'n_story', '', old_n, '', ''] not in a_rows
        # equal to a fresh prediction of the same input (new app instance, input set before the first prediction)
        fresh_app = _app()
        try:
            fresh_app.vars['n_story'].set(app.vars['n_story'].get())
            fresh_app.update_all()
            fresh = os.path.join(tmp, 'fresh.csv')
            assert fresh_app.export_csv(fresh) is True
            assert _csv_rows(fresh) == a_rows
        finally:
            fresh_app.destroy()
        assert app.cells[('Vmax', 'DD-2')].cget('text') != old_vmax          # the new prediction is also on the screen
        # export_csv from a program with a changed field: the file belongs to the field, not to the old result
        app.vars['G_line'].set('11.5')
        p2 = os.path.join(tmp, 'p2.csv')
        assert app.export_csv(p2) is True
        assert ['input', 'G_line', '', '11.5', '', ''] in _csv_rows(p2)
        # (b) invalid values
        app.load_default()
        for field, text in (('L_bay', ''), ('h1', 'abc'), ('G_line', '0'), ('Q_line', '-1'), ('h_typ', 'nan')):
            old = app.vars[field].get()
            assert app.result is not None and app.btn_export.cget('state') == 'normal'
            app.vars[field].set(text)
            path = os.path.join(tmp, f'b_{field}.csv')
            calls, restore = _patched_dialog(path)
            try:
                app.export_dialog()
            finally:
                restore()
            assert not calls and not os.path.exists(path), (field, text)
            assert 'No valid prediction to export' in app.status.cget('text')
            _refresh(app)
            _cleared(app, field)
            assert app.export_csv(path) is False and not os.path.exists(path)
            app.vars[field].set(old)
            _refresh(app)
        return dict(unchanged_rows_equal=True, changed_value_matches_fresh_prediction=True,
                    invalid_no_dialog_no_file=True, rows=len(base_rows))
    finally:
        app.destroy()


def test_zero_negative_message_gives_database_range():
    """Zero or negative bay width, story heights and line loads: the message says that the value must be greater than zero
    for this application and gives the database range from realized_ranges of gui_spec.json; no crash; the window stays and
    the results are cleared. Physically valid values outside the range (Q = 1) are still predicted, with the range warning."""
    from core.frame import InputError, parse_frame_input, spec
    from _common import default_frame
    units = {'L_bay': 'm', 'h1': 'm', 'h_typ': 'm', 'G_line': 'kN/m', 'Q_line': 'kN/m'}
    expected = {'L_bay': (4, 7), 'h1': (3.5, 4.5), 'h_typ': (3, 4), 'G_line': (8, 25), 'Q_line': (2, 8)}
    base = {k: str(v) for k, v in default_frame().as_dict().items()}
    msgs = {}
    for k, u in units.items():
        lo, hi = spec()['realized_ranges'][k][:2]
        assert (float(f'{lo:.3g}'), float(f'{hi:.3g}')) == expected[k], (k, lo, hi)
        want = f'must be greater than zero for this application (database range {lo:.3g} to {hi:.3g} {u})'
        for text in ('0', '-1', '-0.0', '-3.2'):
            vals = dict(base)
            vals[k] = text
            try:
                parse_frame_input(vals)
            except InputError as exc:
                assert exc.field == k and exc.problem == want, (k, text, exc.problem)
            else:
                raise AssertionError(f'accepted: {k}={text!r}')
        msgs[k] = want
    assert msgs['Q_line'] == 'must be greater than zero for this application (database range 2 to 8 kN/m)'
    assert msgs['h1'] == 'must be greater than zero for this application (database range 3.5 to 4.5 m)'
    app = _app()
    try:
        for text in ('0', '-1'):
            app.vars['Q_line'].set(text)
            _refresh(app)
            _cleared(app, 'Q_line')
            assert msgs['Q_line'] in app.warning_text() and app.winfo_exists()
        app.vars['Q_line'].set('1')                                    # valid but outside the database range
        _refresh(app)
        assert app.result is not None and app.btn_export.cget('state') == 'normal'
        assert 'outside the ranges of Table 2' in app.warning_text()
        return dict(messages=msgs, q_equals_1_predicted=True)
    finally:
        app.destroy()


if __name__ == '__main__':
    for fn in (test_parse_frame_input_cases, test_invalid_input_clears_results,
               test_invalid_input_after_new_prediction_and_export, test_export_uses_current_fields,
               test_zero_negative_message_gives_database_range):
        print(fn.__name__, fn())
