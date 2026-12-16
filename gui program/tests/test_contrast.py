"""Contrast of every text and background pair of the window (WCAG 2.1 contrast ratio from the colour values).

The colours are read from the live widgets (customtkinter labels, buttons, menus, entries, text boxes: text colour and
the fill colour found up the widget tree) and from the text objects of both matplotlib figures (tick labels, axis labels,
titles, legends, bar values), in the light appearance. Normal text needs 4.5:1; the graphical objects (state bars, hazard
curves) need 3:1 against the white plot background. The disabled state of a button is exempt (WCAG).
Run: python tests/test_contrast.py
"""
from _common import GUI_DIR, invisible_app  # noqa: F401

TEXT_MIN, GRAPHIC_MIN = 4.5, 3.0


def _hex(widget, colour):
    """'#RRGGBB' of a customtkinter colour value (str, or (light, dark) pair: the light one), None if transparent."""
    if isinstance(colour, (tuple, list)):
        colour = colour[0]
    if colour in (None, '', 'transparent'):
        return None
    if isinstance(colour, str) and colour.startswith('#') and len(colour) == 7:
        return colour.upper()
    r, g, b = widget.winfo_rgb(colour)
    return '#%02X%02X%02X' % (r // 257, g // 257, b // 257)


def _bg(widget):
    w = widget
    while w is not None:
        try:
            c = _hex(w, w.cget('fg_color'))
        except Exception:
            c = None
        if c:
            return c
        w = getattr(w, 'master', None)
    return '#F4F6F9'


def widget_pairs(app):
    import customtkinter as ctk
    rows = []
    for w in _walk(app):
        if isinstance(w, ctk.CTkLabel):
            if not str(w.cget('text')).strip():
                continue
            fg, bg, role = _hex(w, w.cget('text_color')), _bg(w), 'label'
            bg = _hex(w, w.cget('fg_color')) or _bg(w.master)
        elif isinstance(w, ctk.CTkButton):
            fg, bg, role = _hex(w, w.cget('text_color')), _hex(w, w.cget('fg_color')), 'button'
            if w.cget('state') == 'disabled':
                continue
        elif isinstance(w, ctk.CTkOptionMenu):
            fg, bg, role = _hex(w, w.cget('text_color')), _hex(w, w.cget('fg_color')), 'menu'
        elif isinstance(w, ctk.CTkEntry):
            fg, bg, role = _hex(w, w.cget('text_color')), _hex(w, w.cget('fg_color')), 'entry'
        elif isinstance(w, ctk.CTkTextbox):
            fg, bg, role = _hex(w, w.cget('text_color')), _hex(w, w.cget('fg_color')), 'textbox'
        else:
            continue
        txt = w.cget('text') if hasattr(w, 'cget') and role in ('label', 'button') else role
        rows.append((role, str(txt)[:28], fg, bg))
    return rows


def _walk(w):
    for c in w.winfo_children():
        yield c
        yield from _walk(c)


def figure_pairs(app):
    from matplotlib.colors import to_hex
    from matplotlib.text import Text
    rows = []
    for name, fig in (('probability plot', app.fig_p), ('curve plot', app.fig)):
        bg = to_hex(fig.get_facecolor()).upper()
        for t in fig.findobj(Text):
            if t.get_visible() and t.get_text().strip():
                rows.append((name, t.get_text()[:28], to_hex(t.get_color()).upper(), bg))
    return rows


def all_pairs(app):
    from ui import theme as T
    pairs = [(r, t, f, b, T.contrast(f, b)) for r, t, f, b in widget_pairs(app) + figure_pairs(app)]
    return pairs


def test_text_contrast_live_widgets():
    """No text/background pair of the window below 4.5:1 in the default example and in the invalid-input state."""
    from ui import theme as T
    app = invisible_app()
    try:
        out = {}
        for state in ('prediction', 'no valid prediction'):
            if state != 'prediction':
                app.vars['L_bay'].set('')
                app.update_all()
                app.update()
            pairs = all_pairs(app)
            assert len(pairs) > 80, len(pairs)
            low = [p for p in pairs if p[4] < TEXT_MIN]
            assert not low, low
            out[state] = dict(pairs=len(pairs), min_ratio=round(min(p[4] for p in pairs), 2),
                              distinct_colour_pairs=len({(p[2], p[3]) for p in pairs}))
        # a state with warnings and flags (out of range): warning text colour on the panel
        app.load_default()
        app.vars['L_bay'].set('7.5')
        app.update_all()
        app.update()
        assert not [p for p in all_pairs(app) if p[4] < TEXT_MIN]
        # state names of all four states as text on the state row
        for st, c in T.STATE_TEXT_COLORS.items():
            assert T.contrast(c, T.STATE_ROW) >= TEXT_MIN and T.contrast(c, T.PANEL) >= TEXT_MIN, st
        return out
    finally:
        app.destroy()


def test_theme_colours_and_graphics():
    """The prescribed colours, and the graphical objects against the white plot background."""
    from ui import theme as T
    assert (T.PRIMARY, T.ON_PRIMARY, T.PRIMARY_HOVER) == ('#1F5FA8', '#FFFFFF', '#174A82')
    assert (T.MENU, T.ON_MENU, T.STATE_COLORS['LS'], T.MUTED) == ('#2868A5', '#FFFFFF', '#187440', '#475569')
    assert T.SIZE_TITLE in (24, 25) and T.TITLE_GAP >= 24 and T.BTN_HEIGHT in (36, 37, 38) and T.BTN_GAP in (8, 9, 10)
    assert T.HEAD_TOP in (10, 11, 12)
    app = invisible_app()
    try:
        assert app.btn_predict.cget('fg_color') == '#1F5FA8' and app.btn_predict.cget('hover_color') == '#174A82'
        assert app.btn_predict.cget('text_color') == '#FFFFFF'
        menus = [w for w in _walk(app) if w.__class__.__name__ == 'CTkOptionMenu']
        assert len(menus) == 6 and all(m.cget('fg_color') == '#2868A5' and m.cget('text_color') == '#FFFFFF' for m in menus)
        assert [app.btn_predict.cget('height')] * 4 == [b.cget('height') for b in
                                                        (app.btn_predict, app.btn_default, app.btn_export, app.btn_help)]
        assert app.title_label.cget('font').cget('size') == T.SIZE_TITLE
    finally:
        app.destroy()
    graphics = {**{f'state bar {k}': v for k, v in T.STATE_COLORS.items()},
                **{f'hazard {k}': v for k, v in T.HAZARD_COLORS.items()}}
    ratios = {k: round(T.contrast(v, '#FFFFFF'), 2) for k, v in graphics.items()}
    assert all(r >= GRAPHIC_MIN for r in ratios.values()), ratios
    return dict(graphics_vs_white=ratios)


if __name__ == '__main__':
    for fn in (test_text_contrast_live_widgets, test_theme_colours_and_graphics):
        print(fn.__name__, fn())
