"""Window size and scaling: window-size simulation (no real screen change).

The real screen resolution cannot be changed in a test. The window is built for the usable screen areas of 1366x768,
1920x1080 and 2560x1440 (task bar 40 px at 100 %, scaled with the display scaling) and for the display scalings 100, 125
and 150 % (customtkinter widget and window scaling), mapped but fully transparent, and the geometry of the widgets is
read. In every case:
- the window fits the usable area and is resizable; its smallest size is defined;
- the header (title, the four buttons, subtitle) is inside the window and does not move when the content scrolls;
- the title and the buttons are 24 logical px or more apart at the design layout (side by side);
- every widget of the content lies inside the content (nothing clipped by its parent); when the content is larger than
  the viewport the scroll bars are shown and, scrolled to the bottom and to the right, the lowest and the rightmost
  widgets are inside the viewport (all inputs, predictions, warnings, plots and buttons are reachable);
- where the design size fits, the window opens at the design layout without scroll bars.
Run: python tests/test_window.py
"""
import tkinter

from _common import GUI_DIR, invisible_app, reset_display_scaling, set_display_scaling  # noqa: F401

SCREENS = [(1366, 768), (1920, 1080), (2560, 1440)]
SCALES = [1.0, 1.25, 1.5]
TASKBAR = 40                    # px at 100 %


def _walk(w):
    for c in w.winfo_children():
        yield c
        yield from _walk(c)


def _box(w):
    x, y = w.winfo_rootx(), w.winfo_rooty()
    return x, y, x + w.winfo_width(), y + w.winfo_height()


def _inside(inner, outer, tol=1):
    return inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol and inner[2] <= outer[2] + tol \
        and inner[3] <= outer[3] + tol


def _header_widgets(app):
    return [app.title_label, app.btn_predict, app.btn_default, app.btn_export, app.btn_help, app.subtitle]


def _check_case(sw, sh, scale):
    from ui import theme as T
    set_display_scaling(scale)
    usable = (sw, sh - round(TASKBAR * scale))
    app = invisible_app(usable)
    try:
        s = app._get_window_scaling()
        assert abs(s - scale) < 1e-6, (s, scale)
        app.update()
        opened = (app.winfo_width(), app.winfo_height())
        win = (app.winfo_rootx(), app.winfo_rooty(), app.winfo_rootx() + app.winfo_width(),
               app.winfo_rooty() + app.winfo_height())
        assert app.winfo_width() <= usable[0] - 16 + 1 and app.winfo_height() <= usable[1] - 39 + 1, \
            ((app.winfo_width(), app.winfo_height()), usable)
        assert tkinter.Wm.resizable(app) == (True, True)
        mode_open = app._head_mode
        mw, mh = tkinter.Wm.minsize(app)                    # pixels
        assert 0 < mw <= app.winfo_width() and 0 < mh <= app.winfo_height()
        nat_w, nat_h = app.natural_size()
        fits = nat_w * s <= app.winfo_width() + 1 and nat_h * s <= app.winfo_height() + 1
        # header inside the window, in view at the top and after scrolling
        top0 = [(w.winfo_rootx(), w.winfo_rooty()) for w in _header_widgets(app)]
        for w in _header_widgets(app):
            assert _inside(_box(w), win), (w, _box(w), win)
        # design layout: title and buttons side by side with the minimum space
        if app._head_mode == 'wide':
            gap = (app.buttons.winfo_rootx() - (app.title_label.winfo_rootx() + app.title_label.winfo_width())) / s
            assert gap >= 24 - 1e-6, gap
            assert abs(app.btn_predict.winfo_height() / s - T.BTN_HEIGHT) <= 1
        # content: nothing clipped by its parent
        cont = _box(app.content)
        cw, ch = app.content.winfo_width(), app.content.winfo_height()
        widgets = [w for w in _walk(app.content) if w.winfo_ismapped() and w.winfo_width() > 1 and w.winfo_height() > 1]
        assert len(widgets) > 100, len(widgets)
        assert app.content.winfo_reqwidth() == cw and app.content.winfo_reqheight() == ch
        for w in widgets:
            assert _inside(_box(w), cont, 2), (w, _box(w), cont)
        canvas = app.scroll_canvas
        vbar, hbar = app.scroll_shown()
        need_v, need_h = ch > canvas.winfo_height() + 1, cw > canvas.winfo_width() + 1
        assert bool(vbar) == bool(need_v) and bool(hbar) == bool(need_h), (vbar, hbar, need_v, need_h)
        if fits:
            assert not vbar and not hbar
        # scroll to the bottom and to the right: the lowest and rightmost widgets are inside the viewport
        leaves = [w for w in widgets if not w.winfo_children()]        # visible parts (not their containers)
        lowest = max(leaves, key=lambda w: _box(w)[3])
        rightmost = max(leaves, key=lambda w: _box(w)[2])
        canvas.yview_moveto(0.0)
        canvas.xview_moveto(0.0)
        app.update()
        first = _box(app.btn_predict)
        for pos in ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)):
            canvas.yview_moveto(pos[0])
            canvas.xview_moveto(pos[1])
            app.update_idletasks()
            app.update()
            view = _box(canvas)
            if pos[0] == 1.0:
                b = _box(lowest)
                assert b[1] >= view[1] - 1 and b[3] <= view[3] + 1, ('lowest not reachable', pos, b, view)
            if pos[1] == 1.0:
                b = _box(rightmost)
                assert b[0] >= view[0] - 1 and b[2] <= view[2] + 1, ('rightmost not reachable', pos, b, view)
            assert [(w.winfo_rootx(), w.winfo_rooty()) for w in _header_widgets(app)] == top0   # header does not move
            for w in _header_widgets(app):
                assert _inside(_box(w), win)
        # every widget can be brought into view: its extent is within the scrollable region
        x0, y0, x1, y1 = (int(float(v)) for v in canvas.cget('scrollregion').split())
        assert y1 >= ch and x1 >= cw
        # minimum size: the header (narrow layout) and its buttons stay inside, scroll bars appear
        app.geometry(f'{mw / s:.0f}x{mh / s:.0f}')
        app.update()
        app.update_idletasks()
        win = (app.winfo_rootx(), app.winfo_rooty(), app.winfo_rootx() + app.winfo_width(),
               app.winfo_rooty() + app.winfo_height())
        for w in _header_widgets(app) + [app.status]:
            assert _inside(_box(w), win), ('min size', w, _box(w), win)
        assert app.scroll_shown()[0] and app.scroll_shown()[1]
        canvas.yview_moveto(1.0)
        canvas.xview_moveto(1.0)
        app.update()
        view = _box(canvas)
        bl, br = _box(lowest), _box(rightmost)
        assert bl[3] <= view[3] + 1 and br[2] <= view[2] + 1, (bl, br, view)
        return dict(screen=f'{sw}x{sh}', scale=int(scale * 100), usable=usable,
                    window_px=opened,
                    design_fits=bool(fits), natural_logical=(nat_w, nat_h), widgets=len(widgets),
                    scroll_at_open=(bool(vbar), bool(hbar)), header_mode=mode_open,
                    min_size_logical=(round(mw / s), round(mh / s)))
    finally:
        app.destroy()


def test_window_size_simulation():
    out = []
    try:
        for sw, sh in SCREENS:
            for sc in SCALES:
                out.append(_check_case(sw, sh, sc))
    finally:
        reset_display_scaling()
    # where the design layout fits the usable area it opens without scroll bars
    assert all(not r['scroll_at_open'][0] and not r['scroll_at_open'][1] for r in out if r['design_fits'])
    fit = {(r['screen'], r['scale']): r['design_fits'] for r in out}
    assert fit[('1920x1080', 100)] and fit[('2560x1440', 100)] and fit[('2560x1440', 125)], fit
    assert not fit[('1366x768', 100)]                     # 728 px usable height: the content scrolls
    return dict(cases=len(out), all_components_reachable=True, table=out)


def test_resize_and_header():
    """Resizing a window at run time: the header changes between the wide and the narrow layout, stays in view, and the
    scroll bars follow the size."""
    app = invisible_app((1920, 1032))
    try:
        s = app._get_window_scaling()
        modes = {}
        nw, nh = app.natural_size()
        design = (max(1200, nw), nh)
        for w, h in (design, (1000, 700), (700, 500), (1400, 1000), design):
            app.geometry(f'{w}x{h}')
            app.update()
            app.update_idletasks()
            win = (app.winfo_rootx(), app.winfo_rooty(), app.winfo_rootx() + app.winfo_width(),
                   app.winfo_rooty() + app.winfo_height())
            for wd in _header_widgets(app):
                assert _inside(_box(wd), win), (w, h, wd)
            modes[(w, h)] = (app._head_mode, app.scroll_shown())
        assert modes[design] == ('wide', (False, False)), modes
        assert modes[(700, 500)][0] == 'narrow' and modes[(700, 500)][1] == (True, True), modes
        assert modes[(1400, 1000)][1] == (False, False), modes
        # wider than the content: the content is centred
        app.geometry(f'{max(1200, nw) + 200}x{nh}')
        app.update()
        c = app.scroll_canvas
        assert app.content.winfo_rootx() - c.winfo_rootx() > 0
        return {f'{k[0]}x{k[1]}': v for k, v in modes.items()}
    finally:
        app.destroy()


def test_focus_scrolls_into_view():
    """An input that has keyboard focus while out of view is scrolled into view."""
    set_display_scaling(1.5)
    try:
        app = invisible_app((1366, 768 - 60))
        try:
            c = app.scroll_canvas
            assert app.scroll_shown()[0]
            c.yview_moveto(1.0)
            app.update()
            ent = app.entries['L_bay']
            view = _box(c)
            b = _box(ent)
            assert b[1] < view[1] or b[3] > view[3]                      # out of view after scrolling to the bottom
            app._see(ent)
            app.update()
            b = _box(ent)
            assert b[1] >= view[1] - 1 and b[3] <= view[3] + 1, (b, view)
            return dict(input_scrolled_into_view=True)
        finally:
            app.destroy()
    finally:
        reset_display_scaling()


if __name__ == '__main__':
    for fn in (test_window_size_simulation, test_resize_and_header, test_focus_scrolls_into_view):
        print(fn.__name__, fn())
