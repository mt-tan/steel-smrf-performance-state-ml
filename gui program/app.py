"""Performance State Predictor for Steel Moment Frames: desktop entry point.

    python gui/app.py

Left: frame inputs (geometry, loads, steel grade, soil class, column and beam profiles), the derived model inputs
(read-only) and the validity checks (range check against the database of the paper, closed-form screens of the dataset
generator, the distance to the nearest database frame (core/domain.py), the checks that need an analysis listed as not
checked). Right: for DD-2 and DD-1 (the hazard level is not an input; it enters through S_DS and S_D1) the predicted
TBEC 2018 performance state with its four class probabilities (single-stage classifier of the paper) and the screening
threshold of the low-confidence flag, the capacity quantities of the capacity module, the target displacement and the
base shear at it, the five demand ratios (information only; not inputs of the classifier), a plot of the predicted
characteristic points joined for each hazard level by a piecewise-linear curve in the order of displacement
(core/curve.py; not an analysis result), the warnings (beyond-peak warning, low-confidence flag and the checks) and the
validity note. Help window (core/help.py) and CSV export of the results. The predictions are those of the models of the
paper (assets/models/, export_check in model_metadata.json); no structural analysis is run.

The window opens at the design size (ui/theme.py, WINDOW) or, on a smaller screen, at the size that fits the usable
screen area; it can be resized, the header (title and buttons) stays in view and the content scrolls when it does not
fit. When an input is empty, not a number, not finite, or zero or negative where that is meaningless (core/frame.py,
parse_frame_input), the results of the previous prediction are cleared, the CSV export is disabled and the message names
the field; inputs outside the ranges of the database but physically valid are predicted and flagged as before.
"""
from __future__ import annotations

import csv
import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import matplotlib
import numpy as np

matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from customtkinter.windows.widgets.scaling import ScalingTracker  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from core.curve import LEGEND as CURVE_LEGEND, curve_points  # noqa: E402
from core.domain import nearest_distance  # noqa: E402
from core.frame import HAZARDS, FrameInput, InputError, parse_frame_input, spec  # noqa: E402
from core.help import LABEL_NOTE, help_text  # noqa: E402
from core.predictor import RATIOS, STATES, TARGETS, Predictor, predict_frame  # noqa: E402
from core.screens import NOT_CHECKED, NOTE, range_check, screens  # noqa: E402
from ui import theme as T  # noqa: E402

APP_TITLE = 'Performance State Predictor for Steel Moment Frames'
APP_VERSION = '2.1'
PAD = 10
SUBTITLE = 'TBEC 2018 · Site 1 (Antakya) · DD-2 and DD-1 · v{}'
INVALID_HEAD = 'No valid prediction.'
ROWS = TARGETS + RATIOS
UNITS_SI = {'Vy': 'kN', 'dy': 'm', 'Vmax': 'kN', 'dmax': 'm', 'V_at_dt': 'kN', 'dt': 'm', 'du': 'm', 'T1': 's', 'c': ''}
RATIO_NOTE = 'information only; not an input of the classifier'
NO_WARNING = 'No warning for this frame.'
WARN_LINE = 26                      # logical px per line of the warning box
WINDOW_NOTE = ('Preliminary screening inside the database domain. It does not replace a nonlinear analysis. Ratios in '
               'grey: information only, not inputs of the classifier. Scope and label definition: Help.')


class Symbol(ctk.CTkFrame):
    """Symbol of the paper notation: base (italic unless upright), subscript at 75 %, unit."""

    def __init__(self, master, key, size=T.SIZE_TEXT, unit=True, weight='normal', color=T.TEXT, fg='transparent'):
        super().__init__(master, fg_color=fg)
        base, sub, u, base_it, sub_it = T.SYMBOLS[key]
        sub_size = round(size * T.SUB_RATIO)
        ctk.CTkLabel(self, text=base, text_color=color, fg_color='transparent', height=size + 7,
                     font=ctk.CTkFont(family=T.FAMILY, size=size, weight=weight,
                                      slant='italic' if base_it else 'roman')).grid(row=0, column=0, sticky='s')
        col = 1
        if sub:
            ctk.CTkLabel(self, text=sub, text_color=color, fg_color='transparent', height=sub_size + 4,
                         font=ctk.CTkFont(family=T.FAMILY, size=sub_size, weight=weight,
                                          slant='italic' if sub_it else 'roman')).grid(
                row=0, column=col, sticky='s', pady=(0, 1))
            col += 1
        if unit and u:
            ctk.CTkLabel(self, text=f' [{u}]', text_color=color, fg_color='transparent', height=size + 7,
                         font=ctk.CTkFont(family=T.FAMILY, size=size, weight=weight)).grid(row=0, column=col, sticky='s')


class Rich(ctk.CTkFrame):
    """One line of text in pieces: (text, style) with style n (normal), i (italic), s (subscript), si (italic
    subscript), b (bold)."""

    def __init__(self, master, parts, size=T.SIZE_TEXT, color=T.TEXT, fg='transparent'):
        super().__init__(master, fg_color=fg)
        sub = round(size * T.SUB_RATIO)
        for k, (txt, st) in enumerate(parts):
            sz = sub if st in ('s', 'si') else size
            fnt = ctk.CTkFont(family=T.FAMILY, size=sz, weight='bold' if st == 'b' else 'normal',
                              slant='italic' if st in ('i', 'si') else 'roman')
            ctk.CTkLabel(self, text=txt, font=fnt, text_color=color, fg_color='transparent',
                         height=(sz + 4) if st in ('s', 'si') else (sz + 7)).grid(
                row=0, column=k, sticky='s', pady=(0, 1) if st in ('s', 'si') else 0)


class App(ctk.CTk):
    def __init__(self, hidden: bool = False, usable_area: tuple | None = None):
        """hidden: build the window withdrawn (tests). usable_area: (width, height) in screen pixels of the area the
        window may use instead of the work area of the screen (window-size simulation in the tests)."""
        ctk.set_appearance_mode('light')
        ctk.set_default_color_theme('blue')
        super().__init__()
        if hidden:
            self.withdraw()                         # stays withdrawn (tests)
        else:
            tk.Tk.withdraw(self)                    # not shown while it is sized; customtkinter shows it in update()/mainloop()
        self.title(f'{APP_TITLE} (TBEC 2018)')
        self.resizable(True, True)
        self.configure(fg_color=T.BG)
        self.model = Predictor()
        self.spec = spec()
        self.result = None
        self.invalid = None
        self.vars = {}
        self.entries = {}
        self._scroll_state = None
        self._head_mode = None
        self._build()
        self.load_default()
        self._fit_window(usable_area)

    # ------------------------------------------------------------------ window size
    def _work_area(self) -> tuple:
        """(left, top, width, height) of the usable screen area (the screen without the task bar) in pixels."""
        if sys.platform.startswith('win'):
            try:
                import ctypes
                import ctypes.wintypes as wt
                rc = wt.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rc), 0):     # SPI_GETWORKAREA
                    return rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top
            except Exception:
                pass
        return 0, 0, self.winfo_screenwidth(), self.winfo_screenheight() - 80

    def _scale(self) -> float:
        """Widget scaling (equal to the window scaling except in a simulation that sets them apart)."""
        return ScalingTracker.get_widget_scaling(self)

    def natural_size(self) -> tuple:
        """Size in logical px that the header (in its current layout) and the content need without scrolling."""
        self.update_idletasks()
        s = self._scale()
        w = max(self.head.winfo_reqwidth() + 2 * round(PAD * s), self.content.winfo_reqwidth())
        h = self.head.winfo_reqheight() + self.content.winfo_reqheight() + round((T.HEAD_TOP + 2) * s)
        return math.ceil(w / s), math.ceil(h / s)

    def _fit_window(self, usable_area=None):
        """Open at the design size when it fits the usable screen area, otherwise at the size that fits; the smallest
        size keeps the title readable."""
        left, top, aw, ah = self._work_area() if usable_area is None else (0, 0, usable_area[0], usable_area[1])
        s = self._get_window_scaling()
        frame_w, frame_h = 16, 39                                   # window border and title bar in pixels
        avail_w, avail_h = (aw - frame_w) / s, (ah - frame_h) / s
        self._layout_head(avail_px=1_000_000)                       # wide header: the natural size of the design layout
        nat_w, nat_h = self.natural_size()
        sb = 18                                                     # vertical scroll bar, logical px
        w = max(T.WINDOW[0], nat_w) + (sb if nat_h > avail_h else 0)
        w = min(w, avail_w)
        self._layout_head(avail_px=math.floor(w * s) - 2 * round(PAD * s))
        nat_w, nat_h = self.natural_size()
        h = min(nat_h, avail_h)
        title_w = self.title_label.winfo_reqwidth() / s + 2 * PAD + 4
        min_w = min(max(T.MIN_WINDOW[0], title_w), w)
        min_h = min(T.MIN_WINDOW[1], h)
        self.maxsize(20000, 20000)                                  # the size is set here, not clipped to the screen
        self.minsize(math.floor(min_w), math.floor(min_h))
        w, h = math.floor(w), math.floor(h)
        x = left + max(0, int((aw - (w * s + frame_w)) // 2))
        y = top + max(0, int((ah - (h * s + frame_h)) // 2))
        self.geometry(f'{w}x{h}+{x}+{y}')
        self.update_idletasks()
        self._update_scroll()

    # ------------------------------------------------------------------ layout
    def _build(self):
        f_text, f_head = T.font(T.SIZE_TEXT), T.font(T.SIZE_HEAD, 'bold')
        head = ctk.CTkFrame(self, fg_color=T.BG)
        head.pack(fill='x', padx=PAD, pady=(T.HEAD_TOP, 2))
        self.head = head
        self.title_label = ctk.CTkLabel(head, text=APP_TITLE, font=T.font(T.SIZE_TITLE, 'bold'), text_color=T.HEAD,
                                        height=T.BTN_HEIGHT)
        btns = ctk.CTkFrame(head, fg_color=T.BG)
        self.buttons = btns
        bh = T.BTN_HEIGHT
        self.btn_predict = ctk.CTkButton(btns, text='Predict', font=f_text, width=100, height=bh, command=self.update_all,
                                         fg_color=T.PRIMARY, hover_color=T.PRIMARY_HOVER, text_color=T.ON_PRIMARY)
        self.btn_default = ctk.CTkButton(btns, text='Default example', font=f_text, width=155, height=bh,
                                         fg_color=T.MUTED, hover_color=T.MUTED_HOVER, text_color=T.ON_PRIMARY,
                                         command=self.load_default)
        self.btn_export = ctk.CTkButton(btns, text='Export CSV', font=f_text, width=120, height=bh, fg_color=T.MUTED,
                                        hover_color=T.MUTED_HOVER, text_color=T.ON_PRIMARY,
                                        text_color_disabled=T.DISABLED_TEXT, command=self.export_dialog)
        self.btn_help = ctk.CTkButton(btns, text='Help', font=f_text, width=70, height=bh, fg_color=T.MUTED,
                                      hover_color=T.MUTED_HOVER, text_color=T.ON_PRIMARY, command=self.show_help)
        for k, b in enumerate((self.btn_predict, self.btn_default, self.btn_export, self.btn_help)):
            b.pack(side='left', padx=(0 if k == 0 else T.BTN_GAP, 0))
        self.subtitle = ctk.CTkLabel(head, text=SUBTITLE.format(APP_VERSION), font=f_text, text_color=T.MUTED, height=24)
        self.status = ctk.CTkLabel(head, text='', font=f_text, text_color=T.MUTED, anchor='e', height=24)
        head.grid_columnconfigure(0, weight=1)
        self.bind('<Configure>', lambda e: self._layout_head() if e.widget is self else None, add='+')

        # scrolling area below the header: the content has its natural size and scrolls when the window is smaller
        view = ctk.CTkFrame(self, fg_color=T.BG, corner_radius=0)
        view.pack(fill='both', expand=True)
        view.grid_rowconfigure(0, weight=1)
        view.grid_columnconfigure(0, weight=1)
        self.view = view
        self.scroll_canvas = tk.Canvas(view, bg=T.BG, highlightthickness=0, borderwidth=0)
        self.vbar = ctk.CTkScrollbar(view, orientation='vertical', command=self.scroll_canvas.yview,
                                     fg_color=T.BG, button_color='#7C8BA1', button_hover_color='#5B6B82')
        self.hbar = ctk.CTkScrollbar(view, orientation='horizontal', command=self.scroll_canvas.xview,
                                     fg_color=T.BG, button_color='#7C8BA1', button_hover_color='#5B6B82')
        self.scroll_canvas.configure(yscrollcommand=self.vbar.set, xscrollcommand=self.hbar.set)
        self.scroll_canvas.grid(row=0, column=0, sticky='nsew')
        self.content = ctk.CTkFrame(self.scroll_canvas, fg_color=T.BG, corner_radius=0)
        self._content_id = self.scroll_canvas.create_window(0, 0, window=self.content, anchor='nw')
        view.bind('<Configure>', lambda e: self._update_scroll(), add='+')
        self.content.bind('<Configure>', lambda e: self._update_scroll(), add='+')
        self.bind_all('<MouseWheel>', self._on_wheel, add='+')
        self.bind_all('<Shift-MouseWheel>', self._on_hwheel, add='+')
        body = ctk.CTkFrame(self.content, fg_color=T.BG)
        body.pack(fill='both', expand=True, padx=PAD, pady=(0, 6))
        left = ctk.CTkFrame(body, fg_color=T.PANEL, border_color=T.BORDER, border_width=1, width=404)
        left.pack(side='left', fill='y', padx=(0, PAD))
        left.pack_propagate(False)
        right = ctk.CTkFrame(body, fg_color=T.PANEL, border_color=T.BORDER, border_width=1)
        right.pack(side='left', fill='both', expand=True)

        # ---- inputs
        grid = ctk.CTkFrame(left, fg_color='transparent')
        grid.pack(fill='x', padx=PAD, pady=(PAD, 0))
        ctk.CTkLabel(grid, text='Frame', font=f_head, text_color=T.HEAD, height=26).grid(row=0, column=0, columnspan=2,
                                                                                        sticky='w')
        rows = [('n_story', 'menu', [str(v) for v in self.spec['story_counts']]),
                ('n_bay', 'menu', [str(v) for v in self.spec['bay_counts']]),
                ('L_bay', 'entry', None), ('h1', 'entry', None), ('h_typ', 'entry', None),
                ('G_line', 'entry', None), ('Q_line', 'entry', None),
                ('grade', 'menu', self.spec['grades']), ('soil', 'menu', self.spec['soils']),
                ('col_profile', 'menu', self.spec['column_profiles']),
                ('beam_profile', 'menu', self.spec['beam_profiles'])]
        names = {'grade': 'Steel grade', 'soil': 'Soil class', 'col_profile': 'Column', 'beam_profile': 'Beam'}
        for i, (key, kind, values) in enumerate(rows, start=1):
            if key in names:
                ctk.CTkLabel(grid, text=names[key], font=f_text, text_color=T.TEXT, height=28).grid(
                    row=i, column=0, sticky='w')
            else:
                Symbol(grid, key).grid(row=i, column=0, sticky='w')
            var = ctk.StringVar()
            self.vars[key] = var
            if kind == 'menu':
                w = ctk.CTkOptionMenu(grid, values=values, variable=var, font=f_text, dropdown_font=f_text, width=170,
                                      height=28, command=lambda _v: self.update_all(), fg_color=T.MENU,
                                      button_color=T.MENU_BUTTON, button_hover_color=T.MENU_HOVER,
                                      text_color=T.ON_MENU, dropdown_fg_color=T.PANEL, dropdown_text_color=T.TEXT,
                                      dropdown_hover_color=T.DROPDOWN_HOVER)
            else:
                w = ctk.CTkEntry(grid, textvariable=var, font=f_text, width=170, height=28, fg_color=T.PANEL,
                                 text_color=T.TEXT)
                w.bind('<Return>', lambda _e: self.update_all())
                w.bind('<FocusOut>', lambda _e: self.update_all())
                w.bind('<FocusIn>', lambda _e, w=w: self._see(w), add='+')
                self.entries[key] = w
            w.grid(row=i, column=1, sticky='e', padx=(8, 0), pady=(1, 0))
        grid.grid_columnconfigure(0, weight=1)

        # ---- derived inputs (read-only)
        der = ctk.CTkFrame(left, fg_color='transparent')
        der.pack(fill='x', padx=PAD, pady=(4, 0))
        ctk.CTkLabel(der, text='Derived inputs', font=f_head, text_color=T.HEAD, height=26).grid(
            row=0, column=0, columnspan=4, sticky='w')
        self.der_labels = {}
        self.entry_border = next(iter(self.entries.values())).cget('border_color')
        for key, r, c in (('Htot', 1, 0), ('B_tot', 1, 2), ('M_building', 2, 0), ('W', 2, 2)):
            Symbol(der, key).grid(row=r, column=c, sticky='w', padx=(0 if c == 0 else 14, 0))
            lab = ctk.CTkLabel(der, text='', font=f_text, text_color=T.TEXT, height=27)
            lab.grid(row=r, column=c + 1, sticky='e', padx=(6, 0))
            self.der_labels[key] = lab
        Rich(der, [('d', 'i'), (' / ', 'n'), ('b', 'i'), (' / ', 'n'), ('t', 'i'), ('f', 'si'), (' / ', 'n'),
                   ('t', 'i'), ('w', 'si'), (' [mm]', 'n')], color=T.MUTED).grid(row=3, column=0, columnspan=4,
                                                                                 sticky='w')
        for i, (lab_txt, key) in enumerate([('Column', 'col'), ('Beam', 'beam')]):
            ctk.CTkLabel(der, text=lab_txt, font=f_text, text_color=T.TEXT, height=27).grid(row=4 + i, column=0,
                                                                                           sticky='w')
            lab = ctk.CTkLabel(der, text='', font=f_text, text_color=T.TEXT, height=27)
            lab.grid(row=4 + i, column=1, columnspan=3, sticky='e', padx=(6, 0))
            self.der_labels[key] = lab
        der.grid_columnconfigure(1, weight=1)
        der.grid_columnconfigure(3, weight=1)

        # ---- validity
        val = ctk.CTkFrame(left, fg_color='transparent')
        val.pack(fill='x', padx=PAD, pady=(4, 0))
        ctk.CTkLabel(val, text='Validity checks', font=f_head, text_color=T.HEAD, height=26).grid(
            row=0, column=0, columnspan=2, sticky='w')
        self.range_label = ctk.CTkLabel(val, text='', font=f_text, text_color=T.TEXT, height=27, justify='left',
                                        wraplength=380, anchor='w')
        self.range_label.grid(row=1, column=0, columnspan=2, sticky='w')
        self.screen_labels = []
        short = [[('Ductility, column', 'n')], [('Ductility, beam', 'n')],
                 [('Axial load ', 'n'), ('P', 'i'), ('u', 'si'), ('/', 'n'), ('P', 'i'), ('ye', 's')],
                 [('Gravity ', 'n'), ('P', 'i'), ('g', 'si'), ('/', 'n'), ('P', 'i'), ('c', 's'), (', ground', 'n')],
                 [('Beam gravity flexure', 'n')], [('Clear lengths', 'n')], [('Total height', 'n')]]
        for i, parts in enumerate(short):
            Rich(val, parts).grid(row=2 + i, column=0, sticky='w')
            lab = ctk.CTkLabel(val, text='', font=T.font(T.SIZE_TEXT, 'bold'), height=25)
            lab.grid(row=2 + i, column=1, sticky='e')
            self.screen_labels.append(lab)
        Rich(val, [('Nearest database frame', 'n')]).grid(row=2 + len(short), column=0, sticky='w')
        self.domain_label = ctk.CTkLabel(val, text='', font=T.font(T.SIZE_TEXT, 'bold'), height=25)
        self.domain_label.grid(row=2 + len(short), column=1, sticky='e')
        n0 = 3 + len(short)
        ctk.CTkLabel(val, text='Not checked (need an analysis):', font=f_text, text_color=T.MUTED, height=27).grid(
            row=n0, column=0, columnspan=2, sticky='w')
        not_checked = [[('first-mode mass ratio', 'n')],
                       [('column ', 'n'), ('P', 'i'), ('/', 'n'), ('P', 'i'), ('c', 's'), (' at acceptance', 'n')]]
        for i, parts in enumerate(not_checked):
            Rich(val, parts, color=T.MUTED).grid(row=n0 + 1 + i, column=0, sticky='w', padx=(14, 0))
            ctk.CTkLabel(val, text='not checked', font=f_text, text_color=T.MUTED, height=26).grid(
                row=n0 + 1 + i, column=1, sticky='e')
        val.grid_columnconfigure(0, weight=1)

        # ---- results: table and class probabilities
        top = ctk.CTkFrame(right, fg_color='transparent')
        top.pack(fill='x', padx=PAD, pady=(PAD, 0))
        tab = ctk.CTkFrame(top, fg_color='transparent')
        tab.pack(side='left', anchor='n')
        widths = [132, 112, 112]
        for j, (h, wd) in enumerate(zip(['Quantity', 'DD-2', 'DD-1'], widths)):
            ctk.CTkLabel(tab, text=h, font=T.font(T.SIZE_TEXT, 'bold'), text_color='white', fg_color=T.HEAD,
                         width=wd, height=30, anchor='w' if j == 0 else 'e', padx=6).grid(row=0, column=j, sticky='ew')
        ctk.CTkLabel(tab, text='State', font=T.font(T.SIZE_TEXT, 'bold'), text_color=T.TEXT, fg_color=T.STATE_ROW,
                     width=widths[0], height=30, anchor='w', padx=6).grid(row=1, column=0, sticky='ew')
        self.cells, self.state_cells = {}, {}
        for j, h in ((1, 'DD-2'), (2, 'DD-1')):
            lab = ctk.CTkLabel(tab, text='', font=T.font(T.SIZE_TEXT, 'bold'), text_color=T.TEXT, fg_color=T.STATE_ROW,
                               width=widths[j], height=30, anchor='e', padx=6)
            lab.grid(row=1, column=j, sticky='ew')
            self.state_cells[h] = lab
        for i, t in enumerate(ROWS, start=2):
            bg = T.ROW_ALT if i % 2 == 1 else T.PANEL
            color = T.MUTED if t in RATIOS else T.TEXT
            cell = ctk.CTkFrame(tab, fg_color=bg, corner_radius=0, height=26, width=widths[0])
            cell.grid(row=i, column=0, sticky='nsew')
            Symbol(cell, t, fg=bg, color=color).pack(side='left', padx=(4, 0))
            for j, h in ((1, 'DD-2'), (2, 'DD-1')):
                lab = ctk.CTkLabel(tab, text='', font=f_text, text_color=color, fg_color=bg, width=widths[j],
                                   height=26, anchor='e', padx=6)
                lab.grid(row=i, column=j, sticky='ew')
                self.cells[(t, h)] = lab
        s = ScalingTracker.get_widget_scaling(self)
        self.fig_p = Figure(figsize=(380 / 72, 422 / 72), dpi=72 * s, facecolor='white')
        self.ax_p = [self.fig_p.add_subplot(2, 1, k + 1) for k in range(2)]
        self.canvas_p = FigureCanvasTkAgg(self.fig_p, master=top)
        self.canvas_p.get_tk_widget().pack(side='left', anchor='n', padx=(PAD, 0))

        # ---- plot of the characteristic points
        self.fig = Figure(figsize=(746 / 72, 262 / 72), dpi=72 * s, facecolor='white')
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(padx=PAD, pady=(6, 0))
        # warnings: read-only box of four lines, scrolled when there are more
        self.warn_box = ctk.CTkTextbox(right, font=f_text, text_color=T.WARN, fg_color=T.PANEL, border_width=0,
                                       wrap='word', height=4 * WARN_LINE + 6, activate_scrollbars=True, border_spacing=0)
        self.warn_box.pack(fill='x', padx=(PAD - 2, PAD), pady=(4, 0))
        self.note_label = ctk.CTkLabel(right, text=WINDOW_NOTE, font=f_text, text_color=T.MUTED, justify='left',
                                       wraplength=740, anchor='w')
        self.note_label.pack(fill='x', padx=PAD, pady=(2, 4))
        self.left, self._left_parts = left, [grid, der, val]
        self._fit_left()

    # ------------------------------------------------------------------ header and scrolling
    def _fit_left(self):
        """Height of the input panel: at least what its three sections need (a wrapped line in the range message makes
        them taller), so that nothing in it is clipped; the right panel sets the height when it is taller."""
        self.update_idletasks()
        s = self._scale()
        need = sum(f.winfo_reqheight() for f in self._left_parts) + round((PAD + 4 + 4 + 2) * s)
        want = math.ceil(need / s)
        if getattr(self, '_left_height', None) != want:
            self._left_height = want
            self.left.configure(height=want)

    def _layout_head(self, avail_px=None):
        """Wide window: title left, buttons right, subtitle and status below. Narrow window (the title and the button
        group, with TITLE_GAP between them, do not fit side by side): the button group goes under the title."""
        s = self._scale()
        avail = avail_px if avail_px is not None else self.winfo_width() - 2 * round(PAD * s)
        if avail <= 2 * round(PAD * s) + 1:
            return
        need = self.title_label.winfo_reqwidth() + self.buttons.winfo_reqwidth() + round(T.TITLE_GAP * s)
        mode = 'wide' if need <= avail else 'narrow'
        if mode == self._head_mode:
            return
        self._head_mode = mode
        for w in (self.title_label, self.buttons, self.subtitle, self.status):
            w.grid_forget()
        if mode == 'wide':
            self.title_label.grid(row=0, column=0, sticky='w', padx=(0, T.TITLE_GAP))
            self.buttons.grid(row=0, column=1, sticky='e')
            self.subtitle.grid(row=1, column=0, sticky='w')
            self.status.grid(row=1, column=1, sticky='e')
        else:
            self.title_label.grid(row=0, column=0, columnspan=2, sticky='w')
            self.buttons.grid(row=1, column=0, columnspan=2, sticky='w', pady=(4, 2))
            self.subtitle.grid(row=2, column=0, columnspan=2, sticky='w')
            self.status.grid(row=3, column=0, columnspan=2, sticky='w')

    def _update_scroll(self):
        """Scroll bars only when the content does not fit; the content is centred when the window is wider."""
        v, c = self.view, self.scroll_canvas
        vw, vh = v.winfo_width(), v.winfo_height()
        if vw <= 1 or vh <= 1:
            return
        rw, rh = self.content.winfo_reqwidth(), self.content.winfo_reqheight()
        sb = max(self.vbar.winfo_reqwidth(), 12)
        need_v, need_h = rh > vh, rw > vw
        if need_v and rw > vw - sb:
            need_h = True
        if need_h and rh > vh - sb:
            need_v = True
        aw, ah = vw - (sb if need_v else 0), vh - (sb if need_h else 0)
        key = (need_v, need_h, aw, ah, rw, rh)
        if key == self._scroll_state:
            return
        self._scroll_state = key
        if need_v:
            self.vbar.grid(row=0, column=1, sticky='ns')
        else:
            self.vbar.grid_remove()
        if need_h:
            self.hbar.grid(row=1, column=0, sticky='ew')
        else:
            self.hbar.grid_remove()
        c.configure(scrollregion=(0, 0, max(rw, aw), max(rh, ah)))
        c.coords(self._content_id, max(0, (aw - rw) // 2), 0)
        c.configure(yscrollincrement=max(8, round(30 * self._scale())), xscrollincrement=max(8, round(30 * self._scale())))
        if not need_v:
            c.yview_moveto(0)
        if not need_h:
            c.xview_moveto(0)

    def scroll_shown(self) -> tuple:
        """(vertical, horizontal) scroll bar shown."""
        return (False, False) if self._scroll_state is None else self._scroll_state[:2]

    def _over_own_scroll(self, widget) -> bool:
        try:
            if widget.winfo_toplevel() is not self:
                return True                          # the help window and dialogs scroll themselves
            return str(widget).startswith(str(self.warn_box))
        except (KeyError, AttributeError, tk.TclError):
            return True

    def _on_wheel(self, e):
        if self._over_own_scroll(e.widget) or not self.scroll_shown()[0]:
            return
        self.scroll_canvas.yview_scroll(-1 if e.delta > 0 else 1, 'units')

    def _on_hwheel(self, e):
        if self._over_own_scroll(e.widget) or not self.scroll_shown()[1]:
            return
        self.scroll_canvas.xview_scroll(-1 if e.delta > 0 else 1, 'units')

    def _see(self, w):
        """Scroll so that widget w is inside the visible area (keyboard focus on an input outside the view)."""
        c = self.scroll_canvas
        self.update_idletasks()
        x0, y0, x1, y1 = (int(float(v)) for v in c.cget('scrollregion').split())
        for axis, size, region in (('y', c.winfo_height(), y1), ('x', c.winfo_width(), x1)):
            if axis == 'y':
                top = w.winfo_rooty() - c.winfo_rooty()
                bot = top + w.winfo_height()
                cur = c.canvasy(0)
            else:
                top = w.winfo_rootx() - c.winfo_rootx()
                bot = top + w.winfo_width()
                cur = c.canvasx(0)
            if region <= size:
                continue
            new = cur + top if top < 0 else (cur + bot - size if bot > size else None)
            if new is not None:
                (c.yview_moveto if axis == 'y' else c.xview_moveto)(max(0.0, min(1.0, new / region)))

    # ------------------------------------------------------------------ logic
    def load_default(self):
        d = self.spec['default']
        for k in ('n_story', 'n_bay'):
            self.vars[k].set(str(d[k]))
        for k in ('L_bay', 'h1', 'h_typ'):
            self.vars[k].set(f'{d[k]:.3f}')
        for k in ('G_line', 'Q_line'):
            self.vars[k].set(f'{d[k]:.2f}')
        for k in ('grade', 'soil', 'col_profile', 'beam_profile'):
            self.vars[k].set(d[k])
        self.update_all()

    def frame_input(self) -> FrameInput:
        """The frame of the input fields; raises InputError (a ValueError) naming the first invalid field."""
        return parse_frame_input({k: self.vars[k].get() for k in self.vars})

    def warnings(self, res) -> list:
        """Every warning of the frame: predictor (beyond-peak warning, low-confidence flag, yield above peak base shear),
        curve, ranges, screens, joint domain."""
        warn = list(res.warnings)
        for h in HAZARDS:
            for w in curve_points(res.values[h])[2]:
                warn.append(f'{h}: {w}.')
        outside = [r for r in self.range_rows if not r['inside']]
        if outside:
            warn.append('Inputs outside the ranges of Table 2 of the paper: '
                        + ', '.join(T.SYMBOLS[r['key']][0] + T.SYMBOLS[r['key']][1] for r in outside) + '.')
        if not all(s['passed'] for s in self.screen_rows):
            warn.append('A screen of the database fails: the frame is outside the validated domain.')
        if not self.domain['inside']:
            warn.append(f"The combination of inputs is farther from the database frames than 99 percent of the test "
                        f"frames of the paper (distance {self.domain['distance']:.2f}, limit {self.domain['limit']:.2f}).")
        return warn

    def _mark_field(self, field=None):
        """Red border on the input field that is invalid (None: all borders normal)."""
        for k, w in self.entries.items():
            w.configure(border_color=T.FAIL if k == field else self.entry_border)

    def _show_invalid(self, field: str, label: str, problem: str):
        """No valid prediction: clear every result of the previous prediction, disable the export and say which field
        is invalid."""
        self.result = None
        self.screen_rows = self.range_rows = self.domain = None
        self.invalid = f'{label[0].upper()}{label[1:]}: {problem}.'
        self._mark_field(field)
        self.status.configure(text=f'Invalid input: {label}', text_color=T.FAIL)
        for lab in self.der_labels.values():
            lab.configure(text=T.NO_VALUE)
        self.range_label.configure(text=INVALID_HEAD, text_color=T.FAIL)
        for lab in [*self.screen_labels, self.domain_label]:
            lab.configure(text=T.NO_VALUE, text_color=T.MUTED)
        for h in HAZARDS:
            self.state_cells[h].configure(text=T.NO_VALUE, text_color=T.TEXT)
        for lab in self.cells.values():
            lab.configure(text=T.NO_VALUE)
        self._set_warnings([f'{INVALID_HEAD} {self.invalid}'], color=T.FAIL)
        self._plot_empty()
        self.btn_export.configure(state='disabled')
        self._fit_left()

    def update_all(self):
        try:
            f = self.frame_input()
        except InputError as exc:
            self._show_invalid(exc.field, exc.label, exc.problem)
            return
        try:
            with np.errstate(all='ignore'):             # absurd but valid inputs: non-finite output is reported below
                res = predict_frame(self.model, f)
            finite = all(math.isfinite(x) for h in HAZARDS for x in res.values[h].values())
        except (ArithmeticError, ValueError):
            finite = False
        if not finite:
            self._show_invalid('', 'the inputs', 'the values are too large or too small for the models')
            return
        self.invalid = None
        self._mark_field(None)
        self.btn_export.configure(state='normal')
        self.result = res
        self.screen_rows = screens(f)
        self.range_rows = range_check(f, self.spec['realized_ranges'], res.derived)
        self.domain = nearest_distance(f, res.derived)
        der = res.derived
        self.der_labels['Htot'].configure(text=f"{der['Htot']:.2f}")
        self.der_labels['B_tot'].configure(text=f"{der['B_tot']:.2f}")
        self.der_labels['M_building'].configure(text=f"{der['M_building']:.1f}")
        self.der_labels['W'].configure(text=f"{res.extra['DD-2']['W']:,.0f}")
        self.der_labels['col'].configure(text=f"{f.col_profile}: {der['d_col']:.0f} / {der['bf_col']:.0f} / "
                                              f"{der['tf_col']:g} / {der['tw_col']:g}")
        self.der_labels['beam'].configure(text=f"{f.beam_profile}: {der['d_beam']:.0f} / {der['bf_beam']:.0f} / "
                                               f"{der['tf_beam']:g} / {der['tw_beam']:g}")
        outside = [r for r in self.range_rows if not r['inside']]
        if outside:
            self.range_label.configure(text='Outside the Table 2 ranges: ' + ', '.join(
                T.SYMBOLS[r['key']][0] + T.SYMBOLS[r['key']][1] for r in outside), text_color=T.FAIL)
        else:
            self.range_label.configure(text='All inputs inside the Table 2 ranges', text_color=T.PASS)
        for lab, s in zip(self.screen_labels, self.screen_rows):
            txt = s['value'] if s['key'].startswith('duct') and s['passed'] else ('pass' if s['passed'] else 'fail')
            lab.configure(text=txt, text_color=T.PASS if s['passed'] else T.FAIL)
        dm = self.domain
        self.domain_label.configure(text=f"{dm['distance']:.2f} {'≤' if dm['inside'] else '>'} {dm['limit']:.2f}",
                                    text_color=T.PASS if dm['inside'] else T.FAIL)
        for h in HAZARDS:
            st = res.state[h]
            mark = (' ' + T.FLAG_MARK) if (res.beyond_peak_warning[h] or res.low_confidence[h]) else ''
            self.state_cells[h].configure(text=st + mark, text_color=T.STATE_TEXT_COLORS[st])
            v = res.values[h]
            for t in TARGETS:
                self.cells[(t, h)].configure(text=T.fmt(t, v[t]))
            for k in RATIOS:
                self.cells[(k, h)].configure(text=T.fmt(k, res.ratios[h][k]))
        warn = self.warnings(res)
        self._set_warnings(warn)
        self.status.configure(text='')
        self._plot_prob(res)
        self._plot(res)
        self._fit_left()

    def _set_warnings(self, warn: list, color=None):
        self.warn_box.configure(state='normal', text_color=color or (T.WARN if warn else T.PASS))
        self.warn_box.delete('1.0', 'end')
        self.warn_box.insert('1.0', ' '.join(warn) if warn else NO_WARNING)
        self.warn_box.configure(state='disabled')
        self.warn_box.yview_moveto(0.0)

    def warning_text(self) -> str:
        """The text of the warning box."""
        return self.warn_box.get('1.0', 'end').strip()

    def _plot_prob(self, res):
        sz = T.SIZE_TEXT
        for ax, h in zip(self.ax_p, HAZARDS):
            ax.clear()
            ax.set_axis_on()
            p = [res.prob[h][s] for s in STATES]
            y = list(range(len(STATES)))[::-1]
            ax.barh(y, p, color=[T.STATE_COLORS[s] for s in STATES], height=0.68)
            for yi, pi in zip(y, p):
                ax.text(min(pi, 1.0) + 0.02, yi, f'{pi:.2f}', va='center', ha='left', fontsize=sz, color=T.TEXT)
            ax.set_yticks(y)
            ax.set_yticklabels(STATES, fontsize=sz, color=T.TEXT)
            ax.axvline(self.model.threshold, color=T.MUTED, ls='--', lw=1.0, zorder=0)
            ax.set_xlim(0, 1.28)
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_xticklabels(['0', '0.5', '1'], fontsize=sz, color=T.TEXT)
            ax.tick_params(axis='both', labelsize=sz, length=3, labelcolor=T.TEXT)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            st = res.state[h]
            # full state name; the short name with the flag when the prediction has low confidence (the title fits)
            title = f'{h}: {st} (low confidence)' if res.low_confidence[h] else f'{h}: {T.STATE_NAMES[st]}'
            ax.set_title(title, fontsize=sz, color=T.STATE_TEXT_COLORS[st], fontweight='bold', loc='left', pad=4, x=-0.12)
        self.ax_p[1].set_xlabel('Probability (dashed: threshold)', fontsize=sz, color=T.TEXT)
        self.fig_p.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.12, hspace=0.62)
        self.canvas_p.draw()

    def _plot_empty(self):
        """Both figures without a prediction: a note instead of the previous results."""
        sz = T.SIZE_TEXT
        for old in list(self.fig.legends):
            old.remove()
        self.curve_lines, self.target_markers = {}, {}
        for ax, fig in [(a, self.fig_p) for a in self.ax_p] + [(self.ax, self.fig)]:
            ax.clear()
            ax.set_axis_off()
        self.ax_p[0].text(0.5, 0.5, 'No valid prediction', transform=self.ax_p[0].transAxes, ha='center', va='center',
                          fontsize=sz, color=T.MUTED)
        self.ax.text(0.5, 0.5, 'No valid prediction: correct the input marked above', transform=self.ax.transAxes,
                     ha='center', va='center', fontsize=sz, color=T.MUTED)
        self.fig.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.1)
        self.canvas_p.draw()
        self.canvas.draw()

    def _plot(self, res):
        ax = self.ax
        ax.clear()
        ax.set_axis_on()
        sz = T.SIZE_TEXT
        mk = {'yield': 'o', 'peak': 's', 'ultimate': 'D'}
        self.curve_lines, self.target_markers = {}, {}
        for h, ls in (('DD-2', '--'), ('DD-1', ':')):
            pts, _, _ = curve_points(res.values[h])
            c = T.HAZARD_COLORS[h]
            self.curve_lines[h], = ax.plot([p[0] * 1000 for p in pts], [p[1] for p in pts], ls, color=c, lw=1.8,
                                           zorder=1)
        for h, filled, ms, z in (('DD-1', False, 15, 2), ('DD-2', True, 9, 3)):
            v, c = res.values[h], T.HAZARD_COLORS[h]
            for name, d, V in (('yield', v['dy'], v['Vy']), ('peak', v['dmax'], v['Vmax']),
                               ('ultimate', v['du'], 0.8 * v['Vmax'])):
                ax.plot(d * 1000, V, mk[name], ms=ms, mfc=c if filled else 'none', mec=c, mew=1.6, zorder=z)
        for h, m in (('DD-2', '^'), ('DD-1', 'v')):
            v, c = res.values[h], T.HAZARD_COLORS[h]
            self.target_markers[h], = ax.plot(v['dt'] * 1000, v['V_at_dt'], m, ms=12, mfc=c, mec=c, zorder=4)
        ax.set_xlabel('Roof displacement [mm]', fontsize=sz, color=T.TEXT)
        ax.set_ylabel('Base shear [kN]', fontsize=sz, color=T.TEXT)
        ax.tick_params(labelsize=sz, labelcolor=T.TEXT)
        dmax_all = max(max(res.values[h]['du'], res.values[h]['dt']) for h in HAZARDS) * 1000
        vtop = max(max(res.values[h][t] for t in ('Vmax', 'Vy', 'V_at_dt')) for h in HAZARDS)
        ax.set_xlim(0, 1.06 * dmax_all)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(True, ls='--', lw=0.6, alpha=0.5)
        handles = [Line2D([], [], ls='', marker='o', ms=9, color='0.25', label='yield'),
                   Line2D([], [], ls='', marker='s', ms=9, color='0.25', label='peak'),
                   Line2D([], [], ls='', marker='D', ms=8, color='0.25', label='ultimate'),
                   Line2D([], [], ls='', marker='^', ms=11, color=T.HAZARD_COLORS['DD-2'], label='target DD-2'),
                   Line2D([], [], ls='', marker='v', ms=11, color=T.HAZARD_COLORS['DD-1'], label='target DD-1'),
                   Line2D([], [], ls='', marker='o', ms=13, mfc='none', mec=T.HAZARD_COLORS['DD-1'], mew=1.6,
                          label='DD-1 points')]
        both = tuple(Line2D([], [], ls=ls, lw=1.8, color=T.HAZARD_COLORS[h]) for h, ls in (('DD-2', '--'),
                                                                                           ('DD-1', ':')))
        for old in list(self.fig.legends):
            old.remove()
        self.marker_legend = self.fig.legend(handles=handles, fontsize=sz, loc='upper right', ncol=1, frameon=True,
                                             framealpha=0.95, handletextpad=0.3, borderpad=0.3, labelspacing=0.25,
                                             borderaxespad=0.3, labelcolor=T.TEXT)
        self.curve_legend = ax.legend(
            [both], [CURVE_LEGEND.replace(' through', '\nthrough').replace(' (not', '\n(not')],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)}, fontsize=sz, loc='upper left', frameon=True,
            framealpha=0.95, handlelength=2.6, handletextpad=0.4, borderpad=0.3, labelcolor=T.TEXT)
        self._fit_layout(ax, vtop)
        self.canvas.draw()

    def _fit_layout(self, ax, vtop):
        """Axes left of the marker legend (its width is reserved); the y range puts the highest point, padded by half
        the largest marker and 2 px, below the curve legend. The layout is computed last, with the final tick labels,
        and the range is iterated until it no longer changes."""
        r = self.fig.canvas.get_renderer()
        pad = 0.5 * 15 * self.fig.dpi / 72.0 + 2.0
        w = self.marker_legend.get_window_extent(r).width
        ax.set_ylim(0, 1.6 * vtop)
        for _ in range(8):
            self.fig.tight_layout(pad=0.4, rect=(0.0, 0.0, 1.0 - (w + 8.0) / self.fig.bbox.width, 1.0))
            box = self.curve_legend.get_window_extent(r)
            free = max(box.y0 - ax.bbox.y0 - pad, 0.25 * ax.bbox.height)
            top = vtop * ax.bbox.height / free
            if abs(top - ax.get_ylim()[1]) <= 1e-3 * top:
                break
            ax.set_ylim(0, top)

    # ------------------------------------------------------------------ export
    def export_rows(self) -> list:
        """Rows of the CSV export; empty without a valid prediction (nothing is written)."""
        res = self.result
        if res is None:
            return []
        rows = [['section', 'quantity', 'hazard', 'value', 'unit', 'note']]
        for k, v in res.frame.as_dict().items():
            rows.append(['input', k, '', v, '', ''])
        for k, v in res.derived.items():
            rows.append(['derived input', k, '', v, '', ''])
        for h in HAZARDS:
            for k, u in (('W', 'kN'), ('SDS', 'g'), ('SD1', 'g'), ('Sa_T1', 'g'), ('Sde_T1', 'm')):
                note = {'Sa_T1': 'at the predicted T1', 'Sde_T1': 'at the predicted T1', 'W': 'ratio r_W only'}.get(k, '')
                rows.append(['derived input', k, h, res.extra[h][k], u, note])
        thr = self.model.threshold
        for h in HAZARDS:
            v = res.values[h]
            for t in ('Vy', 'dy', 'Vmax', 'dmax', 'du', 'T1'):
                rows.append(['capacity module', t, h, v[t], UNITS_SI[t], 'mean of 25 networks'])
            rows.append(['capacity module', 'c', h, res.extra[h]['c'], '', 'mean of 25 networks; dt = c Sde(T1)'])
            rows.append(['target', 'dt', h, v['dt'], 'm', 'c Sde(T1)'])
            rows.append(['target', 'V_at_dt', h, v['V_at_dt'], 'kN',
                         'curve (0,0)-(dy,Vy)-(dmax,Vmax)-(du,0.8Vmax), same slope beyond du, not below zero'])
            for k in RATIOS:
                rows.append(['demand ratio', k, h, res.ratios[h][k], '', RATIO_NOTE])
            for s in STATES:
                rows.append(['class probability', s, h, res.prob[h][s], '', T.STATE_NAMES[s]])
            rows.append(['predicted state', res.state[h], h, T.STATE_NAMES[res.state[h]], '', ''])
            rows.append(['flag', 'beyond-peak estimate', h, res.beyond_peak[h], '', 'dt > dmax'])
            rows.append(['flag', 'beyond-peak warning', h, res.beyond_peak_warning[h], '',
                         'beyond-peak estimate and predicted state not C'])
            rows.append(['flag', 'low confidence', h, res.low_confidence[h], '',
                         f"largest probability {res.extra[h]['max_probability']!r}; threshold {thr!r}"])
        for s in self.screen_rows:
            rows.append(['screen', s['name'], '', 'pass' if s['passed'] else 'fail', s['value'],
                         f"{s['criterion']}; limit {s['limit']}"])
        dm = self.domain
        rows.append(['domain check', 'distance to the nearest database frame', '', dm['distance'],
                     'pass' if dm['inside'] else 'fail',
                     f"standardized frame inputs; limit {dm['limit']} = 99th percentile of the test frames of the paper"])
        for name, crit in NOT_CHECKED:
            rows.append(['screen', name, '', 'not checked', '', crit])
        for r in self.range_rows:
            rows.append(['range check', r['key'], '', r['value'], 'inside' if r['inside'] else 'outside',
                         f"Table 2 range {r['lo']} to {r['hi']}"])
        for w in self.warnings(res):
            rows.append(['warning', w, '', '', '', ''])
        rows.append(['note', NOTE, '', '', '', ''])
        rows.append(['note', LABEL_NOTE, '', '', '', ''])
        rows.append(['models', 'single-stage classifier of the paper (soft vote of five networks); capacity module '
                     '(mean of 25 networks per quantity)', '', self.model.gate, '', f'{APP_TITLE} {APP_VERSION}'])
        return rows

    def show_help(self):
        """Help window: what the tool returns, the models, the warnings, the label definition and the scope."""
        win = ctk.CTkToplevel(self)
        win.title(f'{APP_TITLE}: help')
        left, top, aw, ah = self._work_area()
        sc = self._get_window_scaling()
        win.geometry(f'{min(900, int((aw - 40) / sc))}x{min(700, int((ah - 80) / sc))}')
        box = ctk.CTkTextbox(win, font=T.font(T.SIZE_TEXT - 3), wrap='word', fg_color=T.PANEL, text_color=T.TEXT)
        box.pack(fill='both', expand=True, padx=PAD, pady=PAD)
        box.insert('1.0', help_text())
        box.configure(state='disabled')
        self.help_window = win
        return win

    def export_csv(self, path) -> bool:
        """Write the CSV of the inputs that are in the fields now. The fields are read again first (update_all), so the file
        never belongs to other inputs than the ones shown; False (and no file) if they give no valid prediction."""
        self.update_all()
        rows = self.export_rows()
        if not rows:
            return False
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerows(rows)
        return True

    def export_dialog(self):
        self.update_all()                           # a field changed without Return or leaving it: read it before the dialog
        if self.result is None:
            self.status.configure(text='No valid prediction to export.', text_color=T.FAIL)
            return
        p = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')],
                                         initialfile='steel_frame_performance_state.csv')
        if p and self.export_csv(p):
            self.status.configure(text='Results written to CSV.', text_color=T.PASS)

FIXTURE = APP_DIR / 'tests' / 'fixtures' / 'gui_fixture.csv.gz'
FRAME_FIELDS = ('n_story', 'n_bay', 'L_bay', 'h1', 'h_typ', 'G_line', 'Q_line', 'grade', 'soil', 'col_profile',
                'beam_profile')


def self_test(out_path: str) -> None:
    """python app.py --self-test out.json: no window. Predicts every frame of the test rows of the fixture from its raw
    inputs with the predictor of the tool and writes the states and class probabilities of both hazard levels."""
    import gzip
    import json
    model, frames = Predictor(), {}
    with gzip.open(FIXTURE, 'rt', encoding='utf-8', newline='') as fh:
        for r in csv.DictReader(fh):
            if r['test_row'] == '1' and r['frame_id'] not in frames:
                conv = {'n_story': int, 'n_bay': int, 'L_bay': float, 'h1': float, 'h_typ': float, 'G_line': float,
                        'Q_line': float}
                frames[r['frame_id']] = FrameInput(**{k: conv.get(k, str)(r[k]) for k in FRAME_FIELDS})
    res = {}
    for fid, f in frames.items():
        p = predict_frame(model, f)
        res[fid] = {h: {'state': p.state[h], 'prob': [p.prob[h][s] for s in STATES]} for h in HAZARDS}
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump({'states': STATES, 'frames': res}, fh, indent=1)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--self-test':
        self_test(sys.argv[2])
    else:
        App().mainloop()
