"""Colours, fonts and the notation of the GUI.

Font sizes are in logical pixels (CustomTkinter scales them with the window). The smallest text is 21 px in a window of
1,200 px: a screenshot of the full window placed at 6.29 in keeps every text at 7.9 pt or more (the paper figure minimum
is 7.85 pt printed). Subscripts are drawn at 75 % of their symbol, as mathtext does in the paper figures.
State colours: one colour per performance state (STATE_COLORS: bars and markers; STATE_TEXT_COLORS: the same hues,
darkened where needed so that the state names reach a contrast of 4.5:1 as text). Every text and background pair of the
window is at least 4.5:1 (WCAG 2.1, normal text); tests/test_contrast.py reads the colours from the live widgets.
"""
BG = '#F4F6F9'
PANEL = '#FFFFFF'
BORDER = '#D5DAE1'
HEAD = '#1F3A5F'           # table header fill
TEXT = '#1B1F24'
MUTED = '#475569'          # secondary (grey) text and grey buttons
PASS = '#2E7D32'
FAIL = '#C62828'
WARN = '#9C5A00'
FAMILY = 'Arial'

SIZE_TITLE = 25
SIZE_HEAD = 23
SIZE_TEXT = 21
SUB_RATIO = 0.75
WINDOW = (1200, 1000)      # design size in logical px; on a smaller screen the window opens at the size that fits
MIN_WINDOW = (640, 400)    # smallest window in logical px; the content scrolls when it does not fit

# header and buttons (logical px)
HEAD_TOP = 10
BTN_HEIGHT = 36
BTN_GAP = 8
TITLE_GAP = 28             # least space between the title and the button group
PRIMARY = '#1F5FA8'        # Predict button
PRIMARY_HOVER = '#174A82'
ON_PRIMARY = '#FFFFFF'
MUTED_HOVER = '#334155'    # grey buttons
MENU = '#2868A5'           # drop-down menus
MENU_BUTTON = '#1F5FA8'
MENU_HOVER = '#174A82'
ON_MENU = '#FFFFFF'
DROPDOWN_HOVER = '#DCE8F5'
ROW_ALT = '#F2F4F7'        # table rows
STATE_ROW = '#E9EDF2'
DISABLED_TEXT = '#CBD5E1'  # text of a disabled button (not subject to the contrast rule)

STATES = ['IO', 'LS', 'CP', 'C']
STATE_NAMES = {'IO': 'Immediate Occupancy', 'LS': 'Life Safety', 'CP': 'Collapse Prevention', 'C': 'Collapse'}
STATE_COLORS = {'IO': '#1F5FA8', 'LS': '#187440', 'CP': '#D07A00', 'C': '#B31B1B'}           # bars and markers
STATE_TEXT_COLORS = {'IO': '#1F5FA8', 'LS': '#187440', 'CP': '#9A5500', 'C': '#B31B1B'}      # state names as text
HAZARD_COLORS = {'DD-2': '#1B1B1B', 'DD-1': '#7B4FA0'}      # curves and target markers (not state colours)

# symbol: (base, subscript, unit, base italic, subscript italic); displacements in mm in the GUI
SYMBOLS = {
    'n_story': ('N', 'story', '', True, False), 'n_bay': ('N', 'bay', '', True, False),
    'L_bay': ('L', 'bay', 'm', True, False), 'h1': ('h', '1', 'm', True, False),
    'h_typ': ('h', 'typ', 'm', True, False), 'Htot': ('H', 'tot', 'm', True, False),
    'B_tot': ('B', 'tot', 'm', True, False), 'G_line': ('G', '', 'kN/m', True, False),
    'Q_line': ('Q', '', 'kN/m', True, False), 'M_building': ('M', '', 't', True, False),
    'W': ('W', '', 'kN', True, False),
    'd_col': ('d', 'column', 'mm', True, False), 'bf_col': ('b', 'column', 'mm', True, False),
    'tf_col': ('t', 'f,column', 'mm', True, False), 'tw_col': ('t', 'w,column', 'mm', True, False),
    'd_beam': ('d', 'beam', 'mm', True, False), 'bf_beam': ('b', 'beam', 'mm', True, False),
    'tf_beam': ('t', 'f,beam', 'mm', True, False), 'tw_beam': ('t', 'w,beam', 'mm', True, False),
    'Vy': ('V', 'y', 'kN', True, True), 'dy': ('δ', 'y', 'mm', True, True), 'Vmax': ('V', 'max', 'kN', True, False),
    'dmax': ('δ', 'max', 'mm', True, False), 'V_at_dt': ('V', 'δt', 'kN', True, True), 'dt': ('δ', 't', 'mm', True, True),
    'du': ('δ', 'u', 'mm', True, True), 'T1': ('T', '1', 's', True, False),
    'theta_t': ('θ', 't', '', True, True), 'DCR_delta': ('DCR', 'δ', '', False, True), 'mu_d': ('μ', 'd', '', True, True),
    'V_at_dt_over_Vmax': ('r', 'V', '', True, True), 'Vy_over_W_Sa': ('r', 'W', '', True, True),
}
DISPLAY_SCALE = {'dy': 1000.0, 'dmax': 1000.0, 'dt': 1000.0, 'du': 1000.0}     # m -> mm
DECIMALS = {'Vy': 0, 'Vmax': 0, 'V_at_dt': 0, 'dy': 1, 'dmax': 1, 'dt': 1, 'du': 1, 'T1': 3,
            'theta_t': 4, 'DCR_delta': 3, 'mu_d': 2, 'V_at_dt_over_Vmax': 3, 'Vy_over_W_Sa': 3}
FLAG_MARK = '⚠'        # next to the state when the beyond-peak warning or the low-confidence flag is raised
NO_VALUE = '–'          # a cell without a valid prediction


def font(size=SIZE_TEXT, weight='normal'):
    import customtkinter as ctk
    return ctk.CTkFont(family=FAMILY, size=size, weight=weight)


def fmt(t: str, v: float) -> str:
    return f'{v * DISPLAY_SCALE.get(t, 1.0):,.{DECIMALS[t]}f}'


def _lin(c: int) -> float:
    x = c / 255.0
    return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4


def luminance(hex_colour: str) -> float:
    """Relative luminance of '#RRGGBB' (WCAG 2.1)."""
    h = hex_colour.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(fg: str, bg: str) -> float:
    """WCAG contrast ratio of two '#RRGGBB' colours."""
    a, b = luminance(fg), luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)
