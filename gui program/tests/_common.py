"""Shared helpers of the GUI tests: the data the tests need and the frame inputs of its rows.

Data sources:
- frame records: the dataset of the paper when its path is given in the environment variable GUI_DATASET (project
  folder; SOURCE = 'dataset'; every frame, 103,593), otherwise the frame records of the fixture
  tests/fixtures/gui_fixture.csv.gz (SOURCE = 'fixture': the test frames of the fixture and 200 training frames);
- test records: always the fixture: 500 rows (250 test frames, both hazard levels) with the inputs and the test
  predictions of the paper (class probabilities, state, capacity quantities, delta_t, flags). All 62,152 test
  analyses are checked by the acceptance check of the release (model_metadata.json, export_check).
The fixture copies the text of the dataset cells, so both sources give the same numbers (checked when the fixture was written).
 The scikit-learn pickles of the models are not part of the package; the test that reads them runs only when the
environment variable GUI_MODELS gives their folder (and GUI_MODEL_CODE the folder of the research module that defines the classes in the pickles) and skips elsewhere.
"""
from __future__ import annotations

import os
import sys
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np

GUI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUI_DIR))
DATA = Path(os.environ['GUI_DATASET']) if os.environ.get('GUI_DATASET') else None
FIXTURE = GUI_DIR / 'tests' / 'fixtures' / 'gui_fixture.csv.gz'
MODELS = Path(os.environ['GUI_MODELS']) if os.environ.get('GUI_MODELS') else None
MODEL_CODE = Path(os.environ['GUI_MODEL_CODE']) if os.environ.get('GUI_MODEL_CODE') else None
SOURCE = 'dataset' if (DATA is not None and DATA.exists()) else 'fixture'
CAP_TARGETS = ['Vy', 'dy', 'Vmax', 'dmax', 'du', 'T1', 'c']
STATES = ['IO', 'LS', 'CP', 'C']
OLD_INPUTS = ['n_story', 'n_bay', 'L_bay', 'h1', 'h_typ', 'Htot', 'B_tot', 'G_line', 'Q_line', 'M_building', 'grade_ord',
              'soil_ord', 'd_col', 'bf_col', 'tf_col', 'tw_col', 'd_beam', 'bf_beam', 'tf_beam', 'tw_beam', 'hazard_ord']
EXP_FLOAT = [f'exp_P_{s}' for s in STATES] + [f'exp_{t}' for t in CAP_TARGETS] + ['exp_dt']
EXP_BOOL = ['exp_beyond_peak', 'exp_beyond_peak_warning', 'exp_low_confidence']
SKIP_SKLEARN = 'the scikit-learn pickles of the models are not part of the package (set GUI_MODELS and GUI_MODEL_CODE)'
N_FRAMES = 103593


class Skip(unittest.SkipTest):
    """A test that cannot run in this copy of the GUI (run_all.py reports it as SKIP)."""


@lru_cache(maxsize=1)
def _fixture():
    import pandas as pd
    conv = {c: (lambda s: float(s) if s else np.nan) for c in EXP_FLOAT}
    conv.update({c: (lambda s: s == 'True') for c in EXP_BOOL})
    return pd.read_csv(FIXTURE, keep_default_na=False, float_precision='round_trip',
                       dtype={'exp_state': str, 'duct_system': str}, converters=conv)


@lru_cache(maxsize=1)
def frames():
    """One record per frame (the DD-2 row, rows in model_id order)."""
    import pandas as pd
    if SOURCE == 'dataset':
        df = pd.read_csv(DATA, float_precision='round_trip', low_memory=False).sort_values('model_id')
        return df[df['hazard_level'] == 'DD-2'].reset_index(drop=True)
    f = _fixture()
    return f[f['hazard_level'] == 'DD-2'].sort_values('model_id').reset_index(drop=True)


@lru_cache(maxsize=1)
def fixture_rows():
    """The test records of the fixture (both hazard levels of each frame), with the predictions of the paper."""
    f = _fixture()
    return f[f['test_row'] == 1].reset_index(drop=True)


def notebook_W(r) -> np.ndarray:
    """Seismic weight of the ratio r_W as the classification notebook forms it from the dataset columns."""
    return ((r['G_line'].astype(float) + 0.30 * r['Q_line'].astype(float)) * r['B_tot'].astype(float)
            * r['n_story'].astype(float)).values


def frame_of(row):
    from core.frame import FrameInput
    return FrameInput(n_story=int(row['n_story']), n_bay=int(row['n_bay']), L_bay=float(row['L_bay']),
                      h1=float(row['h1']), h_typ=float(row['h_typ']), G_line=float(row['G_line']),
                      Q_line=float(row['Q_line']), grade=str(row['grade']), soil=str(row['soil']),
                      col_profile=str(row['col_profile']), beam_profile=str(row['beam_profile']))


def rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def default_frame():
    from core.frame import FrameInput, spec
    d = spec()['default']
    return FrameInput(**{k: d[k] for k in ('n_story', 'n_bay', 'L_bay', 'h1', 'h_typ', 'G_line', 'Q_line', 'grade',
                                           'soil', 'col_profile', 'beam_profile')})


# ---------------------------------------------------------------------------------------- window helpers (GUI tests)
def invisible_app(usable_area=None):
    """The GUI window mapped but fully transparent (a withdrawn window has no geometry), so that widget geometry can be
    read. usable_area: (width, height) in pixels of the screen area the window may use (window-size simulation)."""
    from app import App
    app = App(hidden=True, usable_area=usable_area)
    app.attributes('-alpha', 0.0)
    app.deiconify()
    app.update_idletasks()
    app.update()
    return app


def set_display_scaling(target: float):
    """Simulate a Windows display scaling of `target` (1.0, 1.25, 1.5): customtkinter widget and window scaling are set
    so that the effective scaling (DPI of this machine times the user factor) equals target."""
    import customtkinter as ctk
    from customtkinter.windows.widgets.scaling import ScalingTracker
    probe = ctk.CTk()
    probe.withdraw()
    base = ScalingTracker.get_window_dpi_scaling(probe)
    probe.destroy()
    ctk.set_widget_scaling(target / base)
    ctk.set_window_scaling(target / base)
    return base


def reset_display_scaling():
    import customtkinter as ctk
    ctk.set_widget_scaling(1.0)
    ctk.set_window_scaling(1.0)
