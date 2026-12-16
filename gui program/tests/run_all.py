"""Runs every GUI test and writes tests/TEST_REPORT.md (plain scripts). A test that raises unittest.SkipTest (the
scikit-learn comparison where the pipelines are absent, tests/_common.py) is reported as SKIP; the run passes when no
test fails.
Run: python tests/run_all.py (set GUI_DATASET to the dataset for the checks over every frame)
"""
import importlib
import platform
import sys
import time
import traceback
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODULES = ['test_models', 'test_prediction', 'test_frame', 'test_validity', 'test_domain', 'test_gui_headless',
           'test_input_validation', 'test_window', 'test_contrast']


def main():
    rows, ok_all = [], True
    for mod in MODULES:
        m = importlib.import_module(mod)
        names = [n for n in vars(m) if n.startswith('test_') and callable(getattr(m, n))
                 and getattr(getattr(m, n), '__module__', '') == mod]
        for name in names:
            t0 = time.time()
            try:
                info = getattr(m, name)()
                rows.append((mod, name, 'PASS', time.time() - t0, info))
            except unittest.SkipTest as exc:
                rows.append((mod, name, 'SKIP', time.time() - t0, str(exc)))
            except Exception:
                ok_all = False
                rows.append((mod, name, 'FAIL', time.time() - t0, traceback.format_exc(limit=3)))
    import customtkinter
    import numpy
    from _common import SOURCE
    L = [f'# GUI tests ({time.strftime("%Y-%m-%d")})', '',
         f'Python {platform.python_version()}, numpy {numpy.__version__}, customtkinter {customtkinter.__version__}; '
         f'frame records from: {SOURCE}; test records from: fixture (tests/_common.py).', '',
         '| Module | Test | Result | Time [s] | Details |', '|---|---|---|---|---|']
    for mod, name, res, dt, info in rows:
        L.append(f'| {mod} | {name} | {res} | {dt:.1f} | {str(info).replace("|", "/").replace(chr(10), " ")} |')
    n_pass, n_skip = sum(r[2] == 'PASS' for r in rows), sum(r[2] == 'SKIP' for r in rows)
    L += ['', f'**ALL TESTS PASSED: {ok_all}** ({n_pass} passed, {n_skip} skipped, {len(rows) - n_pass - n_skip} failed; '
              f'{len(rows)} tests)']
    (HERE / 'TEST_REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    return ok_all


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
