"""Window capture of the GUI for the paper figure and the tests.

Primary method: user32.PrintWindow(hwnd, hdc, PW_CLIENTONLY | PW_RENDERFULLCONTENT) into a memory bitmap (for a window
larger than the screen, Tk paints only the part on the screen: the window is moved and the parts are joined,
print_window_tiled). The window
renders itself into the bitmap; the screen is not read, so the capture does not depend on the visible desktop (a
locked screen or a covered window). Fallback: PIL.ImageGrab of the client area (needs the visible desktop). Both results
are checked: an image counts only if it is not blank (grey-level standard deviation above 10 and more than 5 % of the
pixels darker than 240).
The window is built at its design size (the usable screen area is not applied) and scaled (fonts and widgets together,
so the ratio of text size to window width is unchanged) until the client area is at least width_px wide (default 2,520
px = 2.1 times the design width of 1,200): placed at 6.29 in, the figure then has 400 dpi.

    python tests/screenshot.py [out.png] [width_px]   # default example with results (docs/gui_main.png, 2520)
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as W
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

GUI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUI_DIR))


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [('biSize', W.DWORD), ('biWidth', W.LONG), ('biHeight', W.LONG), ('biPlanes', W.WORD),
                ('biBitCount', W.WORD), ('biCompression', W.DWORD), ('biSizeImage', W.DWORD),
                ('biXPelsPerMeter', W.LONG), ('biYPelsPerMeter', W.LONG), ('biClrUsed', W.DWORD),
                ('biClrImportant', W.DWORD)]


def blank_stats(img: Image.Image) -> dict:
    g = np.asarray(img.convert('L'), dtype=float)
    return dict(std=float(g.std()), dark_share=float((g < 240).mean()), size=img.size)


def is_valid(img) -> bool:
    if img is None:
        return False
    s = blank_stats(img)
    return s['std'] > 10 and s['dark_share'] > 0.05


def settle(app, n=8, dt=0.2):
    for _ in range(n):
        app.update_idletasks()
        app.update()
        time.sleep(dt)


def print_window(app) -> Image.Image | None:
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    user32.GetAncestor.restype = W.HWND
    hwnd = user32.GetAncestor(W.HWND(app.winfo_id()), 2)          # GA_ROOT: the top-level window
    rc = W.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    w, h = rc.right - rc.left, rc.bottom - rc.top
    if w <= 0 or h <= 0:
        return None
    hdc = user32.GetDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mdc, bmp)
    ok = user32.PrintWindow(hwnd, mdc, 3)                          # PW_CLIENTONLY | PW_RENDERFULLCONTENT
    bih = BITMAPINFOHEADER()
    bih.biSize, bih.biWidth, bih.biHeight = ctypes.sizeof(BITMAPINFOHEADER), w, -h
    bih.biPlanes, bih.biBitCount, bih.biCompression = 1, 32, 0
    buf = ctypes.create_string_buffer(w * h * 4)
    lines = gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bih), 0)
    gdi32.SelectObject(mdc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, hdc)
    if not ok or lines != h:
        return None
    return Image.frombuffer('RGBA', (w, h), buf.raw, 'raw', 'BGRA', 0, 1).convert('RGB')


def screen_grab(app) -> Image.Image | None:
    from PIL import ImageGrab
    app.attributes('-topmost', True)
    app.lift()
    settle(app, 4)
    user32 = ctypes.windll.user32
    user32.GetAncestor.restype = W.HWND
    hwnd = user32.GetAncestor(W.HWND(app.winfo_id()), 2)
    rc = W.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = W.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    img = ImageGrab.grab(bbox=(pt.x, pt.y, pt.x + rc.right, pt.y + rc.bottom), all_screens=True)
    app.attributes('-topmost', False)
    return img


def client_on_screen(app):
    """Client size, client origin on the screen and screen size, in the pixels of this process."""
    user32 = ctypes.windll.user32
    user32.GetAncestor.restype = W.HWND
    hwnd = user32.GetAncestor(W.HWND(app.winfo_id()), 2)
    rc = W.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = W.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return (rc.right, rc.bottom), (pt.x, pt.y), (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))


def print_window_tiled(app) -> Image.Image | None:
    """PrintWindow of a window larger than the screen: Tk paints only the part of the window that lies on the screen,
    so the window is moved (also to negative coordinates) until every part of the client area has been on the screen,
    and the parts captured while on the screen are joined. The content is static (no animation), so the parts agree."""
    (w, h), (sx, sy), (scw, sch) = client_on_screen(app)
    if w <= scw - sx and h <= sch - sy:
        return print_window(app)
    canvas = Image.new('RGB', (w, h), 'white')
    covered = np.zeros((h, w), bool)
    wx0, wy0 = app.winfo_rootx() - sx, app.winfo_rooty() - sy          # window frame offset of the client origin
    step_x, step_y = max(scw - 40, 200), max(sch - 120, 200)
    for cy in range(0, h, step_y):
        for cx in range(0, w, step_x):
            app.geometry(f'+{-cx}+{-cy}')
            settle(app, 6, 0.25)
            (w2, h2), (sx2, sy2), _ = client_on_screen(app)
            img = print_window(app)
            if img is None:
                continue
            x0, y0 = max(0, -sx2), max(0, -sy2)
            x1, y1 = min(w2, scw - sx2), min(h2, sch - sy2)
            if x1 > x0 and y1 > y0:
                canvas.paste(img.crop((x0, y0, x1, y1)), (x0, y0))
                covered[y0:y1, x0:x1] = True
    app.geometry('+0+0')
    settle(app, 2)
    return canvas if covered.all() else None


def capture(app, path: Path) -> dict:
    """Capture the client area; returns a record with the method used and the blank statistics."""
    settle(app)
    rec = dict(path=str(path))
    (w, h), (sx, sy), (scw, sch) = client_on_screen(app)
    rec['client'], rec['screen'] = (w, h), (scw, sch)
    if w <= scw - sx and h <= sch - sy:
        img = print_window(app)
        method = 'PrintWindow (PW_CLIENTONLY | PW_RENDERFULLCONTENT)'
    else:
        img = print_window_tiled(app)
        method = 'PrintWindow of the parts on the screen, window moved and parts joined (window larger than the screen)'
    rec['printwindow'] = blank_stats(img) if img is not None else None
    if not is_valid(img):
        img = screen_grab(app)
        rec['screengrab'] = blank_stats(img) if img is not None else None
        method = 'ImageGrab (visible desktop)'
    rec['valid'] = is_valid(img)
    rec['method'] = method if rec['valid'] else 'none'
    if rec['valid']:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img.save(path, dpi=(300, 300))
        rec['size'] = img.size
    return rec


def shot_app(width_px: int = 2520):
    """The GUI with the default example at its design size, scaled so that the client area is width_px wide (the window
    may exceed the screen)."""
    import customtkinter as ctk
    from customtkinter.windows.widgets.scaling import ScalingTracker
    from ui import theme as T
    probe = ctk.CTk()
    base = ScalingTracker.get_window_dpi_scaling(probe)
    probe.destroy()
    scale = width_px / (T.WINDOW[0] * base)
    ctk.set_widget_scaling(scale)
    ctk.set_window_scaling(scale)
    from app import App
    app = App(usable_area=(10 ** 5, 10 ** 5))                 # design size, not limited by this screen
    app.maxsize(10000, 10000)
    app.geometry('+0+0')
    return app


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else GUI_DIR / 'docs' / 'gui_main.png'
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 2520
    app = shot_app(width)
    rec = capture(app, out)
    app.destroy()
    print(rec)
    sys.exit(0 if rec['valid'] else 1)
