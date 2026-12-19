"""
gui.py
======
Mode B - Tkinter desktop app for your own images.

    python gui.py

* The window opens maximised and every part of it follows the window size.
* "Open image" shows a full-size gallery INSIDE the window (folders and
  image thumbnails), so there is no tiny system file dialog. Any JPG / JPEG /
  PNG / BMP / WEBP / TIFF of any resolution, colour or grey, can be opened.
* The picture keeps its shape. It is denoised at its own resolution (up to
  config.GUI_PROCESS_MAX_SIDE pixels on the longest side), not at the small
  size it is shown at, so the result is as sharp as the model can make it.
* Noise "Fix my photo" repairs a real damaged picture (denoise, deblur, 2x upscale), without adding
  synthetic noise (no PSNR / SSIM then, because there is no clean original).
* Original, Noisy and Denoised are shown side by side with PSNR / SSIM.
  Mouse wheel = zoom into all three at the same spot, drag = move,
  double-click = fit again. "Hold to compare" shows the noisy picture in
  the Denoised panel for as long as the button is pressed.
* "Save result" writes the denoised picture as a PNG into the outputs folder.
* model.keras is loaded ONCE when the app starts. Nothing is retrained.

TensorFlow runs in one background thread, so the window opens immediately
and stays responsive while the model loads or an image is processed. All
Tkinter calls stay on the main thread; the threads talk through queues.

The look (colours, font) is defined in config.py. Only classic tk widgets
and canvas drawings with explicit colours are used, so the dark theme looks
the same on Windows and Linux.
"""

import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path

from PIL import Image, ImageOps, ImageTk

import config
import dataset
import utils

# Label shown in the GUI -> noise_type understood by dataset.add_noise()
NOISE_CHOICES = {
    "Gaussian": "gaussian",
    "Salt & Pepper": "salt_pepper",
    "Fix my photo": None,            # real damaged photo: denoise + deblur + upscale
}
LEVEL_MIN, LEVEL_MAX = 0.02, 0.60
LEVEL_KEY_STEP = 0.01
POLL_INTERVAL_MS = 60
ZOOM_MAX = 24.0
ZOOM_STEP = 1.25
GALLERY_EXTENSIONS = utils.SUPPORTED_EXTENSIONS + (".tif", ".tiff")

COLORS = dict(config.GUI_COLORS)
COLORS.setdefault("card_hover", "#222630")
COLORS.setdefault("success", "#3ecf8e")
COLORS.setdefault("warning", "#f0b34a")

_RESAMPLING = getattr(Image, "Resampling", Image)


def _clamp(value, low, high):
    return max(low, min(high, value))


def _blend(color_a, color_b, amount):
    """Mix two "#rrggbb" colours; amount 0 = color_a, 1 = color_b."""
    a = [int(color_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(color_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * amount)) for x, y in zip(a, b))


def _round_rect(canvas, x1, y1, x2, y2, radius, **options):
    """Draw a rectangle with rounded corners on a canvas."""
    radius = max(0, min(radius, (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    points = [x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
              x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
              x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1]
    return canvas.create_polygon(points, smooth=True, **options)


def _ellipsize(text, font, max_width):
    """Shorten text in the middle with "..." until it fits into max_width pixels."""
    if font.measure(text) <= max_width:
        return text
    keep = len(text)
    while keep > 4:
        keep -= 1
        head = (keep + 1) // 2
        candidate = text[:head] + "..." + text[len(text) - (keep - head):]
        if font.measure(candidate) <= max_width:
            return candidate
    return text[:3] + "..."


def _maximize(window):
    """Make a top-level window fill the screen (it stays a normal window)."""
    try:
        if sys.platform == "win32":
            window.state("zoomed")
        elif sys.platform == "darwin":
            window.geometry("%dx%d+0+0" % (window.winfo_screenwidth(),
                                           window.winfo_screenheight()))
        else:
            window.attributes("-zoomed", True)
    except tk.TclError:
        try:
            window.geometry("%dx%d+0+0" % (window.winfo_screenwidth(),
                                           window.winfo_screenheight()))
        except tk.TclError:
            pass


# --------------------------------------------------------------------------
# Background worker: owns the Keras model
# --------------------------------------------------------------------------
class InferenceWorker(threading.Thread):
    """Loads model.keras once, then processes image jobs one at a time.

    Messages put on the `results` queue:
        ("ready", input_shape)
        ("load_error", text)
        ("result", job_id, payload_dict)
        ("job_error", job_id, text)
    """

    def __init__(self, model_path, results, max_side):
        super().__init__(name="inference-worker", daemon=True)
        self.model_path = Path(model_path)
        self.max_side = int(max_side)                    # longest side we process
        self.results = results
        self.jobs = queue.Queue()
        self._model = None
        self._input_shape = None
        self._cached_path = None
        self._cached_clean = None
        self._cached_size = None

    # ---- called from the GUI thread --------------------------------------
    def submit(self, job):
        self.jobs.put(job)

    def stop(self):
        self.jobs.put(None)

    # ---- runs in the worker thread ---------------------------------------
    def run(self):
        try:
            self._load_model()
        except Exception as exc:
            self.results.put(("load_error", "%s" % exc))
            return
        self.results.put(("ready", self._input_shape))

        while True:
            job = self.jobs.get()
            # If several jobs piled up (fast slider movement), keep the newest.
            while job is not None:
                try:
                    job = self.jobs.get_nowait()
                except queue.Empty:
                    break
            if job is None:
                return
            try:
                payload = self._process(job)
            except Exception as exc:
                self.results.put(("job_error", job["id"], "%s" % exc))
            else:
                self.results.put(("result", job["id"], payload))

    def _load_model(self):
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "Trained model not found (%s). Train it first with: python train.py"
                % self.model_path.name
            )
        try:
            from tensorflow import keras
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow could not be imported (%s). Install the requirements "
                "with: pip install -r requirements.txt" % exc
            ) from exc

        import numpy as np

        self._model = keras.models.load_model(str(self.model_path), compile=False)
        utils.disable_xla(self._model)
        self._input_shape = utils.get_model_input_shape(self._model)
        # Warm-up call so the first real image is processed without delay.
        height, width, channels = self._input_shape
        side = (height, width) if height else (config.TILE_SIZE, config.TILE_SIZE)
        utils.denoise_full_image(self._model, np.zeros(side + (channels,), dtype="float32"))

    def _process(self, job):
        started = time.time()
        path = job["path"]
        if job.get("reload") or path != self._cached_path:
            source = utils.load_image(path)
            tile_h, tile_w, channels = self._input_shape
            smallest = max(tile_h, tile_w) if tile_h else 1    # dense model needs a full tile
            self._cached_clean = utils.prepare_image(
                source, channels=channels,
                max_side=max(self.max_side, smallest), min_side=smallest)
            self._cached_size = source.size                  # (width, height)
            self._cached_path = path

        loaded = self._cached_clean
        payload = {"path": path, "source_size": self._cached_size}

        if job["noise_type"] is None:
            # The picture is already noisy: there is no clean original.
            payload.update(clean=None, noisy=loaded,
                           denoised=utils.enhance_image(self._model, loaded),
                           noisy_metrics=None, denoised_metrics=None)
        else:
            noisy = dataset.add_noise(
                loaded,
                noise_type=job["noise_type"],
                noise_factor=job["level"],
                sp_amount=job["level"],
            )
            denoised = utils.denoise_full_image(self._model, noisy)
            payload.update(clean=loaded, noisy=noisy, denoised=denoised,
                           noisy_metrics=utils.compute_metrics(loaded, noisy),
                           denoised_metrics=utils.compute_metrics(loaded, denoised))
        payload["seconds"] = time.time() - started
        return payload


class ThumbnailLoader(threading.Thread):
    """Makes small preview pictures for the gallery in the background.

    Jobs are (generation, index, path). When the gallery shows another folder
    it raises `generation`, and jobs of the old folder are skipped.
    Results: (generation, index, PIL image or None).
    """

    def __init__(self, size, background):
        super().__init__(name="thumbnail-loader", daemon=True)
        self.size = int(size)
        self.background = background
        self.jobs = queue.Queue()
        self.results = queue.Queue()
        self.generation = 0

    def run(self):
        while True:
            generation, index, path = self.jobs.get()
            if generation != self.generation:
                continue
            try:
                picture = self._thumbnail(path)
            except Exception:
                picture = None
            self.results.put((generation, index, picture))

    def _thumbnail(self, path):
        with Image.open(path) as handle:
            try:                                         # fast, reduced-size JPEG decoding
                handle.draft("RGB", (self.size * 2, self.size * 2))
            except Exception:
                pass
            picture = ImageOps.exif_transpose(handle)
            picture.thumbnail((self.size, self.size), _RESAMPLING.LANCZOS)
            if picture.mode in ("RGBA", "LA", "PA") or (
                    picture.mode == "P" and "transparency" in picture.info):
                rgba = picture.convert("RGBA")
                backdrop = Image.new("RGBA", rgba.size, self.background)
                picture = Image.alpha_composite(backdrop, rgba)
            return picture.convert("RGB")


# --------------------------------------------------------------------------
# Small dark-themed widgets (all drawn on a canvas)
# --------------------------------------------------------------------------
class RoundButton(tk.Canvas):
    """A rounded button with normal / hover / pressed / selected / disabled looks.

    colors: {"bg", "hover", "fg"} and optionally "off_bg", "off_fg",
            "sel_bg", "sel_fg".
    command runs on click; on_press / on_release run while the mouse button
    is held (used by "Hold to compare").
    """

    def __init__(self, parent, text, font, colors, parent_bg, command=None,
                 pad=(16, 8), radius=8, width=None, anchor="center",
                 on_press=None, on_release=None):
        self._font = font
        self._text = text
        self._colors = dict(colors)
        self._pad = pad
        self._radius = radius
        self._anchor = anchor
        self._command = command
        self._on_press_cb, self._on_release_cb = on_press, on_release
        self._enabled, self._hover, self._pressed, self._selected = True, False, False, False
        button_width = width or (font.measure(text) + 2 * pad[0])
        button_height = font.metrics("linespace") + 2 * pad[1]
        super().__init__(parent, width=button_width, height=button_height, bg=parent_bg,
                         bd=0, highlightthickness=0, takefocus=1, cursor="hand2")
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Enter>", lambda _event: self._set(hover=True))
        self.bind("<Leave>", lambda _event: self._set(hover=False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Return>", lambda _event: self._invoke())
        self.bind("<space>", lambda _event: self._invoke())
        self.bind("<FocusIn>", lambda _event: self._draw())
        self.bind("<FocusOut>", lambda _event: self._draw())
        self._draw()

    # ---- public ----------------------------------------------------------
    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        self.configure(cursor="hand2" if enabled else "arrow")
        self._draw()

    def set_selected(self, selected):
        self._selected = bool(selected)
        self._draw()

    def set_text(self, text):
        self._text = text
        self._draw()

    # ---- internals -------------------------------------------------------
    def _set(self, hover):
        self._hover = hover
        self._draw()

    def _press(self, _event):
        if not self._enabled:
            return
        self.focus_set()
        self._pressed = True
        self._draw()
        if self._on_press_cb:
            self._on_press_cb()

    def _release(self, event):
        if not self._pressed:
            return
        self._pressed = False
        self._draw()
        if self._on_release_cb:
            self._on_release_cb()
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        if inside:
            self._invoke()

    def _invoke(self):
        if self._enabled and self._command:
            self._command()

    def _draw(self):
        self.delete("all")
        width = max(int(self.winfo_width()), int(self.cget("width")))
        height = max(int(self.winfo_height()), int(self.cget("height")))
        colors = self._colors
        if not self._enabled:
            fill = colors.get("off_bg", colors["bg"])
            text = colors.get("off_fg", COLORS["muted"])
        elif self._selected:
            fill = colors.get("sel_bg", colors["hover"])
            text = colors.get("sel_fg", colors["fg"])
        else:
            fill = colors["hover"] if (self._hover or self._pressed) else colors["bg"]
            text = colors["fg"]
        if self._pressed and self._enabled:
            fill = _blend(fill, "#000000", 0.12)
        focused = self._enabled and self.focus_get() is self
        _round_rect(self, 1, 1, width - 1, height - 1, self._radius, fill=fill,
                    outline=COLORS["accent"] if focused else fill, width=1)
        if self._anchor == "w":
            self.create_text(self._pad[0], height // 2, text=self._text, font=self._font,
                             fill=text, anchor="w")
        else:
            self.create_text(width // 2, height // 2, text=self._text, font=self._font,
                             fill=text)


class Slider(tk.Canvas):
    """A thin horizontal slider drawn on a canvas (track, filled part, knob).

    on_move(value)    is called while the knob is dragged,
    on_release(value) when the mouse button or an arrow key is released.
    """

    def __init__(self, parent, low, high, value, length, height, parent_bg,
                 on_move=None, on_release=None):
        super().__init__(parent, width=length, height=height, bg=parent_bg,
                         bd=0, highlightthickness=0, takefocus=1, cursor="hand2")
        self._parent_bg = parent_bg
        self.low, self.high = float(low), float(high)
        self.value = _clamp(float(value), self.low, self.high)
        self.on_move, self.on_release = on_move, on_release
        self._enabled = True
        self._knob = max(6, height // 3)                 # knob radius in pixels

        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_mouse_release)
        self.bind("<Left>", lambda _event: self._on_key(-LEVEL_KEY_STEP))
        self.bind("<Right>", lambda _event: self._on_key(LEVEL_KEY_STEP))
        self.bind("<FocusIn>", lambda _event: self._draw())
        self.bind("<FocusOut>", lambda _event: self._draw())
        self._draw()

    def get(self):
        return self.value

    def set(self, value):
        self.value = _clamp(float(value), self.low, self.high)
        self._draw()

    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        self.configure(cursor="hand2" if enabled else "arrow")
        self._draw()

    # ---- drawing ---------------------------------------------------------
    def _span(self):
        width = max(int(self.winfo_width()), int(self.cget("width")))
        return self._knob + 2, width - self._knob - 2

    def _draw(self):
        self.delete("all")
        left, right = self._span()
        middle = max(int(self.winfo_height()), int(self.cget("height"))) // 2
        fraction = (self.value - self.low) / (self.high - self.low)
        x = left + fraction * (right - left)
        fill = COLORS["accent"] if self._enabled else COLORS["border"]

        self.create_line(left, middle, right, middle, fill=COLORS["border"],
                         width=4, capstyle="round")
        self.create_line(left, middle, x, middle, fill=fill, width=4, capstyle="round")
        focused = self._enabled and self.focus_get() is self
        self.create_oval(x - self._knob, middle - self._knob,
                         x + self._knob, middle + self._knob,
                         fill=fill if self._enabled else COLORS["muted"], width=2,
                         outline=COLORS["text"] if focused else self._parent_bg)

    # ---- interaction -----------------------------------------------------
    def _value_at(self, x):
        left, right = self._span()
        fraction = _clamp((x - left) / float(max(1, right - left)), 0.0, 1.0)
        return self.low + fraction * (self.high - self.low)

    def _on_press(self, event):
        if self._enabled:
            self.focus_set()
            self._on_drag(event)

    def _on_drag(self, event):
        if not self._enabled:
            return
        self.set(self._value_at(event.x))
        if self.on_move:
            self.on_move(self.value)

    def _on_mouse_release(self, _event):
        if self._enabled and self.on_release:
            self.on_release(self.value)

    def _on_key(self, step):
        if not self._enabled:
            return
        self.set(self.value + step)
        if self.on_move:
            self.on_move(self.value)
        if self.on_release:
            self.on_release(self.value)


class SharedView:
    """Zoom and position shared by the three image panels.

    zoom 1 = the whole picture fits into the panel. (center_x, center_y) is
    the point of the picture shown in the middle of the panel, as fractions
    of its width / height.
    """

    def __init__(self):
        self.zoom, self.center_x, self.center_y = 1.0, 0.5, 0.5
        self.panels = []

    def reset(self):
        self.zoom, self.center_x, self.center_y = 1.0, 0.5, 0.5
        self.refresh()

    def refresh(self):
        for panel in self.panels:
            panel.render()


class ImagePanel(tk.Canvas):
    """Shows one picture, scaled to the panel, with wheel zoom and drag."""

    def __init__(self, parent, view, font, smooth=True):
        super().__init__(parent, bg=COLORS["inset"], bd=0, highlightthickness=0,
                         width=200, height=200)
        self.view = view
        view.panels.append(self)
        self._font = font
        self._smooth = smooth
        self._picture = None             # PIL image (full processing resolution)
        self._photo = None               # keeps the PhotoImage alive
        self._placeholder = ""
        self._drag = None
        self._render_id = None

        self.bind("<Configure>", lambda _event: self._schedule())
        self.bind("<MouseWheel>", self._on_wheel)                    # Windows, Tk 9
        self.bind("<Button-4>", lambda event: self._zoom_at(event, ZOOM_STEP))   # X11, Tk 8
        self.bind("<Button-5>", lambda event: self._zoom_at(event, 1.0 / ZOOM_STEP))
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", lambda _event: self._end_drag())
        self.bind("<Double-Button-1>", lambda _event: self.view.reset())

    # ---- public ----------------------------------------------------------
    def set_image(self, image, placeholder=""):
        """image: [0, 1] float array (H, W, C) or None (then the text is shown)."""
        self._picture = None if image is None else utils.to_pil(image).convert("RGB")
        self._placeholder = placeholder
        self.render()

    def render(self):
        self._render_id = None
        self.delete("all")
        width, height = int(self.winfo_width()), int(self.winfo_height())
        if width < 8 or height < 8:
            return
        if self._picture is None:
            self._photo = None
            margin = 14
            self.create_rectangle(margin, margin, width - margin, height - margin,
                                  outline=COLORS["border"], dash=(4, 6))
            self.create_text(width // 2, height // 2, text=self._placeholder,
                             font=self._font, fill=COLORS["muted"], justify="center",
                             width=max(60, width - 4 * margin))
            self.configure(cursor="arrow")
            return

        left, top, visible_w, visible_h, scale = self._geometry(width, height)
        out_w = max(1, int(round(visible_w * scale)))
        out_h = max(1, int(round(visible_h * scale)))
        if scale < 1.0:
            resample = _RESAMPLING.LANCZOS               # shrinking: always smooth
        elif scale >= 3.0 or not self._smooth:
            resample = _RESAMPLING.NEAREST               # strong zoom: show the real pixels
        else:
            resample = _RESAMPLING.BICUBIC
        shown = self._picture.resize(
            (out_w, out_h), resample, box=(left, top, left + visible_w, top + visible_h))
        self._photo = ImageTk.PhotoImage(shown)
        self.create_image(width // 2, height // 2, image=self._photo)
        self.configure(cursor="fleur" if self.view.zoom > 1.0 else "arrow")

    # ---- geometry --------------------------------------------------------
    def _geometry(self, width, height):
        """Visible part of the picture (left, top, w, h in picture pixels) and
        the display scale. Also keeps the shared centre inside the picture."""
        picture_w, picture_h = self._picture.size
        view = self.view
        scale = min(width / float(picture_w), height / float(picture_h)) * view.zoom
        visible_w = min(float(picture_w), width / scale)
        visible_h = min(float(picture_h), height / scale)
        left = _clamp(view.center_x * picture_w - visible_w / 2.0, 0.0, picture_w - visible_w)
        top = _clamp(view.center_y * picture_h - visible_h / 2.0, 0.0, picture_h - visible_h)
        view.center_x = (left + visible_w / 2.0) / picture_w
        view.center_y = (top + visible_h / 2.0) / picture_h
        return left, top, visible_w, visible_h, scale

    def _schedule(self):
        if self._render_id is None:
            self._render_id = self.after(15, self.render)

    # ---- interaction -----------------------------------------------------
    def _on_wheel(self, event):
        if event.delta:
            self._zoom_at(event, ZOOM_STEP if event.delta > 0 else 1.0 / ZOOM_STEP)

    def _zoom_at(self, event, factor):
        if self._picture is None:
            return
        width, height = int(self.winfo_width()), int(self.winfo_height())
        left, top, visible_w, visible_h, scale = self._geometry(width, height)
        picture_w, picture_h = self._picture.size
        # Picture pixel under the mouse pointer: it must stay under the pointer.
        offset_x = event.x - (width - visible_w * scale) / 2.0
        offset_y = event.y - (height - visible_h * scale) / 2.0
        point_x = _clamp(left + offset_x / scale, 0.0, picture_w)
        point_y = _clamp(top + offset_y / scale, 0.0, picture_h)

        view = self.view
        new_zoom = _clamp(view.zoom * factor, 1.0, ZOOM_MAX)
        if abs(new_zoom - view.zoom) < 1e-9:
            return
        new_scale = scale * new_zoom / view.zoom
        view.zoom = new_zoom
        view.center_x = (point_x - (event.x - width / 2.0) / new_scale) / picture_w
        view.center_y = (point_y - (event.y - height / 2.0) / new_scale) / picture_h
        view.refresh()

    def _on_press(self, event):
        if self._picture is not None and self.view.zoom > 1.0:
            self._drag = (event.x, event.y, self.view.center_x, self.view.center_y)

    def _on_drag(self, event):
        if self._drag is None or self._picture is None:
            return
        start_x, start_y, center_x, center_y = self._drag
        width, height = int(self.winfo_width()), int(self.winfo_height())
        picture_w, picture_h = self._picture.size
        scale = min(width / float(picture_w), height / float(picture_h)) * self.view.zoom
        self.view.center_x = center_x - (event.x - start_x) / scale / picture_w
        self.view.center_y = center_y - (event.y - start_y) / scale / picture_h
        self.view.refresh()

    def _end_drag(self):
        self._drag = None


# --------------------------------------------------------------------------
# Image gallery: a full-size "open image" page inside the main window
# --------------------------------------------------------------------------
class Gallery(tk.Frame):
    """Folder and thumbnail browser that covers the whole main window.

    Click = select, double-click (or Enter / "Open") = open a folder or
    choose an image, Backspace = parent folder, Escape = cancel.
    """

    last_folder = None                    # remembered between two openings

    def __init__(self, app):
        super().__init__(app.root, bg=COLORS["window"])
        self.app = app
        self.fonts = app.fonts
        self.px = app._px
        self.on_choose = None
        self.folder = None
        self.entries = []                 # [{"kind": "dir" | "image", "path", "name"}]
        self.selected = None
        self.hovered = None
        self.columns = 1
        self._thumbs = {}                 # entry index -> PhotoImage
        self._poll_id = None
        self._layout_id = None
        self._message = ""

        self.thumb_px = self.px(150)
        self.cell_w = self.thumb_px + self.px(26)
        self.cell_h = self.thumb_px + self.px(54)
        self.gap = self.px(14)
        self.loader = ThumbnailLoader(self.thumb_px, COLORS["inset"])
        self.loader.start()
        self._build()

    # ---- layout ----------------------------------------------------------
    def _build(self):
        px, fonts = self.px, self.fonts
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        # top bar: title, current folder, Up button
        top = tk.Frame(self, bg=COLORS["window"], padx=px(28), pady=px(18))
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        top.columnconfigure(2, weight=1)
        tk.Label(top, text="Open image", font=fonts["title"], fg=COLORS["text"],
                 bg=COLORS["window"]).grid(row=0, column=0, sticky="w")
        self.up_button = RoundButton(
            top, "Up one folder", fonts["body"], self.app.quiet_colors, COLORS["window"],
            command=self.go_up, pad=(px(14), px(7)))
        self.up_button.grid(row=0, column=1, padx=(px(24), px(12)))
        self.path_label = tk.Label(top, font=fonts["body"], fg=COLORS["muted"],
                                   bg=COLORS["window"], anchor="w")
        self.path_label.grid(row=0, column=2, sticky="ew")
        self.count_label = tk.Label(top, font=fonts["small"], fg=COLORS["muted"],
                                    bg=COLORS["window"])
        self.count_label.grid(row=0, column=3, padx=(px(12), 0))

        # left: places
        side = tk.Frame(self, bg=COLORS["window"], padx=px(28))
        side.grid(row=1, column=0, sticky="ns")
        tk.Label(side, text="PLACES", font=fonts["caption"], fg=COLORS["muted"],
                 bg=COLORS["window"]).pack(anchor="w", pady=(px(4), px(8)))
        for name, folder in self._places():
            RoundButton(side, name, fonts["body"], self.app.quiet_colors, COLORS["window"],
                        command=lambda target=folder: self.show_folder(target),
                        pad=(px(14), px(8)), width=px(180), anchor="w").pack(pady=(0, px(6)))

        # centre: scrolling grid of folders and pictures
        body = tk.Frame(self, bg=COLORS["card"], highlightthickness=1,
                        highlightbackground=COLORS["border"])
        body.grid(row=1, column=1, sticky="nsew", padx=(0, px(28)))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, bg=COLORS["card"], bd=0, highlightthickness=0,
                                takefocus=1, yscrollincrement=px(24))
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = tk.Scrollbar(
            body, orient="vertical", command=self.canvas.yview, width=px(12), bd=0,
            relief="flat", bg=COLORS["border"], activebackground=COLORS["muted"],
            troughcolor=COLORS["card"], highlightthickness=0, elementborderwidth=0)
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.bind("<Configure>", lambda _event: self._schedule_layout())
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Double-Button-1>", self._on_double_click)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda _event: self._set_hover(None))
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", lambda _event: self._scroll(-3))
        self.canvas.bind("<Button-5>", lambda _event: self._scroll(3))
        for key, handler in (("<Return>", lambda _e: self.activate_selected()),
                             ("<KP_Enter>", lambda _e: self.activate_selected()),
                             ("<BackSpace>", lambda _e: self.go_up()),
                             ("<Left>", lambda _e: self._move_selection(-1)),
                             ("<Right>", lambda _e: self._move_selection(1)),
                             ("<Up>", lambda _e: self._move_selection(-self.columns)),
                             ("<Down>", lambda _e: self._move_selection(self.columns)),
                             ("<Prior>", lambda _e: self._scroll(-12)),
                             ("<Next>", lambda _e: self._scroll(12))):
            self.canvas.bind(key, handler)

        # bottom bar: selection, Cancel, Open
        bottom = tk.Frame(self, bg=COLORS["window"], padx=px(28), pady=px(18))
        bottom.grid(row=2, column=0, columnspan=2, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        self.selection_label = tk.Label(bottom, font=fonts["body"], fg=COLORS["muted"],
                                        bg=COLORS["window"], anchor="w")
        self.selection_label.grid(row=0, column=0, sticky="ew")
        RoundButton(bottom, "Cancel", fonts["button"], self.app.quiet_colors,
                    COLORS["window"], command=self.close,
                    pad=(px(22), px(9))).grid(row=0, column=1, padx=(0, px(10)))
        self.open_button = RoundButton(bottom, "Open", fonts["button"],
                                       self.app.accent_colors, COLORS["window"],
                                       command=self.activate_selected, pad=(px(30), px(9)))
        self.open_button.grid(row=0, column=2)

    @staticmethod
    def _places():
        home = Path.home()
        places = [("Home", home)]
        for name in ("Pictures", "Downloads", "Desktop", "Documents"):
            if (home / name).is_dir():
                places.append((name, home / name))
        places.append(("Project folder", config.BASE_DIR))
        if config.OUTPUT_DIR.is_dir():
            places.append(("Saved results", config.OUTPUT_DIR))
        if sys.platform == "win32":
            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                drive = Path("%s:\\" % letter)
                try:
                    if drive.exists():
                        places.append(("Drive %s:" % letter, drive))
                except OSError:
                    pass
        return places

    # ---- open / close ----------------------------------------------------
    def open(self, start_folder, on_choose):
        self.on_choose = on_choose
        candidates = [start_folder, Gallery.last_folder, Path.home() / "Pictures", Path.home()]
        folder = next(Path(c) for c in candidates if c and Path(c).is_dir())
        self.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        self.lift()
        self.show_folder(folder)
        self.canvas.focus_set()
        if self._poll_id is None:
            self._poll_id = self.after(POLL_INTERVAL_MS, self._poll_thumbnails)

    def close(self):
        self.loader.generation += 1                      # drop pending thumbnails
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self.place_forget()
        self.app.root.focus_set()

    @property
    def visible(self):
        return bool(self.winfo_ismapped())

    # ---- folder contents -------------------------------------------------
    def show_folder(self, folder):
        folder = Path(folder)
        folders, pictures, self._message = [], [], ""
        try:
            with os.scandir(folder) as listing:
                for item in listing:
                    if item.name.startswith("."):
                        continue
                    try:
                        if item.is_dir():
                            folders.append(item)
                        elif item.name.lower().endswith(GALLERY_EXTENSIONS) and item.is_file():
                            pictures.append(item)
                    except OSError:
                        continue
        except OSError as exc:
            self._message = "This folder cannot be opened (%s)." % (exc.strerror or exc)
        folders.sort(key=lambda item: item.name.lower())
        pictures.sort(key=lambda item: item.name.lower())

        self.folder = folder
        Gallery.last_folder = folder
        self.entries = ([{"kind": "dir", "path": item.path, "name": item.name}
                         for item in folders]
                        + [{"kind": "image", "path": item.path, "name": item.name}
                           for item in pictures])
        if not self.entries and not self._message:
            self._message = "No folders or images here."
        self.selected, self.hovered = None, None
        self._thumbs = {}

        self.loader.generation += 1
        for index, entry in enumerate(self.entries):
            if entry["kind"] == "image":
                self.loader.jobs.put((self.loader.generation, index, entry["path"]))

        self.up_button.set_enabled(folder.parent != folder)
        self.count_label.configure(
            text="%d folder%s, %d image%s" % (len(folders), "" if len(folders) == 1 else "s",
                                              len(pictures), "" if len(pictures) == 1 else "s"))
        self._update_path_label()
        self._update_selection_label()
        self.canvas.yview_moveto(0.0)
        self._layout()

    def go_up(self):
        if self.folder is not None and self.folder.parent != self.folder:
            previous = str(self.folder)
            self.show_folder(self.folder.parent)
            for index, entry in enumerate(self.entries):     # keep the place we came from
                if entry["path"] == previous:
                    self._select(index)
                    break

    def _update_path_label(self):
        width = max(self.px(200), int(self.path_label.winfo_width()) - self.px(8))
        text = str(self.folder)
        font = self.fonts["body"]
        while font.measure(text) > width and len(text) > 8:
            text = "..." + text[max(4, len(text) // 8 + 3):]
        self.path_label.configure(text=text)

    def _update_selection_label(self):
        if self.selected is None:
            self.selection_label.configure(
                text="Double-click a picture to open it", fg=COLORS["muted"])
            self.open_button.set_enabled(False)
        else:
            self.selection_label.configure(text=self.entries[self.selected]["name"],
                                           fg=COLORS["text"])
            self.open_button.set_enabled(True)

    # ---- drawing ---------------------------------------------------------
    def _schedule_layout(self):
        if self._layout_id is None:
            self._layout_id = self.after(30, self._layout)

    def _cell_origin(self, index):
        row, column = divmod(index, self.columns)
        return (self.gap + column * (self.cell_w + self.gap),
                self.gap + row * (self.cell_h + self.gap))

    def _layout(self):
        self._layout_id = None
        canvas = self.canvas
        canvas.delete("all")
        width = max(int(canvas.winfo_width()), self.cell_w + 2 * self.gap)
        self.columns = max(1, (width - self.gap) // (self.cell_w + self.gap))
        self._update_path_label()

        if self._message:
            canvas.create_text(width // 2, self.px(120), text=self._message,
                               font=self.fonts["heading"], fill=COLORS["muted"])
        for index in range(len(self.entries)):
            self._draw_cell(index)
        rows = -(-len(self.entries) // self.columns)
        total = self.gap + rows * (self.cell_h + self.gap)
        canvas.configure(scrollregion=(0, 0, width, max(total, int(canvas.winfo_height()))))

    def _draw_cell(self, index):
        canvas, entry = self.canvas, self.entries[index]
        tag = "cell%d" % index
        canvas.delete(tag)
        x, y = self._cell_origin(index)
        if index == self.selected:
            fill, outline = _blend(COLORS["card"], COLORS["accent"], 0.22), COLORS["accent"]
        elif index == self.hovered:
            fill, outline = COLORS["card_hover"], COLORS["border"]
        else:
            fill, outline = COLORS["card"], COLORS["card"]
        _round_rect(canvas, x, y, x + self.cell_w, y + self.cell_h, self.px(10),
                    fill=fill, outline=outline, width=1, tags=tag)

        centre_x = x + self.cell_w // 2
        centre_y = y + self.px(13) + self.thumb_px // 2
        photo = self._thumbs.get(index)
        if entry["kind"] == "dir":
            self._draw_folder(centre_x, centre_y, tag)
        elif photo is not None:
            canvas.create_image(centre_x, centre_y, image=photo, tags=tag)
        else:
            half = self.thumb_px // 2
            canvas.create_rectangle(centre_x - half, centre_y - half, centre_x + half,
                                    centre_y + half, fill=COLORS["inset"], outline="",
                                    tags=tag)
        font = self.fonts["small"]
        canvas.create_text(
            centre_x, y + self.cell_h - self.px(20), tags=tag, font=font,
            text=_ellipsize(entry["name"], font, self.cell_w - self.px(16)),
            fill=COLORS["text"] if index == self.selected else COLORS["muted"])

    def _draw_folder(self, centre_x, centre_y, tag):
        canvas, unit = self.canvas, self.thumb_px / 150.0
        back = _blend(COLORS["accent"], COLORS["card"], 0.45)
        front = _blend(COLORS["accent"], COLORS["card"], 0.20)
        _round_rect(canvas, centre_x - 46 * unit, centre_y - 36 * unit, centre_x - 4 * unit,
                    centre_y - 10 * unit, 6 * unit, fill=back, outline="", tags=tag)
        _round_rect(canvas, centre_x - 46 * unit, centre_y - 26 * unit, centre_x + 46 * unit,
                    centre_y + 34 * unit, 8 * unit, fill=back, outline="", tags=tag)
        _round_rect(canvas, centre_x - 46 * unit, centre_y - 14 * unit, centre_x + 46 * unit,
                    centre_y + 34 * unit, 8 * unit, fill=front, outline="", tags=tag)

    def _poll_thumbnails(self):
        try:
            for _ in range(24):                          # a few per tick keeps the UI smooth
                generation, index, picture = self.loader.results.get_nowait()
                if generation != self.loader.generation or picture is None:
                    continue
                self._thumbs[index] = ImageTk.PhotoImage(picture)
                self._draw_cell(index)
        except queue.Empty:
            pass
        self._poll_id = self.after(POLL_INTERVAL_MS, self._poll_thumbnails)

    # ---- interaction -----------------------------------------------------
    def _index_at(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        column, inside_x = divmod(x - self.gap, self.cell_w + self.gap)
        row, inside_y = divmod(y - self.gap, self.cell_h + self.gap)
        if x < self.gap or y < self.gap or inside_x > self.cell_w or inside_y > self.cell_h:
            return None
        if column >= self.columns:
            return None
        index = int(row) * self.columns + int(column)
        return index if 0 <= index < len(self.entries) else None

    def _set_hover(self, index):
        if index == self.hovered:
            return
        previous, self.hovered = self.hovered, index
        for changed in (previous, index):
            if changed is not None and changed < len(self.entries):
                self._draw_cell(changed)
        self.canvas.configure(cursor="hand2" if index is not None else "arrow")

    def _select(self, index):
        previous, self.selected = self.selected, index
        for changed in (previous, index):
            if changed is not None and changed < len(self.entries):
                self._draw_cell(changed)
        self._update_selection_label()
        if index is not None:
            self._scroll_into_view(index)

    def _scroll_into_view(self, index):
        region = self.canvas.cget("scrollregion").split()
        if len(region) != 4:
            return
        total = float(region[3]) or 1.0
        top = self._cell_origin(index)[1]
        view_top = self.canvas.canvasy(0)
        view_height = int(self.canvas.winfo_height())
        if top - self.gap < view_top:
            self.canvas.yview_moveto((top - self.gap) / total)
        elif top + self.cell_h + self.gap > view_top + view_height:
            self.canvas.yview_moveto((top + self.cell_h + self.gap - view_height) / total)

    def _move_selection(self, step):
        if not self.entries:
            return
        index = 0 if self.selected is None else self.selected + step
        self._select(int(_clamp(index, 0, len(self.entries) - 1)))

    def _on_motion(self, event):
        self._set_hover(self._index_at(event))

    def _on_click(self, event):
        self.canvas.focus_set()
        self._select(self._index_at(event))

    def _on_double_click(self, event):
        index = self._index_at(event)
        if index is not None:
            self.selected = index
            self.activate_selected()

    def _on_wheel(self, event):
        if event.delta:
            self._scroll(-3 if event.delta > 0 else 3)

    def _scroll(self, units):
        self.canvas.yview_scroll(units, "units")

    def activate_selected(self):
        if self.selected is None or self.selected >= len(self.entries):
            return
        entry = self.entries[self.selected]
        if entry["kind"] == "dir":
            self.show_folder(entry["path"])
        else:
            callback = self.on_choose
            self.close()
            if callback:
                callback(entry["path"])


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
class DenoisingApp:
    def __init__(self, root):
        self.root = root
        self.results = queue.Queue()

        self.model_ready = False
        self.busy = False
        self.input_shape = None
        self.current_path = None
        self.job_counter = 0
        self.noise_label = "Gaussian"
        self.payload = None              # the result that is on screen
        self.gallery = None
        self._poll_id = None
        self._closed = False

        # Scale pixel sizes on high-DPI displays (125 %, 150 % ...).
        try:
            dpi_scale = float(self.root.winfo_fpixels("1i")) / 96.0
        except Exception:
            dpi_scale = 1.0
        self.scale = _clamp(dpi_scale, 1.0, 3.0)
        self.view = SharedView()
        self.worker = InferenceWorker(config.MODEL_PATH, self.results,
                                      config.GUI_PROCESS_MAX_SIDE)

        self.root.title(config.GUI_TITLE)
        self.root.configure(bg=COLORS["window"])
        self._build_fonts()
        self._build_colors()
        self._build_layout()
        self._set_controls_enabled(False)
        self._set_model_chip("Loading model ...", COLORS["warning"])
        self._set_status("Loading the trained model ...")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Control-o>", lambda _event: self._on_browse())
        self.root.bind("<Control-s>", lambda _event: self._on_save())
        self.root.bind("<F11>", lambda _event: self._toggle_fullscreen())
        self.root.bind("<Escape>", lambda _event: self._on_escape())
        self._place_window()
        _use_dark_title_bar(self.root)

        self.worker.start()
        self._poll_id = self.root.after(POLL_INTERVAL_MS, self._poll_results)

    # ------------------------------------------------------------------ UI
    def _px(self, pixels):
        """Pixels at 100 % scaling -> pixels on this display."""
        return int(round(pixels * self.scale))

    def _build_fonts(self):
        """Pick ONE font family and derive every text size from it."""
        try:
            installed = {name.lower(): name for name in tkfont.families(self.root)}
        except Exception:
            installed = {}
        family = tkfont.nametofont("TkDefaultFont").actual("family")
        for candidate in config.GUI_FONT_FAMILIES:
            if candidate.lower() in installed:
                family = installed[candidate.lower()]
                break

        def font(size, weight="normal"):
            return tkfont.Font(root=self.root, family=family, size=size, weight=weight)

        self.fonts = {
            "title": font(20, "bold"),
            "heading": font(12, "bold"),
            "value": font(13, "bold"),
            "body": font(10),
            "button": font(10, "bold"),
            "small": font(9),
            "caption": font(8, "bold"),
        }

    def _build_colors(self):
        self.accent_colors = {
            "bg": COLORS["accent"], "hover": COLORS["accent_hover"],
            "fg": COLORS["accent_text"], "off_bg": COLORS["border"],
            "off_fg": COLORS["muted"]}
        self.quiet_colors = {
            "bg": COLORS["card"], "hover": COLORS["border"], "fg": COLORS["text"],
            "off_bg": COLORS["card"], "off_fg": _blend(COLORS["muted"], COLORS["card"], 0.5)}
        self.segment_colors = {
            "bg": COLORS["card"], "hover": COLORS["card_hover"], "fg": COLORS["muted"],
            "off_bg": COLORS["card"], "off_fg": _blend(COLORS["muted"], COLORS["card"], 0.5),
            "sel_bg": COLORS["border"], "sel_fg": COLORS["text"]}

    def _label(self, parent, text="", font="body", color="text", background="window",
               **options):
        return tk.Label(parent, text=text, font=self.fonts[font], fg=COLORS[color],
                        bg=COLORS[background], bd=0, highlightthickness=0, **options)

    def _build_layout(self):
        px = self._px
        outer = tk.Frame(self.root, bg=COLORS["window"], padx=px(28), pady=px(20))
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        # ---- header: logo, title, model state -----------------------------
        header = tk.Frame(outer, bg=COLORS["window"])
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        logo_size = px(44)
        logo = tk.Canvas(header, width=logo_size, height=logo_size, bg=COLORS["window"],
                         bd=0, highlightthickness=0)
        logo.grid(row=0, column=0, rowspan=2, padx=(0, px(14)))
        self._draw_logo(logo, logo_size)
        self._label(header, config.GUI_TITLE, font="title", anchor="w").grid(
            row=0, column=1, sticky="w")
        self._label(header, "Denoising autoencoder  \u00b7  removes Gaussian and "
                            "salt-and-pepper noise from any picture",
                    font="small", color="muted", anchor="w").grid(row=1, column=1, sticky="w")
        chip = tk.Frame(header, bg=COLORS["card"], padx=px(14), pady=px(7),
                        highlightthickness=1, highlightbackground=COLORS["border"])
        chip.grid(row=0, column=2, rowspan=2)
        self.chip_dot = tk.Canvas(chip, width=px(10), height=px(10), bg=COLORS["card"],
                                  bd=0, highlightthickness=0)
        self.chip_dot.grid(row=0, column=0, padx=(0, px(8)))
        self.chip_text = self._label(chip, font="small", background="card")
        self.chip_text.grid(row=0, column=1)

        # ---- toolbar ------------------------------------------------------
        toolbar = tk.Frame(outer, bg=COLORS["window"])
        toolbar.grid(row=1, column=0, sticky="ew", pady=(px(20), px(18)))
        toolbar.columnconfigure(2, weight=1)             # flexible gap

        self.browse_button = RoundButton(
            toolbar, "Open image", self.fonts["button"], self.accent_colors,
            COLORS["window"], command=self._on_browse, pad=(px(24), px(10)))
        self.browse_button.grid(row=0, column=0)
        self.save_button = RoundButton(
            toolbar, "Save result", self.fonts["button"], self.quiet_colors,
            COLORS["window"], command=self._on_save, pad=(px(20), px(10)))
        self.save_button.grid(row=0, column=1, padx=(px(10), 0))

        self._label(toolbar, "NOISE", font="caption", color="muted").grid(
            row=0, column=3, padx=(0, px(10)))
        segment = tk.Frame(toolbar, bg=COLORS["card"], padx=px(4), pady=px(4),
                           highlightthickness=1, highlightbackground=COLORS["border"])
        segment.grid(row=0, column=4, padx=(0, px(26)))
        self.noise_buttons = {}
        for index, label in enumerate(NOISE_CHOICES):
            button = RoundButton(
                segment, label, self.fonts["body"], self.segment_colors, COLORS["card"],
                command=lambda choice=label: self._on_noise_type_changed(choice),
                pad=(px(15), px(6)), radius=px(6))
            button.grid(row=0, column=index, padx=(px(2) if index else 0, 0))
            self.noise_buttons[label] = button

        self._label(toolbar, "LEVEL", font="caption", color="muted").grid(
            row=0, column=5, padx=(0, px(10)))
        self.level_slider = Slider(
            toolbar, LEVEL_MIN, LEVEL_MAX, config.NOISE_FACTOR,
            length=px(230), height=px(28), parent_bg=COLORS["window"],
            on_move=lambda _value: self._update_level_text(),
            on_release=lambda _value: self._on_level_released(),
        )
        self.level_slider.grid(row=0, column=6)
        self.level_text = self._label(toolbar, font="button", width=5, anchor="e")
        self.level_text.grid(row=0, column=7, padx=(px(8), 0))

        # ---- three image cards -------------------------------------------
        panels = tk.Frame(outer, bg=COLORS["window"])
        panels.grid(row=2, column=0, sticky="nsew")
        panels.rowconfigure(0, weight=1)

        self.image_panels = {}
        self.metric_rows = {}
        self.card_headers = {}
        for index, (key, title, note) in enumerate((
                ("clean", "Original", "reference"),
                ("noisy", "Noisy", "input of the model"),
                ("denoised", "Denoised", "output of the model"))):
            column = 2 * index                           # odd columns are the gaps
            panels.columnconfigure(column, weight=1, uniform="cards")
            if index:
                panels.columnconfigure(column - 1, minsize=px(16))
            card = tk.Frame(panels, bg=COLORS["card"], padx=px(14), pady=px(12),
                            highlightthickness=1, highlightbackground=COLORS["border"])
            card.grid(row=0, column=column, sticky="nsew")
            card.columnconfigure(0, weight=1)
            card.rowconfigure(1, weight=1)

            head = tk.Frame(card, bg=COLORS["card"])
            head.grid(row=0, column=0, sticky="ew", pady=(0, px(10)))
            head.columnconfigure(1, weight=1)
            head.rowconfigure(0, minsize=px(28))         # same height with or without a button
            self._label(head, title, font="heading", background="card").grid(
                row=0, column=0, sticky="w")
            self._label(head, note, font="small", color="muted", background="card").grid(
                row=0, column=1, sticky="w", padx=(px(10), 0))
            self.card_headers[key] = head

            panel = ImagePanel(card, self.view, self.fonts["body"],
                               smooth=config.GUI_SMOOTH_DISPLAY)
            panel.grid(row=1, column=0, sticky="nsew")
            self.image_panels[key] = panel

            footer = tk.Frame(card, bg=COLORS["card"], height=px(34))
            footer.grid(row=2, column=0, sticky="ew", pady=(px(10), 0))
            footer.grid_propagate(False)
            footer.rowconfigure(0, weight=1)
            footer.columnconfigure(5, weight=1)
            row = {
                "note": self._label(footer, font="small", color="muted", background="card"),
                "psnr_key": self._label(footer, "PSNR", font="caption", color="muted",
                                        background="card"),
                "psnr": self._label(footer, font="value", background="card"),
                "ssim_key": self._label(footer, "SSIM", font="caption", color="muted",
                                        background="card"),
                "ssim": self._label(footer, font="value", background="card"),
                "gain": tk.Label(footer, font=self.fonts["button"], fg=COLORS["success"],
                                 bg=_blend(COLORS["card"], COLORS["success"], 0.16),
                                 padx=px(10), pady=px(3), bd=0),
            }
            self.metric_rows[key] = row

        self.compare_button = RoundButton(
            self.card_headers["denoised"], "Hold to compare", self.fonts["small"],
            {"bg": COLORS["card"], "hover": COLORS["border"], "fg": COLORS["muted"],
             "off_bg": COLORS["card"],
             "off_fg": _blend(COLORS["muted"], COLORS["card"], 0.6)},
            COLORS["card"], pad=(px(10), px(3)), radius=px(6),
            on_press=lambda: self._compare(True), on_release=lambda: self._compare(False))
        self.compare_button.grid(row=0, column=2, sticky="e")

        # ---- status line --------------------------------------------------
        tk.Frame(outer, bg=COLORS["border"], height=1).grid(
            row=3, column=0, sticky="ew", pady=(px(16), px(8)))
        status = tk.Frame(outer, bg=COLORS["window"])
        status.grid(row=4, column=0, sticky="ew")
        status.columnconfigure(0, weight=1)
        self.status_label = self._label(status, font="small", color="muted", anchor="w")
        self.status_label.grid(row=0, column=0, sticky="ew")
        self._label(status, "Scroll: zoom   \u00b7   Drag: move   \u00b7   Double-click: fit"
                            "   \u00b7   Ctrl+O: open   \u00b7   Ctrl+S: save",
                    font="small", color="muted").grid(row=0, column=1, sticky="e")

        self._paint_noise_buttons()
        self._update_level_text()
        self._show_empty_panels()

    def _draw_logo(self, canvas, size):
        """A rounded accent square with a noisy line that becomes smooth."""
        _round_rect(canvas, 0, 0, size, size, size * 0.26, fill=COLORS["accent"], outline="")
        unit = size / 44.0
        heights = (22, 12, 30, 9, 27, 16, 22, 20, 23, 22, 22)
        points = []
        for index, value in enumerate(heights):
            points += [(8 + index * 2.8) * unit, value * unit]
        canvas.create_line(points, fill=COLORS["accent_text"], width=max(2, int(2.4 * unit)),
                           capstyle="round", joinstyle="round")

    def _place_window(self):
        """A sensible normal size first, then (by default) maximise."""
        try:
            self.root.update_idletasks()
            screen_w = int(self.root.winfo_screenwidth())
            screen_h = int(self.root.winfo_screenheight())
            minimum_w = min(max(self._px(1040), int(self.root.winfo_reqwidth())), screen_w)
            minimum_h = min(self._px(620), screen_h)
            width = max(minimum_w, int(screen_w * 0.82))
            height = max(minimum_h, int(screen_h * 0.82))
            self.root.geometry("%dx%d+%d+%d" % (width, height, max(0, (screen_w - width) // 2),
                                                max(0, (screen_h - height) // 3)))
            self.root.minsize(minimum_w, minimum_h)
        except Exception:
            pass
        if config.GUI_START_MAXIMIZED:
            _maximize(self.root)

    def _on_escape(self):
        if self.gallery is not None and self.gallery.visible:
            self.gallery.close()

    def _toggle_fullscreen(self):
        try:
            self.root.attributes("-fullscreen", not bool(self.root.attributes("-fullscreen")))
        except tk.TclError:
            pass

    # -------------------------------------------------------------- helpers
    def _set_status(self, text, error=False):
        text = " ".join(str(text).split())   # always a single line
        self.status_label.configure(text=text,
                                    fg=COLORS["error"] if error else COLORS["muted"])

    def _set_model_chip(self, text, color):
        size = int(self.chip_dot.cget("width"))
        self.chip_dot.delete("all")
        self.chip_dot.create_oval(1, 1, size - 1, size - 1, fill=color, outline="")
        self.chip_text.configure(text=text)

    def _set_controls_enabled(self, enabled):
        self.browse_button.set_enabled(enabled)
        for button in self.noise_buttons.values():
            button.set_enabled(enabled)
        # No synthetic noise -> the level slider has nothing to control.
        self.level_slider.set_enabled(enabled and self._noise_type() is not None)
        has_result = self.payload is not None
        self.save_button.set_enabled(enabled and has_result)
        self.compare_button.set_enabled(has_result)

    def _paint_noise_buttons(self):
        """Highlight the selected noise type in the selector."""
        for label, button in self.noise_buttons.items():
            button.set_selected(label == self.noise_label)

    def _noise_type(self):
        return NOISE_CHOICES[self.noise_label]

    def _level(self):
        return _clamp(float(self.level_slider.get()), LEVEL_MIN, LEVEL_MAX)

    def _update_level_text(self):
        level = self._level()
        if self._noise_type() is None:
            self.level_text.configure(text="-", fg=COLORS["muted"])
        elif self._noise_type() == "gaussian":
            self.level_text.configure(text="%.2f" % level, fg=COLORS["text"])   # std
        else:
            self.level_text.configure(text="%d%%" % int(round(level * 100)),   # of pixels
                                      fg=COLORS["text"])

    def _show_metrics(self, key, note=None, metrics=None, gain=None):
        """Footer of one card: either a short note or PSNR / SSIM (+ gain)."""
        row = self.metric_rows[key]
        for widget in row.values():
            widget.grid_forget()
        px = self._px
        if metrics is None:
            row["note"].configure(text=note or "")
            row["note"].grid(row=0, column=0, sticky="w")
            return
        row["psnr"].configure(text=utils.format_psnr(metrics["psnr"]))
        row["ssim"].configure(text="%.3f" % metrics["ssim"])
        row["psnr_key"].grid(row=0, column=0, sticky="w", padx=(0, px(6)))
        row["psnr"].grid(row=0, column=1, sticky="w")
        row["ssim_key"].grid(row=0, column=2, sticky="w", padx=(px(18), px(6)))
        row["ssim"].grid(row=0, column=3, sticky="w")
        if gain is not None:
            good = gain >= 0
            color = COLORS["success"] if good else COLORS["error"]
            row["gain"].configure(text="%+.2f dB" % gain, fg=color,
                                  bg=_blend(COLORS["card"], color, 0.16))
            row["gain"].grid(row=0, column=6, sticky="e")

    def _show_empty_panels(self):
        self.image_panels["clean"].set_image(
            None, "Open an image to start\n\nJPG, PNG, BMP, WEBP or TIFF, any size")
        self.image_panels["noisy"].set_image(None, "The noisy version appears here")
        self.image_panels["denoised"].set_image(None, "The cleaned picture appears here")
        for key in ("clean", "noisy", "denoised"):
            self._show_metrics(key, note="")

    # ------------------------------------------------------------- callbacks
    def _on_browse(self):
        if not self.model_ready:
            return
        if self.gallery is None:
            self.gallery = Gallery(self)
        if self.gallery.visible:
            return
        start = Path(self.current_path).parent if self.current_path else None
        self.gallery.open(start, self._on_image_chosen)

    def _on_image_chosen(self, path):
        self.current_path = str(path)
        self.view.reset()
        self._submit_job(reload=True)

    def _on_save(self):
        if self.payload is None or (self.gallery is not None and self.gallery.visible):
            return
        try:
            config.ensure_dirs()
            target = config.OUTPUT_DIR / ("%s_denoised.png" % Path(self.payload["path"]).stem)
            Image.fromarray(utils.to_uint8(self.payload["denoised"])).save(str(target))
        except Exception as exc:
            self._set_status("Could not save the result: %s" % exc, error=True)
        else:
            self._set_status("Saved: %s" % target)

    def _on_noise_type_changed(self, label):
        if label == self.noise_label:
            return
        self.noise_label = label
        if self._noise_type() == "gaussian":
            self.level_slider.set(config.NOISE_FACTOR)
        elif self._noise_type() == "salt_pepper":
            self.level_slider.set(config.SALT_PEPPER_AMOUNT)
        self._paint_noise_buttons()
        self._set_controls_enabled(self.model_ready)
        self._update_level_text()
        self._submit_job()

    def _on_level_released(self):
        self._update_level_text()
        self._submit_job()

    def _compare(self, show_noisy):
        """While the button is held, the Denoised panel shows the noisy input."""
        if self.payload is None:
            return
        key = "noisy" if show_noisy else "denoised"
        self.image_panels["denoised"].set_image(self.payload[key])

    def _submit_job(self, reload=False):
        if not self.model_ready or self.current_path is None:
            return
        self.job_counter += 1
        self.worker.submit({
            "id": self.job_counter,
            "path": self.current_path,
            "reload": bool(reload),
            "noise_type": self._noise_type(),
            "level": self._level(),
        })
        self.busy = True
        self._set_model_chip("Denoising ...", COLORS["warning"])
        self._set_status("Processing %s ..." % Path(self.current_path).name)

    def _on_close(self):
        self._closed = True
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except Exception:
                pass
        self.worker.stop()
        self.root.destroy()

    # --------------------------------------------------- worker -> GUI bridge
    def _poll_results(self):
        if self._closed:
            return
        try:
            while True:
                self._handle_message(self.results.get_nowait())
        except queue.Empty:
            pass
        self._poll_id = self.root.after(POLL_INTERVAL_MS, self._poll_results)

    def _handle_message(self, message):
        kind = message[0]

        if kind == "ready":
            self.input_shape = message[1]
            self.model_ready = True
            self._set_controls_enabled(True)
            self._set_model_chip("Model ready", COLORS["success"])
            self._set_status("Ready. Click \"Open image\" to choose a picture.")

        elif kind == "load_error":
            self._set_model_chip("Model not loaded", COLORS["error"])
            self._set_status(message[1], error=True)

        elif kind == "job_error":
            if message[1] != self.job_counter:
                return                       # an older job; a newer one is running
            self.busy = False
            self._set_model_chip("Model ready", COLORS["success"])
            self._set_status("Could not process the image: %s" % message[2], error=True)

        elif kind == "result":
            if message[1] != self.job_counter:
                return                       # stale result, ignore
            self.busy = False
            self._set_model_chip("Model ready", COLORS["success"])
            self._show_result(message[2])

    def _show_result(self, payload):
        self.payload = payload
        noisy, denoised = payload["noisy_metrics"], payload["denoised_metrics"]

        if noisy is None:
            # "Already noisy": nothing to compare against, so no PSNR / SSIM.
            self.image_panels["clean"].set_image(
                None, "No clean original\n\nYour real photo is repaired as it is:\n"
                      "denoise + deblur (sharpen) + 2x upscale for small photos.")
            self._show_metrics("clean", note="Not available")
            self._show_metrics("noisy", note="Your picture, as loaded")
            self._show_metrics("denoised", note="Repaired: %d x %d px" % payload["denoised"].shape[1::-1])
        else:
            self.image_panels["clean"].set_image(payload["clean"])
            self._show_metrics("clean", note="Clean reference picture")
            self._show_metrics("noisy", metrics=noisy)
            gain = denoised["psnr"] - noisy["psnr"]
            if gain != gain or abs(gain) == float("inf"):    # nan / inf
                gain = None
            self._show_metrics("denoised", metrics=denoised, gain=gain)
        self.image_panels["noisy"].set_image(payload["noisy"])
        self.image_panels["denoised"].set_image(payload["denoised"])
        self._set_controls_enabled(self.model_ready)

        height, width, _channels = payload["noisy"].shape
        source_width, source_height = payload["source_size"]
        self._set_status("%s   \u00b7   original %d x %d px   \u00b7   denoised at %d x %d px"
                         "   \u00b7   %.1f s"
                         % (Path(payload["path"]).name, source_width, source_height,
                            width, height, payload["seconds"]))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def _enable_high_dpi():
    """Ask Windows for sharp (non-blurry) rendering on scaled displays."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
    except ImportError:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _use_dark_title_bar(root):
    """Windows 10 / 11 only: make the title bar dark as well. No-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        root.update_idletasks()
        handle = ctypes.windll.user32.GetParent(root.winfo_id())
        value = ctypes.c_int(1)
        for attribute in (20, 19):           # DWMWA_USE_IMMERSIVE_DARK_MODE (new, old)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    handle, attribute, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass


def main():
    config.configure_console()
    _enable_high_dpi()
    root = tk.Tk()
    DenoisingApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
