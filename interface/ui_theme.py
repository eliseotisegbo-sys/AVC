"""Editorial light-clinical theme inspired by Ghostdesignco (white, stone, obsidian #0E1712, lime #B6FF3B)."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageTk

# Core palette (Ghostdesignco `or or-vert` light editorial aesthetic + clinical CT contrast)
BG_APP = "#FFFFFF"
BG_TOPBAR = "#FFFFFF"
BG_CARD = "#F6F5F3"
BG_CARD_ALT = "#EEEEEA"
BG_OBSIDIAN = "#0E1712"
BG_OBSIDIAN_ALT = "#16211B"
BG_INPUT = "#FFFFFF"

BORDER_CARD = "#E2E2DC"
BORDER_STRONG = "#D1D1CA"
BORDER_FOCUS = "#3A7D00"
BORDER_DARK = "#24332B"

BTN_DARK = "#1C1C1B"
BTN_DARK_HOVER = "#2E2E2C"
BTN_LIGHT = "#EEEEEA"
BTN_LIGHT_HOVER = "#E2E2DC"

ACCENT_TEAL = "#B6FF3B"          # Primary signature lime-volt accent (Ghostdesignco)
ACCENT_TEAL_DARK = "#9BE626"     # Deeper lime for hover / active fills
ACCENT_SOFT = "#ECFBD6"          # Pale lime tint for active states / badges
ACCENT_TEXT = "#3A7D00"          # High-contrast readable green text on white/light surfaces
ACCENT_CYAN = "#7FD619"          # Secondary harmonious lime-green stop
TEXT_ON_ACCENT = "#0B0D0B"

TEXT_PRIMARY = "#1C1C1B"
TEXT_SECONDARY = "#5F5F5C"
TEXT_MUTED = "#8A8A86"
TEXT_LIGHT = "#F5F6F1"
TEXT_LIGHT_MUTED = "#A6B0A8"

# Functional clinical risk badges (legible on light surfaces)
BADGE_RED_BG = "#FEF2F2"
BADGE_RED_BORDER = "#FCA5A5"
BADGE_RED_TEXT = "#B91C1C"

BADGE_AMBER_BG = "#FFFBEB"
BADGE_AMBER_BORDER = "#FCD34D"
BADGE_AMBER_TEXT = "#B45309"

BADGE_GREEN_BG = "#ECFBD6"
BADGE_GREEN_BORDER = "#9BE626"
BADGE_GREEN_TEXT = "#3A7D00"

PAPER_BG = "#FFFFFF"
PAPER_TEXT = "#1C1C1B"
PAPER_MUTED = "#5F5F5C"
PAPER_LINE = "#E2E2DC"

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def make_linear_gradient(
    width: int,
    height: int,
    start_hex: str,
    end_hex: str,
    vertical: bool = False,
) -> Image.Image:
    """Create a smooth RGB linear gradient image using NumPy."""
    w = max(2, int(width))
    h = max(2, int(height))
    c0 = np.array(_hex_to_rgb(start_hex), dtype=np.float32)
    c1 = np.array(_hex_to_rgb(end_hex), dtype=np.float32)

    if vertical:
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        arr = np.broadcast_to(c0 * (1.0 - t) + c1 * t, (h, w, 3))
    else:
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        arr = np.broadcast_to(c0 * (1.0 - t) + c1 * t, (h, w, 3))

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def make_rounded_gradient(
    width: int,
    height: int,
    radius: int,
    start_hex: str,
    end_hex: str,
    vertical: bool = False,
) -> Image.Image:
    """Create an RGBA rounded-rectangle gradient image with clean edges."""
    w = max(4, int(width))
    h = max(4, int(height))
    base = make_linear_gradient(w, h, start_hex, end_hex, vertical=vertical).convert("RGBA")
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), (w - 1, h - 1)], radius=max(0, int(radius)), fill=255)
    base.putalpha(mask)
    return base


def make_progress_gradient_strip(width: int, height: int) -> Image.Image:
    """Create a crisp editorial lime-to-green horizontal gradient fill."""
    return make_linear_gradient(width, height, "#B6FF3B", "#6ED918", vertical=False)


def build_cover_image(img_path: Path | None, width: int, height: int, fallback_hex: str = BG_OBSIDIAN) -> Image.Image:
    """Load an image and cover-scale crop it cleanly to (width, height)."""
    w = max(40, int(width))
    h = max(40, int(height))
    if img_path is not None and img_path.is_file():
        src = Image.open(img_path).convert("RGB")
        sw, sh = src.size
        scale = max(w / float(sw), h / float(sh))
        nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
        resized = src.resize((nw, nh), Image.LANCZOS)
        left = max(0, (nw - w) // 2)
        top = max(0, (nh - h) // 2)
        return resized.crop((left, top, left + w, top + h))
    return make_linear_gradient(w, h, fallback_hex, "#1B2821", vertical=False)


def build_login_backdrop(bg_path: Path | None, width: int, height: int) -> Image.Image:
    """Load the medical background image with cover scaling and an obsidian forest-black scrim."""
    w = max(400, int(width))
    h = max(300, int(height))
    base = build_cover_image(bg_path, w, h, fallback_hex=BG_OBSIDIAN).convert("RGBA")

    # Directional scrim: shows CT scan clearly on the left, deepens toward #0E1712 on the right
    x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    alpha_x = np.clip(0.30 + 0.56 * (x_norm ** 1.25), 0.30, 0.86)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    edge_y = 0.08 * np.abs(2.0 * y_norm - 1.0)
    alpha = np.clip(alpha_x + edge_y, 0.0, 0.90)

    scrim = np.zeros((h, w, 4), dtype=np.uint8)
    scrim[..., 0] = 14
    scrim[..., 1] = 23
    scrim[..., 2] = 18
    scrim[..., 3] = (alpha * 255.0).astype(np.uint8)
    overlay = Image.fromarray(scrim, mode="RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


class GradientButton(tk.Canvas):
    """Crisp dynamic button with hover/press feedback, custom gradient, and loading spinner."""

    def __init__(
        self,
        master: tk.Misc,
        text: str,
        command: Callable[[], None] | None = None,
        width: int = 200,
        height: int = 40,
        radius: int = 6,
        start_hex: str = "#B6FF3B",
        end_hex: str = "#9BE626",
        hover_start_hex: str = "#C7FF66",
        hover_end_hex: str = "#A8F030",
        press_start_hex: str = "#8CD61C",
        press_end_hex: str = "#78C20F",
        text_color: str = TEXT_ON_ACCENT,
        font: tuple[str, int, str] = ("Segoe UI", 10, "bold"),
        bg_parent: str = BG_APP,
    ) -> None:
        super().__init__(
            master,
            width=width,
            height=height,
            bg=bg_parent,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._text = text
        self._command = command
        self._width = int(width)
        self._height = int(height)
        self._radius = int(radius)
        self._start_hex = start_hex
        self._end_hex = end_hex
        self._hover_start_hex = hover_start_hex
        self._hover_end_hex = hover_end_hex
        self._press_start_hex = press_start_hex
        self._press_end_hex = press_end_hex
        self._text_color = text_color
        self._font = font
        self._bg_parent = bg_parent

        self._hovered = False
        self._pressed = False
        self._disabled = False
        self._loading = False
        self._loading_text = ""
        self._spinner_idx = 0
        self._spinner_job: str | None = None
        self._photo_ref: ImageTk.PhotoImage | None = None

        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Configure>", self._on_configure)
        self._redraw()

    def _on_configure(self, event: object) -> None:
        w = int(getattr(event, "width", self._width))
        h = int(getattr(event, "height", self._height))
        if w > 10 and h > 10 and (w != self._width or h != self._height):
            self._width = w
            self._height = h
            self._redraw()

    def _on_enter(self, _e: object) -> None:
        if not self._disabled and not self._loading:
            self._hovered = True
            self._redraw()

    def _on_leave(self, _e: object) -> None:
        self._hovered = False
        self._pressed = False
        self._redraw()

    def _on_press(self, _e: object) -> None:
        if not self._disabled and not self._loading:
            self._pressed = True
            self._redraw()

    def _on_release(self, event: object) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self._redraw()
        if was_pressed and not self._disabled and not self._loading and self._command is not None:
            ex = int(getattr(event, "x", 0))
            ey = int(getattr(event, "y", 0))
            if 0 <= ex <= self._width and 0 <= ey <= self._height:
                self._command()

    def set_text(self, text: str) -> None:
        self._text = text
        self._redraw()

    def set_disabled(self, disabled: bool) -> None:
        self._disabled = disabled
        self.configure(cursor="" if disabled else "hand2")
        self._redraw()

    def set_loading(self, loading: bool, text: str = "Chargement...") -> None:
        self._loading = loading
        self._loading_text = text
        if loading:
            self.configure(cursor="watch")
            self._tick_spinner()
        else:
            if self._spinner_job is not None:
                try:
                    self.after_cancel(self._spinner_job)
                except Exception:
                    pass
                self._spinner_job = None
            self.configure(cursor="" if self._disabled else "hand2")
            self._redraw()

    def _tick_spinner(self) -> None:
        if not self._loading:
            return
        self._spinner_idx = (self._spinner_idx + 1) % len(SPINNER_FRAMES)
        self._redraw()
        self._spinner_job = self.after(85, self._tick_spinner)

    def _redraw(self) -> None:
        self.delete("all")
        w, h = max(40, self._width), max(24, self._height)
        if self._disabled:
            s_hex, e_hex = "#E2E2DC", "#D5D5CE"
            fg = TEXT_MUTED
        elif self._pressed:
            s_hex, e_hex = self._press_start_hex, self._press_end_hex
            fg = self._text_color
        elif self._hovered or self._loading:
            s_hex, e_hex = self._hover_start_hex, self._hover_end_hex
            fg = self._text_color
        else:
            s_hex, e_hex = self._start_hex, self._end_hex
            fg = self._text_color

        grad = make_rounded_gradient(w, h, self._radius, s_hex, e_hex, vertical=False)
        parent_rgb = _hex_to_rgb(self._bg_parent)
        comp = Image.new("RGBA", (w, h), (*parent_rgb, 255))
        comp.alpha_composite(grad)
        self._photo_ref = ImageTk.PhotoImage(comp.convert("RGB"))
        self.create_image(0, 0, image=self._photo_ref, anchor="nw")

        label = f"{SPINNER_FRAMES[self._spinner_idx]}  {self._loading_text}" if self._loading else self._text
        y_off = 1 if self._pressed else 0
        self.create_text(w // 2, h // 2 + y_off, text=label, fill=fg, font=self._font)
