"""AVC-Vision desktop interface: 6-view clinical workflow with local login and gradients."""

from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from config import (
    APP_VERSION,
    DATA_IMAGES_DIR,
    DATA_RESULTS_DIR,
    DEFAULT_CONFIG,
    RASTER_DEFAULT_WINDOW,
    AppConfig,
    HemorrhageConfig,
    IschemiaConfig,
    PreprocessingConfig,
    WindowConfig,
)
from interface.ui_theme import (
    ACCENT_CYAN,
    ACCENT_SOFT,
    ACCENT_TEAL,
    ACCENT_TEAL_DARK,
    ACCENT_TEXT,
    BADGE_AMBER_BG,
    BADGE_AMBER_BORDER,
    BADGE_AMBER_TEXT,
    BADGE_GREEN_BG,
    BADGE_GREEN_BORDER,
    BADGE_GREEN_TEXT,
    BADGE_RED_BG,
    BADGE_RED_BORDER,
    BADGE_RED_TEXT,
    BG_APP,
    BG_CARD,
    BG_CARD_ALT,
    BG_INPUT,
    BG_OBSIDIAN,
    BG_OBSIDIAN_ALT,
    BG_TOPBAR,
    BORDER_CARD,
    BORDER_DARK,
    BORDER_FOCUS,
    BORDER_STRONG,
    BTN_DARK,
    BTN_DARK_HOVER,
    BTN_LIGHT,
    BTN_LIGHT_HOVER,
    PAPER_BG,
    PAPER_LINE,
    PAPER_MUTED,
    PAPER_TEXT,
    SPINNER_FRAMES,
    TEXT_LIGHT,
    TEXT_LIGHT_MUTED,
    TEXT_MUTED,
    TEXT_ON_ACCENT,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    GradientButton,
    build_cover_image,
    build_login_backdrop,
    make_linear_gradient,
    make_progress_gradient_strip,
)
from modules.auth import AuthError, LocalAuthStore, UserAccount
from modules.dicom_reader import (
    DicomLoadError,
    DicomSeries,
    RasterImagesFoundError,
    load_dicom_series,
    load_raster_image_series,
)
from modules.evaluation import (
    BatchEvaluationSummary,
    EvaluationMetrics,
    ExamEvaluationEntry,
    aggregate_batch_evaluation,
    evaluate_segmentation,
)
from modules.preprocessing import (
    PreprocessedSeries,
    PreprocessedSlice,
    apply_median_filter,
    apply_windowing,
    extract_brain_mask,
    preprocess_series,
)
from modules.report import generate_pdf_report
from modules.segmentation import (
    CandidateRegion,
    ExamAnalysisSummary,
    SeriesSegmentation,
    SliceSegmentation,
    apply_manual_brush,
    apply_manual_brush_line,
    build_contour_overlay,
    clear_manual_edits,
    segment_hemorrhage_slice,
    segment_ischemia_slice,
    segment_series,
    set_all_candidates_status,
    set_candidate_status,
    summarize_exam_analysis,
)
from modules.volume import VolumeReport, compute_volume_from_masks

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
LOGIN_BG_PATH = ASSETS_DIR / "login_bg.png"
CARD_IMPORT_IMG = ASSETS_DIR / "card_import.png"
CARD_ANALYSIS_IMG = ASSETS_DIR / "card_analysis.png"
CARD_EVAL_IMG = ASSETS_DIR / "card_evaluation.png"
CARD_REPORT_IMG = ASSETS_DIR / "card_report.png"
ACCENT_TEAL_HOVER = "#9BE626"
TEXT_ON_TEAL = TEXT_ON_ACCENT


@dataclass
class ExamSession:
    """In-memory state for a loaded or discovered local CT exam."""

    exam_label: str
    source: str | list[str]
    raster_mode: bool = False
    series: DicomSeries | None = None
    preprocessed: PreprocessedSeries | None = None
    segmentation: SeriesSegmentation | None = None
    calc_volume: VolumeReport | None = None
    val_volume: VolumeReport | None = None
    summary: ExamAnalysisSummary | None = None
    eval_metrics: EvaluationMetrics | None = None
    elapsed_seconds: float | None = None
    subtitle_hint: str = "À analyser"

    @property
    def is_analyzed(self) -> bool:
        return self.segmentation is not None and self.summary is not None

    @property
    def status_text(self) -> str:
        return "Analysé" if self.is_analyzed else "À analyser"

    @property
    def meta_subtitle(self) -> str:
        if self.series is None:
            return self.subtitle_hint
        g = self.series.geometry
        if g.nominal_slice_spacing_mm is not None:
            return f"{g.num_slices} coupes · {g.nominal_slice_spacing_mm:.1f} mm".replace(".", ",")
        return f"{g.num_slices} coupes · non calibré" if not self.series.is_hu_calibrated else f"{g.num_slices} coupes"


def _fmt_ml(val: float | None) -> str:
    if val is None:
        return "Non calculable"
    return f"{val:.1f} mL".replace(".", ",")


def _describe_location(cx: float, brain_mask: np.ndarray) -> str:
    _, xs = np.nonzero(brain_mask)
    if len(xs) == 0:
        return "Localisation indéterminée"
    mid_x = float(np.mean(xs))
    margin = max(8.0, 0.04 * float(np.max(xs) - np.min(xs)))
    if cx < mid_x - margin:
        return "Côté gauche de l'image (hémisphère droit si axial standard)"
    if cx > mid_x + margin:
        return "Côté droit de l'image (hémisphère gauche si axial standard)"
    return "Zone médiane / centrale"


class StrokeAnalyzerApp(ctk.CTk):
    """AVC-Vision 5-view clinical desktop application."""

    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("green")

        self.title("AVC-Vision")
        self.geometry("1340x860")
        self.minsize(1140, 740)
        self.configure(fg_color=BG_APP)

        # Local auth state
        self.auth_store = LocalAuthStore()
        self.current_user: UserAccount | None = None
        self._auth_mode: str = "login" if self.auth_store.has_users() else "register"
        self._login_bg_photo: ImageTk.PhotoImage | None = None
        self._login_bg_size: tuple[int, int] = (0, 0)
        self._hero_grad_photo: ctk.CTkImage | None = None
        self._card_img_refs: list[ctk.CTkImage] = []
        self._burger_open: bool = False
        self._prog_strip_img = make_progress_gradient_strip(800, 12)
        self._prog_bar_photo: ImageTk.PhotoImage | None = None
        self._prog_fraction: float = 0.02
        self._prog_spinner_idx: int = 0
        self._prog_sweep_pos: float = 0.0
        self._prog_sweep_dir: int = 1
        self._prog_title_base: str = "Analyse en cours : préparation"
        self._prog_result_mode: bool = False

        # Session state
        self.exams: list[ExamSession] = []
        self.active_exam: ExamSession | None = None
        self.current_slice_idx: int = 0
        self.active_view: str = "login"

        # Interactive viewer state
        self.zoom_factor: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.active_tool: str = "none"  # "none" | "zoom" | "pan" | "brush_add" | "brush_erase"
        self.show_overlay: bool = True
        self.view_layer: str = "Superposition"
        self.show_contrast_drawer: bool = False
        self.window_preset: str = "brain"  # "brain" | "ischemia" | "custom"
        self._drag_start: tuple[int, int] | None = None
        self._brush_last_xy: tuple[int, int] | None = None
        self._canvas_img_ref: ImageTk.PhotoImage | None = None
        self._report_img_ref: ctk.CTkImage | None = None
        self._canvas_transform: tuple[float, float, float, int, int] | None = None

        # Runtime parameters
        self.var_median = ctk.BooleanVar(value=DEFAULT_CONFIG.preprocessing.enable_median_filter)
        self.var_brain_mask = ctk.BooleanVar(value=DEFAULT_CONFIG.preprocessing.enable_brain_mask)
        self.var_hem = ctk.BooleanVar(value=True)
        self.var_isc = ctk.BooleanVar(value=True)
        self.window_width_val: float = DEFAULT_CONFIG.window.width
        self.window_center_val: float = DEFAULT_CONFIG.window.center
        self.hem_min_val: float = DEFAULT_CONFIG.hemorrhage.hu_min
        self.hem_max_val: float = DEFAULT_CONFIG.hemorrhage.hu_max
        self.isc_delta_val: float = DEFAULT_CONFIG.ischemia.asymmetry_delta_hu
        self.isc_method_val: str = DEFAULT_CONFIG.ischemia.method

        # Progress worker cancellation and thread-safe queue
        self._cancel_event: threading.Event | None = None
        self._worker_queue: queue.Queue[tuple[object, ...]] = queue.Queue()
        self._analysis_running: bool = False
        self._analysis_start_ts: float = 0.0
        self._eval_entries: list[ExamEvaluationEntry] = []
        self._eval_summary: BatchEvaluationSummary = aggregate_batch_evaluation([])

        self._discover_local_exams()
        self._build_shell()
        self._show_view("login")

    # ------------------------------------------------------------------
    # Compatibility properties (for tests & programmatic inspection)
    # ------------------------------------------------------------------
    @property
    def series(self) -> DicomSeries | None:
        return self.active_exam.series if self.active_exam else None

    @property
    def preprocessed(self) -> PreprocessedSeries | None:
        return self.active_exam.preprocessed if self.active_exam else None

    @property
    def segmentation(self) -> SeriesSegmentation | None:
        return self.active_exam.segmentation if self.active_exam else None

    @property
    def calc_volume(self) -> VolumeReport | None:
        return self.active_exam.calc_volume if self.active_exam else None

    @property
    def val_volume(self) -> VolumeReport | None:
        return self.active_exam.val_volume if self.active_exam else None

    @property
    def eval_metrics(self) -> EvaluationMetrics | None:
        return self.active_exam.eval_metrics if self.active_exam else None

    # ------------------------------------------------------------------
    # Discovery & Shell
    # ------------------------------------------------------------------
    def _discover_local_exams(self) -> None:
        if not DATA_IMAGES_DIR.exists():
            return
        subdirs = sorted(p for p in DATA_IMAGES_DIR.iterdir() if p.is_dir())
        for idx, folder in enumerate(subdirs, start=1):
            label = f"Examen {idx:03d}" if folder.name != "demo_synthetique" else "Démo synthétique"
            self.exams.append(
                ExamSession(
                    exam_label=label,
                    source=str(folder),
                    raster_mode=False,
                    subtitle_hint=f"Dossier local · {folder.name}",
                )
            )

    def _build_shell(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Persistent crisp WHITE editorial topbar (hidden on login view)
        self.topbar = ctk.CTkFrame(self, fg_color=BG_TOPBAR, height=58, corner_radius=0)
        self.topbar.grid(row=0, column=0, sticky="ew")
        self.topbar.grid_propagate(False)
        self.topbar.grid_rowconfigure(0, weight=1)
        self.topbar.grid_columnconfigure(1, weight=1)

        left_bar = ctk.CTkFrame(self.topbar, fg_color="transparent")
        left_bar.grid(row=0, column=0, sticky="w", padx=18, pady=10)

        # Hamburger menu button (≡)
        self.btn_burger = ctk.CTkButton(
            left_bar,
            text="≡",
            font=ctk.CTkFont(size=22, weight="bold"),
            fg_color=BG_CARD,
            hover_color=BG_CARD_ALT,
            text_color=TEXT_PRIMARY,
            border_color=BORDER_CARD,
            border_width=1,
            width=40,
            height=36,
            corner_radius=6,
            command=self._toggle_burger_menu,
        )
        self.btn_burger.pack(side="left", padx=(0, 12))

        # Wordmark with signature #B6FF3B lime dot
        brand_wrap = ctk.CTkFrame(left_bar, fg_color="transparent")
        brand_wrap.pack(side="left", padx=(0, 16))
        ctk.CTkFrame(brand_wrap, fg_color=ACCENT_TEAL, width=10, height=10, corner_radius=2).pack(
            side="left", padx=(0, 6)
        )
        self.btn_brand = ctk.CTkButton(
            brand_wrap,
            text="AVC-Vision",
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color="transparent",
            hover_color=BG_CARD,
            text_color=TEXT_PRIMARY,
            width=102,
            command=lambda: self._show_view("home") if not self._analysis_running else None,
        )
        self.btn_brand.pack(side="left")

        # Minimal topbar primary links (kept concise; full menu in burger drawer)
        self.nav_frame = ctk.CTkFrame(left_bar, fg_color="transparent")
        self.nav_frame.pack(side="left", padx=(0, 12))
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        nav_defs = [
            ("home", "Accueil"),
            ("workspace", "Analyse"),
            ("evaluation", "Évaluation"),
            ("report", "Rapport"),
        ]
        for key, label in nav_defs:
            btn = ctk.CTkButton(
                self.nav_frame,
                text=label,
                fg_color="transparent",
                hover_color=BG_CARD,
                text_color=TEXT_SECONDARY,
                font=ctk.CTkFont(size=12, weight="bold"),
                corner_radius=6,
                height=32,
                width=78 if key != "evaluation" else 90,
                command=lambda target=key: self._navigate_top_tab(target),
            )
            btn.pack(side="left", padx=(0, 3))
            self.nav_buttons[key] = btn

        self.top_actions_frame = ctk.CTkFrame(left_bar, fg_color="transparent")
        self.top_actions_frame.pack(side="left")

        self.btn_top_open = ctk.CTkButton(
            self.top_actions_frame,
            text="Ouvrir DICOM",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_LIGHT,
            font=ctk.CTkFont(size=12, weight="bold"),
            corner_radius=6,
            height=32,
            width=108,
            command=self._on_import_folder,
        )
        self.btn_top_save = ctk.CTkButton(
            self.top_actions_frame,
            text="Enregistrer",
            fg_color=BTN_LIGHT,
            hover_color=BTN_LIGHT_HOVER,
            text_color=TEXT_PRIMARY,
            border_color=BORDER_CARD,
            border_width=1,
            corner_radius=6,
            height=32,
            width=92,
            command=self._on_save_session,
        )
        self.btn_top_report = ctk.CTkButton(
            self.top_actions_frame,
            text="Rapport",
            fg_color=BTN_LIGHT,
            hover_color=BTN_LIGHT_HOVER,
            text_color=TEXT_PRIMARY,
            corner_radius=6,
            height=32,
            width=74,
            command=lambda: self._open_report_view(),
        )

        # Right side: status + active user + Déconnexion
        right_bar = ctk.CTkFrame(self.topbar, fg_color="transparent")
        right_bar.grid(row=0, column=1, sticky="e", padx=18)

        self.lbl_topbar_right = ctk.CTkLabel(
            right_bar,
            text="Session locale",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
        )
        self.lbl_topbar_right.pack(side="left", padx=(0, 12))

        self.lbl_user_session = ctk.CTkLabel(
            right_bar,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=ACCENT_TEXT,
        )
        self.lbl_user_session.pack(side="left", padx=(0, 10))

        self.btn_logout = ctk.CTkButton(
            right_bar,
            text="Déconnexion",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_LIGHT,
            font=ctk.CTkFont(size=11, weight="bold"),
            corner_radius=6,
            height=32,
            width=102,
            command=self._on_logout,
        )
        self.btn_logout.pack(side="left")

        # Subtle bottom hairline under topbar
        self.topbar_sep = ctk.CTkFrame(self, fg_color=BORDER_CARD, height=1, corner_radius=0)
        self.topbar_sep.grid(row=1, column=0, sticky="ew")

        # Main view stack
        self.main_container = ctk.CTkFrame(self, fg_color=BG_APP, corner_radius=0)
        self.main_container.grid(row=2, column=0, sticky="nsew")
        self.main_container.grid_columnconfigure(0, weight=1)
        self.main_container.grid_rowconfigure(0, weight=1)

        self.views: dict[str, ctk.CTkFrame] = {
            "login": ctk.CTkFrame(self.main_container, fg_color=BG_OBSIDIAN, corner_radius=0),
            "home": ctk.CTkFrame(self.main_container, fg_color=BG_APP, corner_radius=0),
            "workspace": ctk.CTkFrame(self.main_container, fg_color=BG_APP, corner_radius=0),
            "progress": ctk.CTkFrame(self.main_container, fg_color=BG_APP, corner_radius=0),
            "evaluation": ctk.CTkFrame(self.main_container, fg_color=BG_APP, corner_radius=0),
            "report": ctk.CTkFrame(self.main_container, fg_color=BG_APP, corner_radius=0),
        }

        self._build_login_view(self.views["login"])
        self._build_home_view(self.views["home"])
        self._build_workspace_view(self.views["workspace"])
        self._build_progress_view(self.views["progress"])
        self._build_evaluation_view(self.views["evaluation"])
        self._build_report_view(self.views["report"])

        # Slide-over obsidian burger navigation drawer (hidden by default)
        self._build_burger_drawer()
        self.bind("<Escape>", lambda _e: self._close_burger_menu())

    def _build_burger_drawer(self) -> None:
        self.burger_drawer = ctk.CTkFrame(
            self,
            fg_color=BG_OBSIDIAN,
            border_color=BORDER_DARK,
            border_width=1,
            width=286,
            corner_radius=0,
        )
        self.burger_drawer.grid_propagate(False)
        self.burger_drawer.grid_columnconfigure(0, weight=1)
        self.burger_drawer.grid_rowconfigure(6, weight=1)

        # Header
        d_head = ctk.CTkFrame(self.burger_drawer, fg_color="transparent")
        d_head.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 14))
        d_head.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            d_head,
            text="NAVIGATION",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=ACCENT_TEAL,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            d_head,
            text="×",
            font=ctk.CTkFont(size=18, weight="bold"),
            fg_color=BG_OBSIDIAN_ALT,
            hover_color="#24352B",
            text_color=TEXT_LIGHT,
            width=32,
            height=30,
            corner_radius=5,
            command=self._close_burger_menu,
        ).grid(row=0, column=1, sticky="e")

        ctk.CTkFrame(self.burger_drawer, fg_color=BORDER_DARK, height=1).grid(
            row=1, column=0, sticky="ew", padx=20, pady=(0, 12)
        )

        # Numbered navigation entries (Ghostdesignco style)
        drawer_items = [
            ("01", "Accueil & Import", "Importer DICOM ou images visuelles", "home"),
            ("02", "Analyse & Visionneuse", "Coupes, seuils et masques", "workspace"),
            ("03", "Évaluation sur lot", "Sensibilité, spécificité et Dice", "evaluation"),
            ("04", "Rapport & Export PDF", "Synthèse et téléchargement PDF", "report"),
        ]
        self.drawer_buttons: dict[str, ctk.CTkButton] = {}
        for r_idx, (num, title, desc, target) in enumerate(drawer_items, start=2):
            row_card = ctk.CTkFrame(self.burger_drawer, fg_color="transparent")
            row_card.grid(row=r_idx, column=0, sticky="ew", padx=16, pady=4)
            row_card.grid_columnconfigure(0, weight=1)
            btn = ctk.CTkButton(
                row_card,
                text=f"{num}   {title}",
                font=ctk.CTkFont(size=14, weight="bold"),
                fg_color="transparent",
                hover_color=BG_OBSIDIAN_ALT,
                text_color=TEXT_LIGHT,
                anchor="w",
                height=38,
                corner_radius=6,
                command=lambda t=target: self._drawer_go(t),
            )
            btn.grid(row=0, column=0, sticky="ew")
            ctk.CTkLabel(
                row_card,
                text=desc,
                font=ctk.CTkFont(size=11),
                text_color=TEXT_LIGHT_MUTED,
                anchor="w",
            ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 4))
            self.drawer_buttons[target] = btn

        # Footer user session block
        d_foot = ctk.CTkFrame(
            self.burger_drawer, fg_color=BG_OBSIDIAN_ALT, border_color=BORDER_DARK, border_width=1, corner_radius=8
        )
        d_foot.grid(row=7, column=0, sticky="ew", padx=18, pady=18)
        d_foot.grid_columnconfigure(0, weight=1)

        self.lbl_drawer_user = ctk.CTkLabel(
            d_foot,
            text="Session locale",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_LIGHT,
            anchor="w",
        )
        self.lbl_drawer_user.grid(row=0, column=0, sticky="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(
            d_foot,
            text="Données conservées sur ce poste.",
            font=ctk.CTkFont(size=10),
            text_color=TEXT_LIGHT_MUTED,
            anchor="w",
        ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 10))
        ctk.CTkButton(
            d_foot,
            text="Déconnexion",
            fg_color=ACCENT_TEAL,
            hover_color=ACCENT_TEAL_DARK,
            text_color=TEXT_ON_ACCENT,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=34,
            corner_radius=6,
            command=lambda: (self._close_burger_menu(), self._on_logout()),
        ).grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 12))

    def _toggle_burger_menu(self) -> None:
        if self._burger_open:
            self._close_burger_menu()
        else:
            self._open_burger_menu()

    def _open_burger_menu(self) -> None:
        if self.active_view == "login":
            return
        self._burger_open = True
        if self.current_user is not None:
            self.lbl_drawer_user.configure(text=self.current_user.full_name)
        for key, btn in self.drawer_buttons.items():
            if key == self.active_view or (key == "workspace" and self.active_view == "progress"):
                btn.configure(fg_color="#1D3326", text_color=ACCENT_TEAL)
            else:
                btn.configure(fg_color="transparent", text_color=TEXT_LIGHT)
        self.burger_drawer.place(x=0, y=58, relheight=1.0)
        self.burger_drawer.lift()

    def _close_burger_menu(self) -> None:
        if hasattr(self, "burger_drawer"):
            self.burger_drawer.place_forget()
        self._burger_open = False

    def _drawer_go(self, target: str) -> None:
        self._close_burger_menu()
        self._navigate_top_tab(target)

    def _navigate_top_tab(self, target: str) -> None:
        if self._analysis_running:
            return
        self._close_burger_menu()
        if target == "report":
            self._open_report_view()
        else:
            self._show_view(target)

    def _show_view(self, view_name: str) -> None:
        self._close_burger_menu()
        self.active_view = view_name
        for name, frame in self.views.items():
            if name == view_name:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_remove()

        if view_name == "login":
            self.topbar.grid_remove()
            self.topbar_sep.grid_remove()
            self._refresh_login_mode()
            self._render_login_backdrop()
            return

        self.topbar.grid()
        self.topbar_sep.grid()

        # Update active nav highlight (Ghostdesignco lime pill)
        for key, btn in self.nav_buttons.items():
            if key == view_name or (key == "workspace" and view_name == "progress"):
                btn.configure(fg_color=ACCENT_SOFT, text_color=ACCENT_TEXT)
            else:
                btn.configure(fg_color="transparent", text_color=TEXT_SECONDARY)

        # Update session badge
        if self.current_user is not None:
            self.lbl_user_session.configure(text=self.current_user.full_name)
        else:
            self.lbl_user_session.configure(text="")

        for widget in self.top_actions_frame.winfo_children():
            widget.pack_forget()

        if view_name == "home":
            self.lbl_topbar_right.configure(text="Hors ligne · données locales")
        elif view_name == "workspace":
            self.btn_top_open.configure(state="normal", fg_color=BTN_DARK, text_color=TEXT_LIGHT)
            self.btn_top_open.pack(side="left", padx=(0, 6))
            self.btn_top_save.pack(side="left")
            self.lbl_topbar_right.configure(text="DICOM / visuel local")
        elif view_name == "progress":
            self.btn_top_open.configure(state="disabled", fg_color=BG_CARD_ALT, text_color=TEXT_MUTED)
            self.btn_top_open.pack(side="left")
            if self.active_exam and self.active_exam.series:
                n = self.active_exam.series.geometry.num_slices
                self.lbl_topbar_right.configure(text=f"{self.active_exam.exam_label} · {n} coupes")
            else:
                self.lbl_topbar_right.configure(text="Analyse en cours")
        elif view_name == "evaluation":
            self.btn_top_open.configure(state="normal", fg_color=BTN_DARK, text_color=TEXT_LIGHT)
            self.btn_top_open.pack(side="left")
            self.lbl_topbar_right.configure(text="Évaluation sur lot")
        elif view_name == "report":
            self.lbl_topbar_right.configure(text="Export PDF")

        if view_name == "home":
            self._refresh_home_recent_exams()
        elif view_name == "workspace":
            self._refresh_workspace_all()
        elif view_name == "evaluation":
            self._refresh_evaluation_view()
        elif view_name == "report":
            self._refresh_report_view()

    # ------------------------------------------------------------------
    # VIEW 0 : Connexion / Entrée (avec image médicale de fond)
    # ------------------------------------------------------------------
    def _build_login_view(self, root: ctk.CTkFrame) -> None:
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(0, weight=1)

        self.login_canvas = tk.Canvas(root, bg=BG_OBSIDIAN, highlightthickness=0, bd=0)
        self.login_canvas.grid(row=0, column=0, sticky="nsew")
        self.login_canvas.bind("<Configure>", self._on_login_canvas_configure)

        # Left editorial branding overlay on the medical CT image
        self.login_eyebrow_win = self.login_canvas.create_text(
            70, 224, text="ANALYSE SCANNER CÉRÉBRAL  ·  HORS LIGNE", fill=ACCENT_TEAL, font=("Segoe UI", 10, "bold"), anchor="nw"
        )
        self.login_brand_win = self.login_canvas.create_text(
            70, 252, text="AVC-Vision", fill=TEXT_LIGHT, font=("Segoe UI", 42, "bold"), anchor="nw"
        )
        self.login_accent_line = self.login_canvas.create_rectangle(
            70, 322, 152, 326, fill=ACCENT_TEAL, outline=""
        )
        self.login_sub_win = self.login_canvas.create_text(
            70,
            344,
            text="Ouvrir une session pour importer, analyser\net documenter des examens DICOM.",
            fill="#E7EBE6",
            font=("Segoe UI", 14),
            anchor="nw",
        )
        self.login_steps_win = self.login_canvas.create_text(
            70,
            426,
            text="01  Importer une série DICOM ou JPG/PNG\n02  Visualiser la détection et corriger les masques\n03  Télécharger le rapport de synthèse PDF",
            fill=TEXT_LIGHT_MUTED,
            font=("Segoe UI", 11),
            anchor="nw",
        )
        self.login_footer_win = self.login_canvas.create_text(
            70,
            660,
            text=f"Version {APP_VERSION} · Stockage strictement local sur ce poste",
            fill="#7D8880",
            font=("Segoe UI", 10),
            anchor="nw",
        )

        # Right crisp WHITE editorial card (Ghostdesignco contrast)
        self.login_card = ctk.CTkFrame(
            self.login_canvas,
            fg_color="#FFFFFF",
            border_color=BORDER_CARD,
            border_width=1,
            corner_radius=12,
            width=412,
        )
        self.login_card_win = self.login_canvas.create_window(
            900, 380, window=self.login_card, anchor="center"
        )

        # Mode switch bar: Connexion / Créer un compte
        mode_row = ctk.CTkFrame(self.login_card, fg_color=BG_CARD, corner_radius=6)
        mode_row.pack(fill="x", padx=28, pady=(26, 18))
        mode_row.grid_columnconfigure(0, weight=1)
        mode_row.grid_columnconfigure(1, weight=1)

        self.btn_mode_login = ctk.CTkButton(
            mode_row,
            text="Connexion",
            height=34,
            corner_radius=5,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda: self._set_auth_mode("login"),
        )
        self.btn_mode_login.grid(row=0, column=0, sticky="ew", padx=3, pady=3)

        self.btn_mode_register = ctk.CTkButton(
            mode_row,
            text="Créer un compte",
            height=34,
            corner_radius=5,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda: self._set_auth_mode("register"),
        )
        self.btn_mode_register.grid(row=0, column=1, sticky="ew", padx=3, pady=3)

        self.lbl_auth_title = ctk.CTkLabel(
            self.login_card,
            text="Connexion",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_auth_title.pack(fill="x", padx=28, pady=(0, 4))

        self.lbl_auth_hint = ctk.CTkLabel(
            self.login_card,
            text="Saisir l'identifiant et le mot de passe.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.lbl_auth_hint.pack(fill="x", padx=28, pady=(0, 14))

        # Full name row (visible only in register mode)
        self.auth_name_wrap = ctk.CTkFrame(self.login_card, fg_color="transparent")
        ctk.CTkLabel(
            self.auth_name_wrap,
            text="NOM COMPLET",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.ent_auth_fullname = ctk.CTkEntry(
            self.auth_name_wrap,
            height=38,
            fg_color=BG_CARD,
            border_color=BORDER_STRONG,
            text_color=TEXT_PRIMARY,
            placeholder_text="Ex. Dr. A. Kossi",
        )
        self.ent_auth_fullname.pack(fill="x")
        self.ent_auth_fullname.bind("<Return>", lambda _e: self._on_auth_submit())

        # Username
        self.auth_user_wrap = ctk.CTkFrame(self.login_card, fg_color="transparent")
        self.auth_user_wrap.pack(fill="x", padx=28, pady=(0, 12))
        ctk.CTkLabel(
            self.auth_user_wrap,
            text="IDENTIFIANT",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.ent_auth_username = ctk.CTkEntry(
            self.auth_user_wrap,
            height=38,
            fg_color=BG_CARD,
            border_color=BORDER_STRONG,
            text_color=TEXT_PRIMARY,
            placeholder_text="Au moins 3 caractères",
        )
        self.ent_auth_username.pack(fill="x")
        self.ent_auth_username.bind("<Return>", lambda _e: self._on_auth_submit())

        # Password + show/hide toggle
        self.auth_pw_wrap = ctk.CTkFrame(self.login_card, fg_color="transparent")
        self.auth_pw_wrap.pack(fill="x", padx=28, pady=(0, 8))
        ctk.CTkLabel(
            self.auth_pw_wrap,
            text="MOT DE PASSE",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        pw_row = ctk.CTkFrame(self.auth_pw_wrap, fg_color="transparent")
        pw_row.pack(fill="x")
        pw_row.grid_columnconfigure(0, weight=1)
        self.ent_auth_password = ctk.CTkEntry(
            pw_row,
            height=38,
            fg_color=BG_CARD,
            border_color=BORDER_STRONG,
            text_color=TEXT_PRIMARY,
            placeholder_text="Saisir le mot de passe",
            show="*",
        )
        self.ent_auth_password.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.ent_auth_password.bind("<Return>", lambda _e: self._on_auth_submit())

        self._show_pw = False
        self.btn_toggle_pw = ctk.CTkButton(
            pw_row,
            text="Afficher",
            width=74,
            height=38,
            fg_color=BTN_LIGHT,
            hover_color=BTN_LIGHT_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=11, weight="bold"),
            corner_radius=6,
            command=self._toggle_password_visibility,
        )
        self.btn_toggle_pw.grid(row=0, column=1)

        # Inline feedback
        self.lbl_auth_error = ctk.CTkLabel(
            self.login_card,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=BADGE_RED_TEXT,
            wraplength=350,
            justify="left",
            anchor="w",
            height=22,
        )
        self.lbl_auth_error.pack(fill="x", padx=28, pady=(2, 8))

        # Signature #B6FF3B Lime Gradient Submit Button
        btn_wrap = ctk.CTkFrame(self.login_card, fg_color="transparent")
        btn_wrap.pack(fill="x", padx=28, pady=(0, 12))
        self.btn_auth_submit = GradientButton(
            btn_wrap,
            text="Entrer",
            command=self._on_auth_submit,
            width=356,
            height=42,
            radius=6,
            bg_parent="#FFFFFF",
        )
        self.btn_auth_submit.pack(fill="x")

        # Subtle note
        ctk.CTkLabel(
            self.login_card,
            text="Comptes enregistrés localement sur ce poste.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
            anchor="center",
        ).pack(fill="x", padx=28, pady=(2, 24))

        last_user = self.auth_store.last_username()
        if last_user:
            self.ent_auth_username.insert(0, last_user)

    def _on_login_canvas_configure(self, event: object) -> None:
        w = int(getattr(event, "width", 1340))
        h = int(getattr(event, "height", 860))
        self._position_login_elements(w, h)
        if abs(w - self._login_bg_size[0]) >= 4 or abs(h - self._login_bg_size[1]) >= 4:
            self._render_login_backdrop(w, h)

    def _position_login_elements(self, w: int, h: int) -> None:
        if not hasattr(self, "login_canvas"):
            return
        left_x = max(44, int(w * 0.055))
        mid_y = max(140, int(h * 0.28))
        self.login_canvas.coords(self.login_eyebrow_win, left_x, mid_y)
        self.login_canvas.coords(self.login_brand_win, left_x, mid_y + 28)
        self.login_canvas.coords(self.login_accent_line, left_x, mid_y + 98, left_x + 82, mid_y + 102)
        self.login_canvas.coords(self.login_sub_win, left_x, mid_y + 120)
        self.login_canvas.coords(self.login_steps_win, left_x, mid_y + 202)
        self.login_canvas.coords(self.login_footer_win, left_x, max(h - 52, mid_y + 290))
        card_x = max(560, int(w * 0.72)) if w >= 980 else w // 2
        self.login_canvas.coords(self.login_card_win, card_x, h // 2)

    def _render_login_backdrop(self, w: int | None = None, h: int | None = None) -> None:
        if not hasattr(self, "login_canvas"):
            return
        cw = w or max(800, self.login_canvas.winfo_width())
        ch = h or max(600, self.login_canvas.winfo_height())
        if cw < 50 or ch < 50:
            cw, ch = 1340, 860
        img = build_login_backdrop(LOGIN_BG_PATH, cw, ch)
        self._login_bg_photo = ImageTk.PhotoImage(img)
        self.login_canvas.delete("bg_img")
        self.login_canvas.create_image(0, 0, image=self._login_bg_photo, anchor="nw", tags="bg_img")
        self.login_canvas.tag_lower("bg_img")
        self._login_bg_size = (cw, ch)
        self._position_login_elements(cw, ch)

    def _set_auth_mode(self, mode: str) -> None:
        self._auth_mode = mode
        self.lbl_auth_error.configure(text="")
        self._refresh_login_mode()

    def _refresh_login_mode(self) -> None:
        if not hasattr(self, "btn_mode_login"):
            return
        is_login = self._auth_mode == "login"
        if is_login:
            self.btn_mode_login.configure(fg_color=BG_OBSIDIAN, text_color=ACCENT_TEAL)
            self.btn_mode_register.configure(fg_color="transparent", text_color=TEXT_SECONDARY)
            self.lbl_auth_title.configure(text="Connexion")
            self.lbl_auth_hint.configure(text="Saisir l'identifiant et le mot de passe.")
            self.auth_name_wrap.pack_forget()
            self.btn_auth_submit.set_text("Entrer")
        else:
            self.btn_mode_register.configure(fg_color=BG_OBSIDIAN, text_color=ACCENT_TEAL)
            self.btn_mode_login.configure(fg_color="transparent", text_color=TEXT_SECONDARY)
            self.lbl_auth_title.configure(text="Créer un compte")
            self.lbl_auth_hint.configure(text="Enregistrer un accès local sur cet ordinateur.")
            self.auth_name_wrap.pack(fill="x", padx=28, pady=(0, 12), before=self.auth_user_wrap)
            self.btn_auth_submit.set_text("Créer et ouvrir")

    def _toggle_password_visibility(self) -> None:
        self._show_pw = not self._show_pw
        self.ent_auth_password.configure(show="" if self._show_pw else "*")
        self.btn_toggle_pw.configure(text="Masquer" if self._show_pw else "Afficher")

    def _on_auth_submit(self) -> None:
        username = self.ent_auth_username.get().strip()
        password = self.ent_auth_password.get()
        full_name = self.ent_auth_fullname.get().strip()
        self.lbl_auth_error.configure(text="")

        try:
            if self._auth_mode == "login":
                account = self.auth_store.authenticate(username, password)
            else:
                account = self.auth_store.register(username, password, full_name=full_name)
        except AuthError as exc:
            self.lbl_auth_error.configure(text=str(exc), text_color=BADGE_RED_TEXT)
            return

        self.current_user = account
        self.ent_auth_password.delete(0, "end")
        self.btn_auth_submit.set_loading(True, text="Ouverture de session...")

        def _enter_app() -> None:
            self.btn_auth_submit.set_loading(False)
            self._show_view("home")

        self.after(280, _enter_app)

    def _on_logout(self) -> None:
        if self._analysis_running:
            messagebox.showinfo("Analyse en cours", "Annuler ou attendre la fin de l'analyse avant de quitter la session.")
            return
        self.current_user = None
        self._auth_mode = "login"
        self.ent_auth_password.delete(0, "end")
        self.lbl_auth_error.configure(text="Session fermée.", text_color=TEXT_SECONDARY)
        self._show_view("login")

    # ------------------------------------------------------------------
    # VIEW 1 : Accueil editorial avec palettes illustrées (Ghostdesignco)
    # ------------------------------------------------------------------
    def _build_home_view(self, root: ctk.CTkFrame) -> None:
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(root, fg_color=BG_APP, corner_radius=0)
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)

        inner = ctk.CTkFrame(scroll, fg_color=BG_APP)
        inner.grid(row=0, column=0, sticky="ew", padx=36, pady=22)
        inner.grid_columnconfigure(0, weight=1)

        # ---- Top Obsidian Hero Strip (#0E1712) ----
        hero = ctk.CTkFrame(
            inner, fg_color=BG_OBSIDIAN, border_color=BORDER_DARK, border_width=1, corner_radius=12
        )
        hero.grid(row=0, column=0, sticky="ew", pady=(0, 20))
        hero.grid_columnconfigure(0, weight=1)

        hero_left = ctk.CTkFrame(hero, fg_color="transparent")
        hero_left.grid(row=0, column=0, sticky="w", padx=28, pady=22)

        badge_box = ctk.CTkFrame(hero_left, fg_color="#1A2C21", border_color=ACCENT_TEAL, border_width=1, corner_radius=4)
        badge_box.pack(anchor="w", pady=(0, 10))
        ctk.CTkLabel(
            badge_box,
            text="POSTE LOCAL  ·  SANS CONNEXION EXTERNE",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=ACCENT_TEAL,
        ).pack(padx=10, pady=3)

        ctk.CTkLabel(
            hero_left,
            text="Choisir une action pour démarrer.",
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color=TEXT_LIGHT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            hero_left,
            text="Importer un dossier DICOM, ouvrir la visionneuse, comparer un lot ou exporter un rapport PDF.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_LIGHT_MUTED,
            anchor="w",
        ).pack(anchor="w", pady=(4, 0))

        hero_right = ctk.CTkFrame(hero, fg_color="transparent")
        hero_right.grid(row=0, column=1, sticky="e", padx=28, pady=22)

        GradientButton(
            hero_right,
            text="Ouvrir un dossier DICOM",
            command=self._on_import_folder,
            width=220,
            height=42,
            radius=6,
            bg_parent=BG_OBSIDIAN,
        ).pack(pady=(0, 8))

        alt_hero = ctk.CTkFrame(hero_right, fg_color="transparent")
        alt_hero.pack()
        ctk.CTkButton(
            alt_hero,
            text="Fichiers DICOM",
            fg_color=BG_OBSIDIAN_ALT,
            hover_color="#233429",
            text_color=TEXT_LIGHT,
            border_color=BORDER_DARK,
            border_width=1,
            font=ctk.CTkFont(size=11, weight="bold"),
            height=28,
            width=106,
            corner_radius=5,
            command=self._on_import_files,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            alt_hero,
            text="JPG/PNG (visuel)",
            fg_color=BG_OBSIDIAN_ALT,
            hover_color="#233429",
            text_color=TEXT_LIGHT_MUTED,
            border_color=BORDER_DARK,
            border_width=1,
            font=ctk.CTkFont(size=11, weight="bold"),
            height=28,
            width=108,
            corner_radius=5,
            command=self._on_import_raster_images,
        ).pack(side="left")

        # ---- Section Header ----
        ctk.CTkLabel(
            inner,
            text="PARCOURS DISPONIBLES",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=ACCENT_TEXT,
            anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=(0, 10))

        # ---- 4 Clear Light Action Palettes with Illustrative Images ----
        cards_grid = ctk.CTkFrame(inner, fg_color="transparent")
        cards_grid.grid(row=2, column=0, sticky="ew", pady=(0, 22))
        for col in range(4):
            cards_grid.grid_columnconfigure(col, weight=1, uniform="homecards")

        self._card_img_refs = []
        action_specs = [
            (
                "01",
                "Importer un scanner",
                "Charger une série DICOM triée ou des coupes JPG/PNG en mode visuel.",
                CARD_IMPORT_IMG,
                "Choisir un dossier",
                self._on_import_folder,
            ),
            (
                "02",
                "Analyser les coupes",
                "Examiner la détection, régler les seuils UH et corriger au pinceau.",
                CARD_ANALYSIS_IMG,
                "Ouvrir la visionneuse",
                lambda: self._show_view("workspace"),
            ),
            (
                "03",
                "Évaluer la précision",
                "Mesurer sensibilité, spécificité et Dice face à des masques de référence.",
                CARD_EVAL_IMG,
                "Ouvrir l'évaluation",
                lambda: self._show_view("evaluation"),
            ),
            (
                "04",
                "Télécharger le rapport",
                "Vérifier le volume mesuré, saisir ABC/2 et exporter la fiche PDF.",
                CARD_REPORT_IMG,
                "Ouvrir le rapport",
                self._open_report_view,
            ),
        ]

        for col, (num, title, desc, img_path, cta_label, cta_cmd) in enumerate(action_specs):
            card = ctk.CTkFrame(
                cards_grid,
                fg_color=BG_CARD,
                border_color=BORDER_CARD,
                border_width=1,
                corner_radius=10,
            )
            card.grid(
                row=0,
                column=col,
                sticky="nsew",
                padx=(0 if col == 0 else 7, 0 if col == 3 else 7),
            )
            card.grid_columnconfigure(0, weight=1)
            card.grid_rowconfigure(3, weight=1)

            pil_img = build_cover_image(img_path, 360, 200, fallback_hex=BG_OBSIDIAN)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(280, 152))
            self._card_img_refs.append(ctk_img)

            img_frame = ctk.CTkFrame(card, fg_color=BG_OBSIDIAN, corner_radius=8, height=152)
            img_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 12))
            img_frame.grid_propagate(False)
            img_frame.grid_columnconfigure(0, weight=1)
            img_frame.grid_rowconfigure(0, weight=1)
            lbl_img = ctk.CTkLabel(img_frame, text="", image=ctk_img)
            lbl_img.grid(row=0, column=0, sticky="nsew")

            ctk.CTkLabel(
                card,
                text=f"{num}  ·  ACTION",
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color=ACCENT_TEXT,
                anchor="w",
            ).grid(row=1, column=0, sticky="w", padx=16, pady=(0, 4))

            ctk.CTkLabel(
                card,
                text=title,
                font=ctk.CTkFont(size=16, weight="bold"),
                text_color=TEXT_PRIMARY,
                anchor="w",
            ).grid(row=2, column=0, sticky="w", padx=16, pady=(0, 4))

            ctk.CTkLabel(
                card,
                text=desc,
                font=ctk.CTkFont(size=12),
                text_color=TEXT_SECONDARY,
                wraplength=240,
                justify="left",
                anchor="nw",
            ).grid(row=3, column=0, sticky="new", padx=16, pady=(0, 14))

            ctk.CTkButton(
                card,
                text=cta_label,
                fg_color=BTN_DARK,
                hover_color=BTN_DARK_HOVER,
                text_color=TEXT_LIGHT,
                font=ctk.CTkFont(size=12, weight="bold"),
                height=36,
                corner_radius=6,
                command=cta_cmd,
            ).grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 16))

        # ---- Recent Exams Strip ----
        recent_card = ctk.CTkFrame(
            inner, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        recent_card.grid(row=3, column=0, sticky="ew")
        recent_card.grid_columnconfigure(0, weight=1)

        r_head = ctk.CTkFrame(recent_card, fg_color="transparent")
        r_head.grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 6))
        r_head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            r_head,
            text="EXAMENS RÉCENTS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            r_head,
            text="Cliquer sur un dossier pour l'ouvrir dans la visionneuse.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
            anchor="e",
        ).grid(row=0, column=1, sticky="e")

        self.home_recent_list = ctk.CTkFrame(recent_card, fg_color="transparent")
        self.home_recent_list.grid(row=1, column=0, sticky="ew", padx=20, pady=(4, 14))
        self.home_recent_list.grid_columnconfigure(0, weight=1)

    def _refresh_home_recent_exams(self) -> None:
        for child in self.home_recent_list.winfo_children():
            child.destroy()

        if not self.exams:
            ctk.CTkLabel(
                self.home_recent_list,
                text="Aucun examen local détecté. Utiliser le bouton « Ouvrir un dossier DICOM » ci-dessus.",
                font=ctk.CTkFont(size=12),
                text_color=TEXT_MUTED,
            ).pack(anchor="w", pady=8)
            return

        for idx, exam in enumerate(self.exams[:5]):
            if idx > 0:
                ctk.CTkFrame(self.home_recent_list, fg_color=BORDER_CARD, height=1).pack(
                    fill="x", pady=4
                )
            row = ctk.CTkFrame(self.home_recent_list, fg_color="transparent")
            row.pack(fill="x", pady=2)
            row.grid_columnconfigure(0, weight=1)

            btn_title = ctk.CTkButton(
                row,
                text=exam.exam_label,
                fg_color="transparent",
                hover_color=BG_CARD_ALT,
                text_color=TEXT_PRIMARY,
                font=ctk.CTkFont(size=13, weight="bold"),
                anchor="w",
                height=26,
                command=lambda ex=exam: self._activate_exam(ex),
            )
            btn_title.grid(row=0, column=0, sticky="w")

            status_color = ACCENT_TEXT if exam.is_analyzed else TEXT_SECONDARY
            ctk.CTkLabel(
                row,
                text=exam.status_text,
                font=ctk.CTkFont(size=12, weight="bold" if exam.is_analyzed else "normal"),
                text_color=status_color,
            ).grid(row=0, column=1, sticky="e", padx=(8, 0))

            ctk.CTkLabel(
                row,
                text=exam.meta_subtitle,
                font=ctk.CTkFont(size=11),
                text_color=TEXT_MUTED,
                anchor="w",
            ).grid(row=1, column=0, columnspan=2, sticky="w", padx=6)

    # ------------------------------------------------------------------
    # VIEW 2 : Workspace Principal (Image 3)
    # ------------------------------------------------------------------
    def _build_workspace_view(self, root: ctk.CTkFrame) -> None:
        root.grid_columnconfigure(0, minsize=250)
        root.grid_columnconfigure(1, weight=1)
        root.grid_columnconfigure(2, minsize=300)
        root.grid_rowconfigure(0, weight=1)

        # ---- Left Column (EXAMENS + FENÊTRAGE) ----
        left_col = ctk.CTkFrame(root, fg_color="transparent")
        left_col.grid(row=0, column=0, sticky="nsew", padx=(14, 10), pady=14)
        left_col.grid_columnconfigure(0, weight=1)

        exams_card = ctk.CTkFrame(
            left_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        exams_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        exams_card.grid_columnconfigure(0, weight=1)

        ex_header = ctk.CTkFrame(exams_card, fg_color="transparent")
        ex_header.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        ex_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            ex_header,
            text="EXAMENS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(
            ex_header,
            text="+ JPG/PNG",
            fg_color="transparent",
            hover_color=BTN_DARK,
            text_color=ACCENT_TEAL,
            font=ctk.CTkFont(size=11),
            width=66,
            height=22,
            command=self._on_import_raster_images,
        ).grid(row=0, column=1, sticky="e")

        self.ws_exams_list = ctk.CTkFrame(exams_card, fg_color="transparent")
        self.ws_exams_list.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))
        self.ws_exams_list.grid_columnconfigure(0, weight=1)

        win_card = ctk.CTkFrame(
            left_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        win_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        win_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            win_card,
            text="FENÊTRAGE",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 8))

        self.btn_win_brain = ctk.CTkButton(
            win_card,
            text="Fenêtre cérébrale · W 80 / L 40",
            fg_color=ACCENT_TEAL,
            hover_color=ACCENT_TEAL_HOVER,
            text_color=TEXT_ON_TEAL,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=40,
            corner_radius=6,
            command=lambda: self._apply_window_preset("brain"),
        )
        self.btn_win_brain.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))

        self.btn_win_ischemia = ctk.CTkButton(
            win_card,
            text="Fenêtre ischémie · W 40 / L 35",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
            corner_radius=6,
            command=lambda: self._apply_window_preset("ischemia"),
        )
        self.btn_win_ischemia.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))

        ctk.CTkButton(
            win_card,
            text="Réinitialiser la vue",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=12),
            height=36,
            corner_radius=6,
            command=self._reset_view,
        ).grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 8))

        self.lbl_win_note = ctk.CTkLabel(
            win_card,
            text="Valeurs de la fenêtre étroite à calibrer.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
            wraplength=215,
            justify="left",
            anchor="w",
        )
        self.lbl_win_note.grid(row=4, column=0, sticky="w", padx=14, pady=(2, 12))

        # ---- Center Column (Toolbar + Black CT Viewport + Slider) ----
        center_col = ctk.CTkFrame(root, fg_color="transparent")
        center_col.grid(row=0, column=1, sticky="nsew", padx=6, pady=14)
        center_col.grid_columnconfigure(0, weight=1)
        center_col.grid_rowconfigure(2, weight=1)

        toolbar = ctk.CTkFrame(center_col, fg_color="transparent")
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self.btn_tool_zoom = ctk.CTkButton(
            toolbar,
            text="Zoom",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            width=72,
            height=34,
            corner_radius=6,
            command=lambda: self._toggle_tool("zoom"),
        )
        self.btn_tool_zoom.pack(side="left", padx=(0, 6))

        self.btn_tool_pan = ctk.CTkButton(
            toolbar,
            text="Déplacer",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            width=88,
            height=34,
            corner_radius=6,
            command=lambda: self._toggle_tool("pan"),
        )
        self.btn_tool_pan.pack(side="left", padx=(0, 6))

        self.btn_tool_contrast = ctk.CTkButton(
            toolbar,
            text="Contraste",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            width=92,
            height=34,
            corner_radius=6,
            command=self._toggle_contrast_drawer,
        )
        self.btn_tool_contrast.pack(side="left", padx=(0, 6))

        self.btn_toggle_overlay = ctk.CTkButton(
            toolbar,
            text="Zone détectée : affichée",
            fg_color=ACCENT_TEAL,
            hover_color=ACCENT_TEAL_HOVER,
            text_color=TEXT_ON_TEAL,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=34,
            corner_radius=6,
            command=self._toggle_overlay_visibility,
        )
        self.btn_toggle_overlay.pack(side="left", padx=(0, 6))

        self.cmb_view_layer = ctk.CTkComboBox(
            toolbar,
            values=[
                "Superposition",
                "Originale fenêtrée",
                "Filtrée (médian)",
                "Masque cérébral",
                "Masque candidats (0/1)",
            ],
            width=165,
            height=34,
            fg_color=BTN_DARK,
            button_color=BORDER_CARD,
            button_hover_color=BTN_DARK_HOVER,
            border_color=BORDER_CARD,
            dropdown_fg_color=BG_CARD,
            text_color=TEXT_PRIMARY,
            state="readonly",
            command=self._on_view_layer_change,
        )
        self.cmb_view_layer.set(self.view_layer)
        self.cmb_view_layer.pack(side="right", padx=(6, 0))

        # Collapsible contrast & threshold drawer (hidden by default to match screenshot)
        self.contrast_drawer = ctk.CTkFrame(
            center_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=8
        )
        self._build_contrast_drawer()

        # Black medical CT canvas with corner HUD
        self.ws_canvas = tk.Canvas(
            center_col,
            bg="#000000",
            highlightthickness=1,
            highlightbackground=BORDER_CARD,
            bd=0,
        )
        self.ws_canvas.grid(row=2, column=0, sticky="nsew")
        self.ws_canvas.bind("<Configure>", lambda _e: self._render_workspace_canvas())
        self.ws_canvas.bind("<Motion>", self._on_ws_canvas_hover)
        self.ws_canvas.bind("<ButtonPress-1>", self._on_ws_canvas_press)
        self.ws_canvas.bind("<B1-Motion>", self._on_ws_canvas_drag)
        self.ws_canvas.bind("<ButtonRelease-1>", self._on_ws_canvas_release)
        self.ws_canvas.bind("<Button-3>", self._on_ws_canvas_right_click)
        self.ws_canvas.bind("<MouseWheel>", self._on_ws_canvas_wheel)

        # Bottom slice slider bar
        slider_bar = ctk.CTkFrame(center_col, fg_color="transparent")
        slider_bar.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        slider_bar.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            slider_bar, text="Coupe", font=ctk.CTkFont(size=12), text_color=TEXT_SECONDARY
        ).grid(row=0, column=0, padx=(0, 12))

        self.ws_slider = ctk.CTkSlider(
            slider_bar,
            from_=0,
            to=1,
            number_of_steps=1,
            button_color="#2563EB",
            button_hover_color="#3B82F6",
            progress_color="#2563EB",
            fg_color="#E2E8F0",
            command=self._on_ws_slider_change,
        )
        self.ws_slider.grid(row=0, column=1, sticky="ew", padx=4)

        self.lbl_ws_slice_counter = ctk.CTkLabel(
            slider_bar,
            text="- / -",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            width=72,
            anchor="e",
        )
        self.lbl_ws_slice_counter.grid(row=0, column=2, padx=(10, 0))

        # ---- Right Column (ANALYSE + RÉSULTAT) ----
        right_col = ctk.CTkFrame(root, fg_color="transparent")
        right_col.grid(row=0, column=2, sticky="nsew", padx=(10, 14), pady=10)
        right_col.grid_columnconfigure(0, weight=1)

        analyse_card = ctk.CTkFrame(
            right_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        analyse_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        analyse_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            analyse_card,
            text="ANALYSE",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(8, 4))

        self.ws_step_labels: list[ctk.CTkLabel] = []
        steps_titles = [
            "1 · Filtrage du bruit",
            "2 · Extraction du cerveau",
            "3 · Détection",
            "4 · Segmentation",
            "5 · Volume",
        ]
        for idx, title in enumerate(steps_titles, start=1):
            s_row = ctk.CTkFrame(analyse_card, fg_color="transparent")
            s_row.grid(row=idx, column=0, sticky="ew", padx=14, pady=1)
            s_row.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                s_row, text=title, font=ctk.CTkFont(size=12), text_color=TEXT_PRIMARY, anchor="w"
            ).grid(row=0, column=0, sticky="w")
            st_lbl = ctk.CTkLabel(
                s_row, text="en attente", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED, anchor="e"
            )
            st_lbl.grid(row=0, column=1, sticky="e")
            self.ws_step_labels.append(st_lbl)

        run_btn_wrap = ctk.CTkFrame(analyse_card, fg_color="transparent")
        run_btn_wrap.grid(row=6, column=0, sticky="ew", padx=14, pady=(8, 10))
        self.btn_run_analysis = GradientButton(
            run_btn_wrap,
            text="Lancer l'analyse complète",
            command=self._on_run_full_pipeline,
            width=260,
            height=36,
            radius=6,
            bg_parent=BG_CARD,
        )
        self.btn_run_analysis.pack(fill="x")

        # Result Card
        result_card = ctk.CTkFrame(
            right_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        result_card.grid(row=1, column=0, sticky="ew")
        result_card.grid_columnconfigure(0, weight=1)

        self.lbl_result_header = ctk.CTkLabel(
            result_card,
            text="RÉSULTAT",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.lbl_result_header.grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        self.result_badge_frame = ctk.CTkFrame(
            result_card,
            fg_color=BG_CARD_ALT,
            border_color=BORDER_CARD,
            border_width=1,
            corner_radius=12,
        )
        self.result_badge_frame.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 4))
        self.lbl_result_badge = ctk.CTkLabel(
            self.result_badge_frame,
            text="En attente d'analyse",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
        )
        self.lbl_result_badge.pack(padx=10, pady=2)

        self.lbl_result_big_vol = ctk.CTkLabel(
            result_card,
            text="—",
            font=ctk.CTkFont(size=25, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_result_big_vol.grid(row=2, column=0, sticky="w", padx=14, pady=(0, 0))

        self.lbl_result_vol_sub = ctk.CTkLabel(
            result_card,
            text="Volume détecté",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.lbl_result_vol_sub.grid(row=3, column=0, sticky="w", padx=14, pady=(0, 6))

        # Divider
        ctk.CTkFrame(result_card, fg_color=BORDER_CARD, height=1).grid(
            row=4, column=0, sticky="ew", padx=14, pady=2
        )

        row_max = ctk.CTkFrame(result_card, fg_color="transparent")
        row_max.grid(row=5, column=0, sticky="ew", padx=14, pady=2)
        row_max.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(row_max, text="Plus grande zone", font=ctk.CTkFont(size=12), text_color=TEXT_SECONDARY).grid(
            row=0, column=0, sticky="w"
        )
        self.lbl_result_largest = ctk.CTkLabel(
            row_max, text="—", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY
        )
        self.lbl_result_largest.grid(row=0, column=1, sticky="e")

        ctk.CTkFrame(result_card, fg_color=BORDER_CARD, height=1).grid(
            row=6, column=0, sticky="ew", padx=14, pady=2
        )

        row_slices = ctk.CTkFrame(result_card, fg_color="transparent")
        row_slices.grid(row=7, column=0, sticky="ew", padx=14, pady=2)
        row_slices.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            row_slices, text="Coupes concernées", font=ctk.CTkFont(size=12), text_color=TEXT_SECONDARY
        ).grid(row=0, column=0, sticky="w")
        self.lbl_result_slices = ctk.CTkLabel(
            row_slices, text="—", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY
        )
        self.lbl_result_slices.grid(row=0, column=1, sticky="e")

        review_row = ctk.CTkFrame(result_card, fg_color="transparent")
        review_row.grid(row=8, column=0, sticky="ew", padx=14, pady=(6, 4))
        review_row.grid_columnconfigure(0, weight=1)

        self.btn_review_candidates = ctk.CTkButton(
            review_row,
            text="Revue zones",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=11),
            height=26,
            corner_radius=6,
            command=self._open_review_modal,
        )
        self.btn_review_candidates.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_brush_add = ctk.CTkButton(
            review_row,
            text="+ Masque",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=11),
            width=72,
            height=26,
            corner_radius=6,
            command=lambda: self._toggle_tool("brush_add"),
        )
        self.btn_brush_add.grid(row=0, column=1, padx=(0, 4))

        self.btn_brush_erase = ctk.CTkButton(
            review_row,
            text="- Gomme",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=11),
            width=70,
            height=26,
            corner_radius=6,
            command=lambda: self._toggle_tool("brush_erase"),
        )
        self.btn_brush_erase.grid(row=0, column=2)

        ctk.CTkLabel(
            result_card,
            text="Vérifier chaque zone détectée avant validation clinique.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
            wraplength=260,
            justify="left",
            anchor="w",
        ).grid(row=9, column=0, sticky="w", padx=14, pady=(2, 10))

    def _build_contrast_drawer(self) -> None:
        d = self.contrast_drawer
        row1 = ctk.CTkFrame(d, fg_color="transparent")
        row1.pack(fill="x", padx=12, pady=(8, 4))

        ctk.CTkLabel(row1, text="W :", font=ctk.CTkFont(size=12)).pack(side="left")
        self.ent_w = ctk.CTkEntry(row1, width=60, height=26)
        self.ent_w.insert(0, str(int(self.window_width_val)))
        self.ent_w.bind("<Return>", lambda _e: self._apply_custom_drawer_params(run_seg=False))
        self.ent_w.pack(side="left", padx=(4, 10))

        ctk.CTkLabel(row1, text="L :", font=ctk.CTkFont(size=12)).pack(side="left")
        self.ent_l = ctk.CTkEntry(row1, width=60, height=26)
        self.ent_l.insert(0, str(int(self.window_center_val)))
        self.ent_l.bind("<Return>", lambda _e: self._apply_custom_drawer_params(run_seg=False))
        self.ent_l.pack(side="left", padx=(4, 12))

        ctk.CTkCheckBox(row1, text="Médian 3x3", variable=self.var_median, font=ctk.CTkFont(size=11)).pack(
            side="left", padx=6
        )
        ctk.CTkCheckBox(row1, text="Masque cerveau", variable=self.var_brain_mask, font=ctk.CTkFont(size=11)).pack(
            side="left", padx=6
        )

        row2 = ctk.CTkFrame(d, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=(2, 8))

        ctk.CTkCheckBox(row2, text="Hémorragie", variable=self.var_hem, font=ctk.CTkFont(size=11)).pack(
            side="left", padx=(0, 6)
        )
        self.ent_hem_min = ctk.CTkEntry(row2, width=48, height=26)
        self.ent_hem_min.insert(0, str(int(self.hem_min_val)))
        self.ent_hem_min.pack(side="left", padx=2)
        self.ent_hem_max = ctk.CTkEntry(row2, width=48, height=26)
        self.ent_hem_max.insert(0, str(int(self.hem_max_val)))
        self.ent_hem_max.pack(side="left", padx=(2, 10))

        ctk.CTkCheckBox(row2, text="Ischémie", variable=self.var_isc, font=ctk.CTkFont(size=11)).pack(
            side="left", padx=(0, 4)
        )
        self.cmb_isc_method = ctk.CTkComboBox(
            row2, values=["asymmetry", "kmeans"], width=102, height=26, state="readonly"
        )
        self.cmb_isc_method.set(self.isc_method_val)
        self.cmb_isc_method.pack(side="left", padx=4)

        ctk.CTkLabel(row2, text="Δ:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(4, 2))
        self.ent_isc_delta = ctk.CTkEntry(row2, width=44, height=26)
        self.ent_isc_delta.insert(0, str(self.isc_delta_val))
        self.ent_isc_delta.pack(side="left", padx=2)

        ctk.CTkButton(
            row2,
            text="Appliquer",
            fg_color=ACCENT_TEAL,
            hover_color=ACCENT_TEAL_HOVER,
            text_color=TEXT_ON_TEAL,
            font=ctk.CTkFont(size=11, weight="bold"),
            width=82,
            height=26,
            command=lambda: self._apply_custom_drawer_params(run_seg=True),
        ).pack(side="right", padx=4)

    # ------------------------------------------------------------------
    # VIEW 3 : Présentation animée de l'analyse & synthèse des résultats
    # ------------------------------------------------------------------
    def _build_progress_view(self, root: ctk.CTkFrame) -> None:
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, minsize=340)
        root.grid_rowconfigure(1, weight=1)

        # Top Obsidian Editorial Banner (#0E1712)
        banner = ctk.CTkFrame(
            root, fg_color=BG_OBSIDIAN, border_color=BORDER_DARK, border_width=1, corner_radius=12
        )
        banner.grid(row=0, column=0, sticky="ew", padx=(24, 12), pady=(16, 12))
        banner.grid_columnconfigure(0, weight=1)

        top_row = ctk.CTkFrame(banner, fg_color="transparent")
        top_row.grid(row=0, column=0, sticky="ew", padx=20, pady=(14, 8))
        top_row.grid_columnconfigure(0, weight=1)

        self.lbl_prog_title = ctk.CTkLabel(
            top_row,
            text="Analyse en cours : préparation",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=TEXT_LIGHT,
            anchor="w",
        )
        self.lbl_prog_title.grid(row=0, column=0, sticky="w")

        self.btn_prog_cancel = ctk.CTkButton(
            top_row,
            text="Annuler",
            fg_color=BG_OBSIDIAN_ALT,
            hover_color="#283A30",
            text_color=TEXT_LIGHT,
            border_color=BORDER_DARK,
            border_width=1,
            width=92,
            height=30,
            corner_radius=6,
            command=self._on_cancel_analysis,
        )
        self.btn_prog_cancel.grid(row=0, column=1, sticky="e")

        self.prog_bar_canvas = tk.Canvas(
            banner,
            height=10,
            bg="#1B2A22",
            highlightthickness=0,
            bd=0,
        )
        self.prog_bar_canvas.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 8))
        self.prog_bar_canvas.bind("<Configure>", lambda _e: self._draw_prog_gradient_bar(self._prog_fraction))
        self._draw_prog_gradient_bar(0.04)

        bot_row = ctk.CTkFrame(banner, fg_color="transparent")
        bot_row.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 14))
        bot_row.grid_columnconfigure(0, weight=1)

        self.lbl_prog_sub = ctk.CTkLabel(
            bot_row,
            text="Traitement coupe par coupe sur ce poste.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_LIGHT_MUTED,
        )
        self.lbl_prog_sub.grid(row=0, column=0, sticky="w")

        self.lbl_prog_timer = ctk.CTkLabel(
            bot_row,
            text="Temps écoulé : 0,0 s",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=ACCENT_TEAL,
        )
        self.lbl_prog_timer.grid(row=0, column=1, sticky="e")

        # Center Obsidian CT Scanning Viewport (live lime sweep line during run)
        self.prog_canvas = tk.Canvas(
            root,
            bg="#000000",
            highlightthickness=1,
            highlightbackground=BORDER_DARK,
            bd=0,
        )
        self.prog_canvas.grid(row=1, column=0, sticky="nsew", padx=(24, 12), pady=(0, 20))
        self.prog_canvas.bind("<Configure>", lambda _e: self._render_progress_canvas())
        self.prog_canvas.bind("<MouseWheel>", self._on_ws_canvas_wheel)

        # Right Column: Steps card + Results showcase card (revealed on completion)
        right_prog = ctk.CTkFrame(root, fg_color="transparent")
        right_prog.grid(row=0, column=1, rowspan=2, sticky="new", padx=(6, 24), pady=16)
        right_prog.grid_columnconfigure(0, weight=1)

        self.prog_steps_card = ctk.CTkFrame(
            right_prog, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=12
        )
        self.prog_steps_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.prog_steps_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.prog_steps_card,
            text="ÉTAPES DU TRAITEMENT",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=ACCENT_TEXT,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(14, 8))

        self.prog_step_labels: list[tuple[ctk.CTkLabel, ctk.CTkLabel]] = []
        step_names = [
            "01 · Filtrage du bruit",
            "02 · Extraction du cerveau",
            "03 · Détection",
            "04 · Segmentation",
            "05 · Calcul du volume",
        ]
        for idx, sname in enumerate(step_names, start=1):
            r = ctk.CTkFrame(self.prog_steps_card, fg_color="transparent")
            r.grid(row=idx, column=0, sticky="ew", padx=18, pady=6)
            r.grid_columnconfigure(0, weight=1)
            name_lbl = ctk.CTkLabel(r, text=sname, font=ctk.CTkFont(size=12), text_color=TEXT_MUTED, anchor="w")
            name_lbl.grid(row=0, column=0, sticky="w")
            stat_lbl = ctk.CTkLabel(r, text="en attente", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED, anchor="e")
            stat_lbl.grid(row=0, column=1, sticky="e")
            self.prog_step_labels.append((name_lbl, stat_lbl))

            if idx < len(step_names):
                ctk.CTkFrame(self.prog_steps_card, fg_color=BORDER_CARD, height=1).grid(
                    row=idx, column=0, sticky="sew", padx=18
                )

        self.lbl_prog_stage_desc = ctk.CTkLabel(
            self.prog_steps_card,
            text="Le défilement des coupes à la molette reste actif pendant l'analyse.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SECONDARY,
            wraplength=280,
            justify="left",
            anchor="w",
        )
        self.lbl_prog_stage_desc.grid(row=6, column=0, sticky="w", padx=18, pady=(12, 16))

        # Result Presentation Card (shown cleanly when pipeline finishes)
        self.prog_result_card = ctk.CTkFrame(
            right_prog, fg_color=BG_OBSIDIAN, border_color=ACCENT_TEAL, border_width=1, corner_radius=12
        )
        self.prog_result_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.prog_result_card,
            text="RÉSULTAT DE L'ANALYSE",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=ACCENT_TEAL,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(16, 4))

        self.lbl_prog_res_badge = ctk.CTkLabel(
            self.prog_result_card,
            text="Analyse terminée",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=TEXT_LIGHT,
            anchor="w",
        )
        self.lbl_prog_res_badge.grid(row=1, column=0, sticky="w", padx=18, pady=(0, 6))

        self.lbl_prog_res_vol = ctk.CTkLabel(
            self.prog_result_card,
            text="—",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=ACCENT_TEAL,
            anchor="w",
        )
        self.lbl_prog_res_vol.grid(row=2, column=0, sticky="w", padx=18, pady=(0, 4))

        self.lbl_prog_res_desc = ctk.CTkLabel(
            self.prog_result_card,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#DCE2DC",
            wraplength=286,
            justify="left",
            anchor="w",
        )
        self.lbl_prog_res_desc.grid(row=3, column=0, sticky="w", padx=18, pady=(0, 14))

        pdf_p_wrap = ctk.CTkFrame(self.prog_result_card, fg_color="transparent")
        pdf_p_wrap.grid(row=4, column=0, sticky="ew", padx=18, pady=(0, 8))
        GradientButton(
            pdf_p_wrap,
            text="Télécharger le rapport PDF",
            command=self._open_report_view,
            width=280,
            height=40,
            radius=6,
            bg_parent=BG_OBSIDIAN,
        ).pack(fill="x")

        ctk.CTkButton(
            self.prog_result_card,
            text="Inspecter les coupes",
            fg_color=BG_OBSIDIAN_ALT,
            hover_color="#233429",
            text_color=TEXT_LIGHT,
            border_color=BORDER_DARK,
            border_width=1,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=36,
            corner_radius=6,
            command=lambda: self._show_view("workspace"),
        ).grid(row=5, column=0, sticky="ew", padx=18, pady=(0, 16))

    # ------------------------------------------------------------------
    # VIEW 4 : Évaluation sur CQ500 (Image 4)
    # ------------------------------------------------------------------
    def _build_evaluation_view(self, root: ctk.CTkFrame) -> None:
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(root, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 14))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="Évaluation sur CQ500",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        btn_grp = ctk.CTkFrame(header, fg_color="transparent")
        btn_grp.grid(row=0, column=1, sticky="e")

        ctk.CTkButton(
            btn_grp,
            text="Retour à l'analyse",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            height=36,
            corner_radius=6,
            command=lambda: self._show_view("workspace" if self.active_exam else "home"),
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_grp,
            text="Réinitialiser",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_SECONDARY,
            height=36,
            width=105,
            corner_radius=6,
            command=self._on_reset_evaluation,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_grp,
            text="Évaluer un lot",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            height=36,
            width=120,
            corner_radius=6,
            command=self._on_run_batch_evaluation,
        ).pack(side="left", padx=(0, 8))

        GradientButton(
            btn_grp,
            text="Lancer l'évaluation",
            command=self._on_run_evaluation,
            width=165,
            height=36,
            radius=6,
            bg_parent=BG_APP,
        ).pack(side="left")

        # 4 KPI Cards with functional gradient top accent bars
        kpi_row = ctk.CTkFrame(root, fg_color="transparent")
        kpi_row.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 16))
        for col in range(4):
            kpi_row.grid_columnconfigure(col, weight=1)

        self.eval_kpi_labels: dict[str, ctk.CTkLabel] = {}
        self.eval_kpi_subs: dict[str, ctk.CTkLabel] = {}
        kpi_defs = [
            ("sens", "SENSIBILITÉ", "à calculer", "#14B8A6", "#2DD4BF"),
            ("spec", "SPÉCIFICITÉ", "à calculer", "#0EA5E9", "#38BDF8"),
            ("dice", "DICE MOYEN (SEG-CQ500)", "à calculer", "#10B981", "#34D399"),
            ("time", "TEMPS MOYEN", "cible : < 15 s", "#F59E0B", "#FBBF24"),
        ]
        self._kpi_strip_refs: list[ctk.CTkImage] = []
        for col, (key, title, sub, c_start, c_end) in enumerate(kpi_defs):
            card = ctk.CTkFrame(
                kpi_row, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
            )
            card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0 if col == 3 else 6))
            strip_img = make_linear_gradient(280, 4, c_start, c_end, vertical=False)
            strip_ctk = ctk.CTkImage(light_image=strip_img, dark_image=strip_img, size=(280, 4))
            self._kpi_strip_refs.append(strip_ctk)
            ctk.CTkLabel(card, text="", image=strip_ctk, height=4).pack(fill="x", padx=1, pady=(1, 0))
            ctk.CTkLabel(
                card, text=title, font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_SECONDARY, anchor="w"
            ).pack(anchor="w", padx=16, pady=(10, 4))
            val_lbl = ctk.CTkLabel(
                card, text="—", font=ctk.CTkFont(size=24, weight="bold"), text_color=TEXT_PRIMARY, anchor="w"
            )
            val_lbl.pack(anchor="w", padx=16, pady=(0, 2))
            sub_lbl = ctk.CTkLabel(card, text=sub, font=ctk.CTkFont(size=11), text_color=TEXT_MUTED, anchor="w")
            sub_lbl.pack(anchor="w", padx=16, pady=(0, 14))
            self.eval_kpi_labels[key] = val_lbl
            self.eval_kpi_subs[key] = sub_lbl

        # Bottom 2-column area (Results table + Confusion matrix)
        bottom = ctk.CTkFrame(root, fg_color="transparent")
        bottom.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 24))
        bottom.grid_columnconfigure(0, weight=2)
        bottom.grid_columnconfigure(1, weight=1)
        bottom.grid_rowconfigure(0, weight=1)

        table_card = ctk.CTkFrame(
            bottom, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        table_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        table_card.grid_columnconfigure(0, weight=1)
        table_card.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            table_card,
            text="RÉSULTATS PAR EXAMEN",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(14, 10))

        self.eval_table_frame = ctk.CTkScrollableFrame(table_card, fg_color="transparent")
        self.eval_table_frame.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

        cm_card = ctk.CTkFrame(
            bottom, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        cm_card.grid(row=0, column=1, sticky="new")
        cm_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            cm_card,
            text="MATRICE DE CONFUSION",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(14, 10))

        cm_grid = ctk.CTkFrame(cm_card, fg_color="transparent")
        cm_grid.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 10))
        for c in range(3):
            cm_grid.grid_columnconfigure(c, weight=1)

        ctk.CTkLabel(cm_grid, text="", font=ctk.CTkFont(size=11)).grid(row=0, column=0)
        ctk.CTkLabel(cm_grid, text="PRÉDIT +", font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=0, column=1, pady=4
        )
        ctk.CTkLabel(cm_grid, text="PRÉDIT −", font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=0, column=2, pady=4
        )
        ctk.CTkFrame(cm_grid, fg_color=BORDER_CARD, height=1).grid(row=1, column=0, columnspan=3, sticky="ew", pady=4)

        ctk.CTkLabel(cm_grid, text="Réel +", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=2, column=0, sticky="w", pady=6
        )
        self.lbl_cm_vp = ctk.CTkLabel(cm_grid, text="VP —", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY)
        self.lbl_cm_vp.grid(row=2, column=1, pady=6)
        self.lbl_cm_fn = ctk.CTkLabel(cm_grid, text="FN —", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY)
        self.lbl_cm_fn.grid(row=2, column=2, pady=6)

        ctk.CTkFrame(cm_grid, fg_color=BORDER_CARD, height=1).grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)

        ctk.CTkLabel(cm_grid, text="Réel −", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_SECONDARY).grid(
            row=4, column=0, sticky="w", pady=6
        )
        self.lbl_cm_fp = ctk.CTkLabel(cm_grid, text="FP —", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY)
        self.lbl_cm_fp.grid(row=4, column=1, pady=6)
        self.lbl_cm_vn = ctk.CTkLabel(cm_grid, text="VN —", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY)
        self.lbl_cm_vn.grid(row=4, column=2, pady=6)

        ctk.CTkLabel(
            cm_card,
            text="Seuils réglés sur un tiers des examens, test sur les autres.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
            wraplength=280,
            justify="left",
            anchor="w",
        ).grid(row=2, column=0, sticky="w", padx=18, pady=(6, 16))

    # ------------------------------------------------------------------
    # VIEW 5 : Rapport d'analyse & Export (Image 1)
    # ------------------------------------------------------------------
    def _build_report_view(self, root: ctk.CTkFrame) -> None:
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(0, weight=1)

        container = ctk.CTkFrame(root, fg_color="transparent")
        container.grid(row=0, column=0, sticky="nsew", padx=32, pady=24)
        container.grid_columnconfigure(0, weight=2)
        container.grid_columnconfigure(1, minsize=310)
        container.grid_rowconfigure(0, weight=1)

        # Left White Paper Document Card
        self.paper_card = ctk.CTkFrame(container, fg_color=PAPER_BG, corner_radius=10)
        self.paper_card.grid(row=0, column=0, sticky="new", padx=(0, 22))
        self.paper_card.grid_columnconfigure(0, weight=1)

        p_head = ctk.CTkFrame(self.paper_card, fg_color="transparent")
        p_head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 12))
        p_head.grid_columnconfigure(0, weight=1)

        self.lbl_paper_title = ctk.CTkLabel(
            p_head,
            text="Rapport d'analyse · Examen",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=PAPER_TEXT,
            anchor="w",
        )
        self.lbl_paper_title.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            p_head,
            text="Aide à la décision",
            font=ctk.CTkFont(size=12),
            text_color=PAPER_MUTED,
            anchor="e",
        ).grid(row=0, column=1, sticky="e")

        ctk.CTkFrame(self.paper_card, fg_color="#334155", height=2).grid(
            row=1, column=0, sticky="ew", padx=28, pady=(0, 10)
        )

        self.paper_rows_frame = ctk.CTkFrame(self.paper_card, fg_color="transparent")
        self.paper_rows_frame.grid(row=2, column=0, sticky="ew", padx=28)
        self.paper_rows_frame.grid_columnconfigure(0, weight=1)

        self.paper_kv_labels: dict[str, ctk.CTkLabel] = {}
        kv_names = [
            ("type", "Type suspecté"),
            ("volume", "Volume détecté"),
            ("largest", "Plus grande zone"),
            ("slices", "Coupes concernées"),
            ("window", "Fenêtre utilisée"),
        ]
        for idx, (key, title) in enumerate(kv_names):
            r = ctk.CTkFrame(self.paper_rows_frame, fg_color="transparent")
            r.pack(fill="x", pady=6)
            r.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(r, text=title, font=ctk.CTkFont(size=12), text_color=PAPER_MUTED).grid(
                row=0, column=0, sticky="w"
            )
            val_lbl = ctk.CTkLabel(
                r, text="—", font=ctk.CTkFont(size=12, weight="bold"), text_color=PAPER_TEXT
            )
            val_lbl.grid(row=0, column=1, sticky="e")
            self.paper_kv_labels[key] = val_lbl
            if idx < len(kv_names) - 1:
                ctk.CTkFrame(self.paper_rows_frame, fg_color=PAPER_LINE, height=1).pack(fill="x", pady=2)

        # Thumbnail + explanation row inside white card
        preview_row = ctk.CTkFrame(self.paper_card, fg_color="transparent")
        preview_row.grid(row=3, column=0, sticky="ew", padx=28, pady=(16, 16))
        preview_row.grid_columnconfigure(1, weight=1)

        thumb_box = ctk.CTkFrame(preview_row, fg_color="#000000", corner_radius=8, width=240, height=175)
        thumb_box.grid(row=0, column=0, sticky="w", padx=(0, 18))
        thumb_box.grid_propagate(False)
        thumb_box.grid_columnconfigure(0, weight=1)
        thumb_box.grid_rowconfigure(0, weight=1)

        self.lbl_paper_thumb = ctk.CTkLabel(thumb_box, text="", text_color="#94A3B8")
        self.lbl_paper_thumb.grid(row=0, column=0)

        ctk.CTkLabel(
            preview_row,
            text="Coupe de référence avec contour de la zone détectée.\n"
            "Le clinicien valide ou corrige le résultat avant toute décision.",
            font=ctk.CTkFont(size=12),
            text_color=PAPER_MUTED,
            wraplength=260,
            justify="left",
            anchor="nw",
        ).grid(row=0, column=1, sticky="nw", pady=4)

        ctk.CTkFrame(self.paper_card, fg_color="#E2E8F0", height=1).grid(
            row=4, column=0, sticky="ew", padx=28, pady=(4, 10)
        )

        ctk.CTkLabel(
            self.paper_card,
            text="Ce rapport est une aide à la décision. Il ne constitue pas un diagnostic.",
            font=ctk.CTkFont(size=11),
            text_color=PAPER_MUTED,
            anchor="w",
        ).grid(row=5, column=0, sticky="w", padx=28, pady=(0, 20))

        # Right column cards (EXPORTER + CONTRÔLE DU VOLUME)
        right_col = ctk.CTkFrame(container, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="new")
        right_col.grid_columnconfigure(0, weight=1)

        exp_card = ctk.CTkFrame(
            right_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        exp_card.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        exp_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            exp_card,
            text="EXPORTER",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(14, 10))

        pdf_wrap = ctk.CTkFrame(exp_card, fg_color="transparent")
        pdf_wrap.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 8))
        GradientButton(
            pdf_wrap,
            text="Exporter en PDF",
            command=self._on_export_pdf,
            width=260,
            height=40,
            radius=6,
            bg_parent=BG_CARD,
        ).pack(fill="x")

        ctk.CTkButton(
            exp_card,
            text="Copier le texte",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
            corner_radius=6,
            command=self._on_copy_report_text,
        ).grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 8))

        ctk.CTkButton(
            exp_card,
            text="Retour à l'analyse",
            fg_color=BTN_DARK,
            hover_color=BTN_DARK_HOVER,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
            corner_radius=6,
            command=lambda: self._show_view("workspace"),
        ).grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 14))

        self.lbl_report_status = ctk.CTkLabel(
            exp_card, text="", font=ctk.CTkFont(size=11), text_color=ACCENT_TEAL
        )
        self.lbl_report_status.grid(row=4, column=0, sticky="w", padx=18, pady=(0, 10))

        vol_ctrl = ctk.CTkFrame(
            right_col, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1, corner_radius=10
        )
        vol_ctrl.grid(row=1, column=0, sticky="ew")
        vol_ctrl.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            vol_ctrl,
            text="CONTRÔLE DU VOLUME",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(14, 10))

        r_mes = ctk.CTkFrame(vol_ctrl, fg_color="transparent")
        r_mes.grid(row=1, column=0, sticky="ew", padx=18, pady=4)
        r_mes.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(r_mes, text="Volume mesuré", font=ctk.CTkFont(size=12), text_color=TEXT_SECONDARY).grid(
            row=0, column=0, sticky="w"
        )
        self.lbl_ctrl_measured = ctk.CTkLabel(
            r_mes, text="—", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_PRIMARY
        )
        self.lbl_ctrl_measured.grid(row=0, column=1, sticky="e")

        ctk.CTkFrame(vol_ctrl, fg_color=BORDER_CARD, height=1).grid(
            row=2, column=0, sticky="ew", padx=18, pady=6
        )

        r_abc = ctk.CTkFrame(vol_ctrl, fg_color="transparent")
        r_abc.grid(row=3, column=0, sticky="ew", padx=18, pady=(2, 16))
        r_abc.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(r_abc, text="Estimation ABC/2", font=ctk.CTkFont(size=12), text_color=TEXT_SECONDARY).grid(
            row=0, column=0, sticky="w"
        )
        self.ent_abc2 = ctk.CTkEntry(
            r_abc,
            width=110,
            height=28,
            fg_color=BG_CARD_ALT,
            border_color=BORDER_CARD,
            placeholder_text="[à saisir]",
            justify="right",
        )
        self.ent_abc2.grid(row=0, column=1, sticky="e")

    # ------------------------------------------------------------------
    # Import & Exam Switching
    # ------------------------------------------------------------------
    def _on_import_folder(self) -> None:
        initial = str(DATA_IMAGES_DIR) if DATA_IMAGES_DIR.exists() else "."
        folder = filedialog.askdirectory(initialdir=initial, title="Sélectionner un dossier DICOM CT")
        if not folder:
            return
        self._load_source(folder)

    def _on_import_files(self) -> None:
        initial = str(DATA_IMAGES_DIR) if DATA_IMAGES_DIR.exists() else "."
        files = filedialog.askopenfilenames(initialdir=initial, title="Sélectionner les coupes DICOM CT")
        if not files:
            return
        self._load_source(list(files))

    def _on_import_raster_images(self) -> None:
        initial = str(DATA_IMAGES_DIR) if DATA_IMAGES_DIR.exists() else "."
        files = filedialog.askopenfilenames(
            initialdir=initial,
            title="Sélectionner des images JPG/PNG (mode visuel exploratoire)",
            filetypes=[("Images matricielles", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not files:
            return
        self._load_source(list(files), raster_mode=True)

    def _activate_exam(self, exam: ExamSession) -> None:
        if exam.series is None:
            self._load_source(exam.source, raster_mode=exam.raster_mode, existing_exam=exam)
            return
        self.active_exam = exam
        self.active_tool = "none"
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._refresh_tool_buttons()
        self._sync_defaults_for_active_exam()
        self.current_slice_idx = 0
        self._show_view("workspace")

    def _load_source(
        self,
        source: str | list[str],
        raster_mode: bool = False,
        existing_exam: ExamSession | None = None,
    ) -> None:
        try:
            loaded_series = (
                load_raster_image_series(source)
                if raster_mode
                else load_dicom_series(source, volume_config=DEFAULT_CONFIG.volume)
            )
        except RasterImagesFoundError as exc:
            open_visual = messagebox.askyesno(
                "Images PNG/JPG détectées (non DICOM)",
                f"{exc}\n\n"
                "Sans fichier DICOM, les vraies unités Hounsfield (UH) et le volume en mL "
                "ne peuvent pas être calculés.\n\n"
                "Voulez-vous ouvrir ces images en mode exploratoire visuel uniquement "
                "(détection visuelle et comptage en pixels, sans mesure UH/mL) ?",
            )
            if not open_visual:
                return
            try:
                loaded_series = load_raster_image_series(source)
                raster_mode = True
            except DicomLoadError as inner_exc:
                messagebox.showerror("Erreur de lecture image", str(inner_exc))
                return
        except DicomLoadError as exc:
            messagebox.showerror("Erreur de lecture DICOM", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("Erreur inattendue", f"Impossible de charger la série : {exc}")
            return

        if existing_exam is not None:
            exam = existing_exam
            exam.series = loaded_series
            exam.raster_mode = raster_mode
        else:
            def _same_source(a: str | list[str], b: str | list[str]) -> bool:
                if isinstance(a, (str, Path)) and isinstance(b, (str, Path)):
                    return Path(a).resolve() == Path(b).resolve()
                return a == b

            existing_match = next((e for e in self.exams if _same_source(e.source, source)), None)
            if existing_match is not None:
                exam = existing_match
                exam.series = loaded_series
                exam.raster_mode = raster_mode
            else:
                num = len(self.exams) + 1
                exam = ExamSession(
                    exam_label=f"Examen {num:03d}",
                    source=source,
                    raster_mode=raster_mode,
                    series=loaded_series,
                )
                self.exams.insert(0, exam)

        exam.preprocessed = None
        exam.segmentation = None
        exam.calc_volume = None
        exam.val_volume = None
        exam.summary = None
        exam.eval_metrics = None

        self.active_exam = exam
        self.current_slice_idx = 0
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._sync_defaults_for_active_exam()
        exam.preprocessed = preprocess_series(
            loaded_series,
            window_cfg=WindowConfig(width=self.window_width_val, center=self.window_center_val),
            prep_cfg=self._build_prep_config(),
        )
        self._show_view("workspace")

    def _sync_defaults_for_active_exam(self) -> None:
        is_hu = self.series.is_hu_calibrated if self.series is not None else True
        if is_hu:
            self.window_preset = "brain"
            self.window_width_val = DEFAULT_CONFIG.window.width
            self.window_center_val = DEFAULT_CONFIG.window.center
            self.hem_min_val = DEFAULT_CONFIG.hemorrhage.hu_min
            self.hem_max_val = DEFAULT_CONFIG.hemorrhage.hu_max
            self.isc_delta_val = DEFAULT_CONFIG.ischemia.asymmetry_delta_hu
        else:
            self.window_preset = "custom"
            self.window_width_val = RASTER_DEFAULT_WINDOW.width
            self.window_center_val = RASTER_DEFAULT_WINDOW.center
            self.hem_min_val = DEFAULT_CONFIG.hemorrhage.raster_min
            self.hem_max_val = DEFAULT_CONFIG.hemorrhage.raster_max
            self.isc_delta_val = DEFAULT_CONFIG.ischemia.raster_asymmetry_delta

        self._sync_drawer_entries()

    def _sync_drawer_entries(self) -> None:
        for ent, val in (
            (self.ent_w, int(round(self.window_width_val))),
            (self.ent_l, int(round(self.window_center_val))),
            (self.ent_hem_min, int(round(self.hem_min_val))),
            (self.ent_hem_max, int(round(self.hem_max_val))),
            (self.ent_isc_delta, self.isc_delta_val),
        ):
            ent.delete(0, "end")
            ent.insert(0, str(val))

    def _build_prep_config(self) -> PreprocessingConfig:
        return PreprocessingConfig(
            enable_median_filter=bool(self.var_median.get()),
            median_kernel_size=DEFAULT_CONFIG.preprocessing.median_kernel_size,
            enable_brain_mask=bool(self.var_brain_mask.get()),
            brain_hu_min=DEFAULT_CONFIG.preprocessing.brain_hu_min,
            brain_hu_max=DEFAULT_CONFIG.preprocessing.brain_hu_max,
            raster_brain_min=DEFAULT_CONFIG.preprocessing.raster_brain_min,
            raster_brain_max=DEFAULT_CONFIG.preprocessing.raster_brain_max,
            morph_kernel_size=DEFAULT_CONFIG.preprocessing.morph_kernel_size,
            erode_iterations=DEFAULT_CONFIG.preprocessing.erode_iterations,
            dilate_iterations=DEFAULT_CONFIG.preprocessing.dilate_iterations,
            fill_holes=DEFAULT_CONFIG.preprocessing.fill_holes,
        )

    def _current_app_config(self) -> AppConfig:
        is_hu = self.series.is_hu_calibrated if self.series is not None else True
        return AppConfig(
            window=WindowConfig(width=self.window_width_val, center=self.window_center_val),
            preprocessing=self._build_prep_config(),
            hemorrhage=HemorrhageConfig(
                hu_min=self.hem_min_val if is_hu else DEFAULT_CONFIG.hemorrhage.hu_min,
                hu_max=self.hem_max_val if is_hu else DEFAULT_CONFIG.hemorrhage.hu_max,
                raster_min=DEFAULT_CONFIG.hemorrhage.raster_min if is_hu else self.hem_min_val,
                raster_max=DEFAULT_CONFIG.hemorrhage.raster_max if is_hu else self.hem_max_val,
                raster_brain_delta=DEFAULT_CONFIG.hemorrhage.raster_brain_delta,
                min_area_px=DEFAULT_CONFIG.hemorrhage.min_area_px,
                morph_kernel_size=DEFAULT_CONFIG.hemorrhage.morph_kernel_size,
            ),
            ischemia=IschemiaConfig(
                method=self.isc_method_val,
                hu_min=DEFAULT_CONFIG.ischemia.hu_min,
                hu_max=DEFAULT_CONFIG.ischemia.hu_max,
                raster_min=DEFAULT_CONFIG.ischemia.raster_min,
                raster_max=DEFAULT_CONFIG.ischemia.raster_max,
                asymmetry_delta_hu=self.isc_delta_val if is_hu else DEFAULT_CONFIG.ischemia.asymmetry_delta_hu,
                raster_asymmetry_delta=DEFAULT_CONFIG.ischemia.raster_asymmetry_delta if is_hu else self.isc_delta_val,
                min_area_px=DEFAULT_CONFIG.ischemia.min_area_px,
                morph_kernel_size=DEFAULT_CONFIG.ischemia.morph_kernel_size,
                kmeans_clusters=DEFAULT_CONFIG.ischemia.kmeans_clusters,
            ),
            volume=DEFAULT_CONFIG.volume,
        )

    # ------------------------------------------------------------------
    # Workspace Controls & Canvas Rendering
    # ------------------------------------------------------------------
    def _refresh_workspace_all(self) -> None:
        self._refresh_workspace_exams()
        self._refresh_window_buttons()
        self._refresh_workspace_steps()
        self._refresh_workspace_result_card()

        if self.series is not None:
            n = self.series.geometry.num_slices
            self.ws_slider.configure(from_=0, to=max(1, n - 1), number_of_steps=max(1, n - 1))
            self.ws_slider.set(self.current_slice_idx)
            self.lbl_ws_slice_counter.configure(text=f"{self.current_slice_idx + 1} / {n}")
        else:
            self.lbl_ws_slice_counter.configure(text="- / -")

        self._render_workspace_canvas()

    def _refresh_workspace_exams(self) -> None:
        for child in self.ws_exams_list.winfo_children():
            child.destroy()

        if not self.exams:
            ctk.CTkLabel(
                self.ws_exams_list, text="Aucun examen ouvert.", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED
            ).pack(anchor="w", pady=6)
            return

        for idx, ex in enumerate(self.exams[:6]):
            if idx > 0:
                ctk.CTkFrame(self.ws_exams_list, fg_color=BORDER_CARD, height=1).pack(fill="x", pady=4)
            is_cur = ex is self.active_exam
            row = ctk.CTkFrame(
                self.ws_exams_list,
                fg_color=BG_CARD_ALT if is_cur else "transparent",
                corner_radius=6,
            )
            row.pack(fill="x", pady=2)
            row.grid_columnconfigure(0, weight=1)

            ctk.CTkButton(
                row,
                text=ex.exam_label,
                fg_color="transparent",
                hover_color=BTN_DARK,
                text_color=TEXT_PRIMARY,
                font=ctk.CTkFont(size=12, weight="bold"),
                anchor="w",
                height=22,
                command=lambda target=ex: self._activate_exam(target),
            ).grid(row=0, column=0, sticky="w", padx=4, pady=(2, 0))

            ctk.CTkLabel(
                row,
                text=ex.status_text,
                font=ctk.CTkFont(size=11, weight="bold" if ex.is_analyzed else "normal"),
                text_color=ACCENT_TEAL if ex.is_analyzed else TEXT_SECONDARY,
            ).grid(row=0, column=1, sticky="e", padx=6, pady=(2, 0))

            ctk.CTkLabel(
                row,
                text=ex.meta_subtitle,
                font=ctk.CTkFont(size=10),
                text_color=TEXT_MUTED,
                anchor="w",
            ).grid(row=1, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 3))

    def _refresh_window_buttons(self) -> None:
        if self.series is not None and not self.series.is_hu_calibrated:
            self.btn_win_brain.configure(
                text="Contraste complet · 0-255",
                fg_color=ACCENT_TEAL if self.window_preset == "custom" else BTN_DARK,
                text_color=TEXT_ON_TEAL if self.window_preset == "custom" else TEXT_PRIMARY,
            )
            self.btn_win_ischemia.configure(
                text="Contraste renforcé · W 140 / L 125",
                fg_color=ACCENT_TEAL if self.window_preset == "ischemia" else BTN_DARK,
                text_color=TEXT_ON_TEAL if self.window_preset == "ischemia" else TEXT_PRIMARY,
            )
            self.lbl_win_note.configure(
                text="Source JPG/PNG : échelle visuelle 0-255 (non calibrée en UH)."
            )
        else:
            self.btn_win_brain.configure(
                text="Fenêtre cérébrale · W 80 / L 40",
                fg_color=ACCENT_TEAL if self.window_preset == "brain" else BTN_DARK,
                text_color=TEXT_ON_TEAL if self.window_preset == "brain" else TEXT_PRIMARY,
            )
            self.btn_win_ischemia.configure(
                text="Fenêtre ischémie · W 40 / L 35",
                fg_color=ACCENT_TEAL if self.window_preset == "ischemia" else BTN_DARK,
                text_color=TEXT_ON_TEAL if self.window_preset == "ischemia" else TEXT_PRIMARY,
            )
            self.lbl_win_note.configure(text="Valeurs de la fenêtre étroite à calibrer.")

    def _apply_window_preset(self, preset: str) -> None:
        if self.series is None:
            return
        if not self.series.is_hu_calibrated:
            if preset == "brain":
                self.window_preset = "custom"
                self.window_width_val = RASTER_DEFAULT_WINDOW.width
                self.window_center_val = RASTER_DEFAULT_WINDOW.center
            else:
                self.window_preset = "ischemia"
                self.window_width_val = 140.0
                self.window_center_val = 125.0
        elif preset == "brain":
            self.window_preset = "brain"
            self.window_width_val = 80.0
            self.window_center_val = 40.0
        else:
            self.window_preset = "ischemia"
            self.window_width_val = 40.0
            self.window_center_val = 35.0

        self._sync_drawer_entries()
        self._repreprocess_active()

    def _apply_custom_drawer_params(self, run_seg: bool) -> None:
        if self.series is None:
            return
        try:
            w = float(self.ent_w.get())
            l = float(self.ent_l.get())
            h_min = float(self.ent_hem_min.get())
            h_max = float(self.ent_hem_max.get())
            isc_d = float(self.ent_isc_delta.get())
        except ValueError:
            messagebox.showerror("Paramètres invalides", "Saisir des valeurs numériques valides.")
            return
        if w <= 0 or h_min >= h_max:
            messagebox.showerror("Paramètres invalides", "W doit être > 0 et seuil min < max.")
            return

        self.window_width_val = w
        self.window_center_val = l
        self.hem_min_val = h_min
        self.hem_max_val = h_max
        self.isc_delta_val = isc_d
        self.isc_method_val = self.cmb_isc_method.get()
        self.window_preset = "custom"

        if run_seg:
            self._on_run_full_pipeline()
        else:
            self._repreprocess_active()

    def _repreprocess_active(self) -> None:
        if self.active_exam is None or self.active_exam.series is None:
            return
        self.active_exam.preprocessed = preprocess_series(
            self.active_exam.series,
            window_cfg=WindowConfig(width=self.window_width_val, center=self.window_center_val),
            prep_cfg=self._build_prep_config(),
        )
        self._refresh_window_buttons()
        self._render_workspace_canvas()

    def _reset_view(self) -> None:
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.active_tool = "none"
        self.show_overlay = True
        self.view_layer = "Superposition"
        self.cmb_view_layer.set("Superposition")
        self.btn_toggle_overlay.configure(
            text="Zone détectée : affichée",
            fg_color=ACCENT_TEAL,
            text_color=TEXT_ON_TEAL,
        )
        self._refresh_tool_buttons()
        if self.series is not None:
            self._apply_window_preset("brain")

    def _toggle_tool(self, tool: str) -> None:
        self.active_tool = "none" if self.active_tool == tool else tool
        self._refresh_tool_buttons()

    def _refresh_tool_buttons(self) -> None:
        self.btn_tool_zoom.configure(
            fg_color=ACCENT_TEAL if self.active_tool == "zoom" else BTN_DARK,
            text_color=TEXT_ON_TEAL if self.active_tool == "zoom" else TEXT_PRIMARY,
        )
        self.btn_tool_pan.configure(
            fg_color=ACCENT_TEAL if self.active_tool == "pan" else BTN_DARK,
            text_color=TEXT_ON_TEAL if self.active_tool == "pan" else TEXT_PRIMARY,
        )
        self.btn_tool_contrast.configure(
            fg_color=ACCENT_TEAL if self.show_contrast_drawer else BTN_DARK,
            text_color=TEXT_ON_TEAL if self.show_contrast_drawer else TEXT_PRIMARY,
        )
        self.btn_brush_add.configure(
            fg_color=ACCENT_TEAL if self.active_tool == "brush_add" else BTN_DARK,
            text_color=TEXT_ON_TEAL if self.active_tool == "brush_add" else TEXT_PRIMARY,
        )
        self.btn_brush_erase.configure(
            fg_color=BADGE_RED_BG if self.active_tool == "brush_erase" else BTN_DARK,
            border_color=BADGE_RED_BORDER if self.active_tool == "brush_erase" else BTN_DARK,
            border_width=1 if self.active_tool == "brush_erase" else 0,
            text_color=BADGE_RED_TEXT if self.active_tool == "brush_erase" else TEXT_PRIMARY,
        )

    def _toggle_contrast_drawer(self) -> None:
        self.show_contrast_drawer = not self.show_contrast_drawer
        if self.show_contrast_drawer:
            self.contrast_drawer.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        else:
            self.contrast_drawer.grid_remove()
        self._refresh_tool_buttons()

    def _on_view_layer_change(self, selected: str) -> None:
        self.view_layer = selected
        if selected == "Originale fenêtrée":
            self.show_overlay = False
            self.btn_toggle_overlay.configure(
                text="Zone détectée : masquée",
                fg_color=BTN_DARK,
                text_color=TEXT_PRIMARY,
            )
        elif selected == "Superposition":
            self.show_overlay = True
            self.btn_toggle_overlay.configure(
                text="Zone détectée : affichée",
                fg_color=ACCENT_TEAL,
                text_color=TEXT_ON_TEAL,
            )
        self._render_workspace_canvas()

    def _toggle_overlay_visibility(self) -> None:
        self.show_overlay = not self.show_overlay
        if self.show_overlay:
            self.view_layer = "Superposition"
            self.cmb_view_layer.set("Superposition")
            self.btn_toggle_overlay.configure(
                text="Zone détectée : affichée",
                fg_color=ACCENT_TEAL,
                text_color=TEXT_ON_TEAL,
            )
        else:
            self.view_layer = "Originale fenêtrée"
            self.cmb_view_layer.set("Originale fenêtrée")
            self.btn_toggle_overlay.configure(
                text="Zone détectée : masquée",
                fg_color=BTN_DARK,
                text_color=TEXT_PRIMARY,
            )
        self._render_workspace_canvas()

    def _refresh_workspace_steps(self) -> None:
        done = self.active_exam is not None and self.active_exam.is_analyzed
        for lbl in self.ws_step_labels:
            if done:
                lbl.configure(text="Terminé", text_color=ACCENT_TEAL)
            else:
                lbl.configure(text="en attente", text_color=TEXT_MUTED)

    def _refresh_workspace_result_card(self) -> None:
        ex = self.active_exam
        if ex is None or ex.summary is None:
            self.lbl_result_header.configure(text="RÉSULTAT")
            self.result_badge_frame.configure(fg_color=BG_CARD_ALT, border_color=BORDER_CARD)
            self.lbl_result_badge.configure(text="En attente d'analyse", text_color=TEXT_SECONDARY)
            self.lbl_result_big_vol.configure(text="—")
            self.lbl_result_vol_sub.configure(text="Volume détecté")
            self.lbl_result_largest.configure(text="—")
            self.lbl_result_slices.configure(text="—")
            self.btn_review_candidates.configure(state="disabled")
            self.btn_brush_add.configure(state="disabled")
            self.btn_brush_erase.configure(state="disabled")
            return

        assert ex.series is not None and ex.segmentation is not None
        use_val = any(c.status == "accepted" for c in ex.segmentation.all_candidates) or ex.segmentation.has_manual_edits
        summary = summarize_exam_analysis(ex.segmentation, ex.series.geometry, use_validated=use_val)
        ex.summary = summary

        if ex.segmentation.has_manual_edits:
            suffix = " · modifié manuellement"
        elif use_val:
            suffix = " · validé"
        else:
            suffix = ""
        self.lbl_result_header.configure(text=f"RÉSULTAT{suffix}")

        if summary.badge_tone == "danger":
            self.result_badge_frame.configure(fg_color=BADGE_RED_BG, border_color=BADGE_RED_BORDER)
            self.lbl_result_badge.configure(text=summary.suspected_type_label, text_color=BADGE_RED_TEXT)
        elif summary.badge_tone in ("warning", "mixed"):
            self.result_badge_frame.configure(fg_color=BADGE_AMBER_BG, border_color=BADGE_AMBER_BORDER)
            self.lbl_result_badge.configure(text=summary.suspected_type_label, text_color=BADGE_AMBER_TEXT)
        else:
            self.result_badge_frame.configure(fg_color=BADGE_GREEN_BG, border_color=BADGE_GREEN_BORDER)
            self.lbl_result_badge.configure(text=summary.suspected_type_label, text_color=BADGE_GREEN_TEXT)

        if summary.total_volume_ml is not None:
            self.lbl_result_big_vol.configure(text=_fmt_ml(summary.total_volume_ml))
            self.lbl_result_vol_sub.configure(text="Volume détecté")
            self.lbl_result_largest.configure(text=_fmt_ml(summary.largest_zone_volume_ml))
        else:
            self.lbl_result_big_vol.configure(text=f"{summary.total_pixels} px")
            self.lbl_result_vol_sub.configure(text="Surface détectée (géométrie mL absente)")
            self.lbl_result_largest.configure(text=f"{summary.largest_zone_pixels} px")

        self.lbl_result_slices.configure(text=summary.affected_slices_text)
        can_review = bool(ex.segmentation.all_candidates or ex.segmentation.has_manual_edits)
        self.btn_review_candidates.configure(state="normal" if can_review else "disabled")
        self.btn_brush_add.configure(state="normal")
        self.btn_brush_erase.configure(state="normal")

    def _on_ws_slider_change(self, val: float) -> None:
        if self.series is None:
            return
        idx = max(0, min(self.series.geometry.num_slices - 1, int(round(val))))
        if idx != self.current_slice_idx:
            self.current_slice_idx = idx
            n = self.series.geometry.num_slices
            self.lbl_ws_slice_counter.configure(text=f"{idx + 1} / {n}")
            if self.active_view == "workspace":
                self._render_workspace_canvas()
            elif self.active_view == "progress":
                self._render_progress_canvas()

    def _build_slice_rgb(
        self,
        idx: int,
        include_overlay: bool,
        layer_override: str | None = None,
    ) -> np.ndarray:
        assert self.series is not None and self.preprocessed is not None
        prep = self.preprocessed.slices[idx]
        layer = layer_override or self.view_layer

        if layer == "Originale fenêtrée":
            return np.stack([prep.windowed] * 3, axis=-1)
        if layer == "Filtrée (médian)":
            return np.stack([prep.filtered_display] * 3, axis=-1)
        if layer == "Masque cérébral":
            return np.stack([(prep.brain_mask * 255).astype(np.uint8)] * 3, axis=-1)
        if layer == "Masque candidats (0/1)":
            if self.segmentation is None:
                return np.zeros((prep.windowed.shape[0], prep.windowed.shape[1], 3), dtype=np.uint8)
            seg_sl = self.segmentation.slices[idx]
            active_m = (
                seg_sl.validated_mask
                if int(np.count_nonzero(seg_sl.validated_mask)) > 0
                else seg_sl.calculated_mask
            )
            return np.stack([(active_m * 255).astype(np.uint8)] * 3, axis=-1)

        if not include_overlay or self.segmentation is None:
            if prep.brain_mask_applied and self.segmentation is None and layer == "Superposition":
                return build_contour_overlay(
                    prep.windowed,
                    np.zeros_like(prep.brain_mask),
                    brain_mask=prep.brain_mask,
                )
            return np.stack([prep.windowed] * 3, axis=-1)

        seg_sl = self.segmentation.slices[idx]
        return build_contour_overlay(
            prep.windowed,
            seg_sl.calculated_mask,
            validated_mask=seg_sl.validated_mask,
            brain_mask=prep.brain_mask if prep.brain_mask_applied else None,
            hemorrhage_mask=seg_sl.hemorrhage_mask,
            ischemia_mask=seg_sl.ischemia_mask,
        )

    def _render_progress_canvas(self) -> None:
        self._render_ct_into_canvas(
            self.prog_canvas,
            self.current_slice_idx,
            include_overlay=False,
            allow_zoom_pan=False,
            layer_override="Originale fenêtrée",
        )

    def _render_ct_into_canvas(
        self,
        canvas: tk.Canvas,
        idx: int,
        include_overlay: bool,
        allow_zoom_pan: bool,
        probe_text: str | None = None,
        layer_override: str | None = None,
    ) -> None:
        canvas.delete("all")
        cw = max(200, canvas.winfo_width())
        ch = max(200, canvas.winfo_height())

        if self.series is None or self.preprocessed is None:
            canvas.create_text(
                cw // 2,
                ch // 2,
                text="Aucun examen ouvert",
                fill=TEXT_MUTED,
                font=("Segoe UI", 12),
            )
            return

        rgb = self._build_slice_rgb(idx, include_overlay=include_overlay, layer_override=layer_override)
        img_h, img_w = rgb.shape[:2]
        base_scale = min((cw - 24) / float(img_w), (ch - 24) / float(img_h))
        eff_scale = max(0.2, base_scale * (self.zoom_factor if allow_zoom_pan else 1.0))
        disp_w = max(1, int(round(img_w * eff_scale)))
        disp_h = max(1, int(round(img_h * eff_scale)))

        interp = Image.NEAREST if (layer_override or self.view_layer) in ("Masque cérébral", "Masque candidats (0/1)") else Image.BILINEAR
        pil_img = Image.fromarray(rgb).resize((disp_w, disp_h), interp)
        tk_img = ImageTk.PhotoImage(pil_img)
        self._canvas_img_ref = tk_img

        cx = cw / 2.0 + (self.pan_x if allow_zoom_pan else 0.0)
        cy = ch / 2.0 + (self.pan_y if allow_zoom_pan else 0.0)
        canvas.create_image(cx, cy, image=tk_img, anchor="center")

        if allow_zoom_pan:
            self._canvas_transform = (cx - disp_w / 2.0, cy - disp_h / 2.0, eff_scale, img_w, img_h)

        # Crisp corner HUD overlays matching mockups
        assert self.active_exam is not None
        n_slices = self.series.geometry.num_slices
        sl_meta = self.series.slices[idx]
        left_hud = f"{self.active_exam.exam_label}\nCoupe {idx + 1} / {n_slices}"
        canvas.create_text(16, 14, text=left_hud, fill="#E2E8F0", font=("Consolas", 10), anchor="nw")

        if self.series.is_hu_calibrated:
            w_line = f"W {int(round(self.window_width_val))} · L {int(round(self.window_center_val))}"
        else:
            w_line = f"Visuel 0-255 (W {int(round(self.window_width_val))})"
        sp = self.series.geometry.nominal_slice_spacing_mm
        sp_line = f"{sp:.1f} mm".replace(".", ",") if sp is not None else sl_meta.file_path.name
        canvas.create_text(
            cw - 16, 14, text=f"{w_line}\n{sp_line}", fill="#E2E8F0", font=("Consolas", 10), anchor="ne", justify="right"
        )

        if probe_text:
            bot_txt = probe_text
        elif self.series.is_hu_calibrated:
            bot_txt = "Données DICOM calibrées UH"
        else:
            bot_txt = "Image JPG/PNG non calibrée (mode visuel uniquement)"
        canvas.create_text(16, ch - 12, text=bot_txt, fill="#94A3B8", font=("Consolas", 10), anchor="sw")

    def _render_workspace_canvas(self, probe_text: str | None = None) -> None:
        self._render_ct_into_canvas(
            self.ws_canvas,
            self.current_slice_idx,
            include_overlay=self.show_overlay,
            allow_zoom_pan=True,
            probe_text=probe_text,
        )

    def _canvas_to_image_xy(self, ev_x: int, ev_y: int) -> tuple[int, int] | None:
        if self._canvas_transform is None:
            return None
        ox, oy, scale, img_w, img_h = self._canvas_transform
        ix = int((ev_x - ox) / scale)
        iy = int((ev_y - oy) / scale)
        if 0 <= ix < img_w and 0 <= iy < img_h:
            return ix, iy
        return None

    def _on_ws_canvas_hover(self, event: object) -> None:
        if self.series is None or self.active_view != "workspace":
            return
        coords = self._canvas_to_image_xy(getattr(event, "x", 0), getattr(event, "y", 0))
        if coords is None:
            return
        ix, iy = coords
        hu_val = float(self.series.hu_volume[self.current_slice_idx, iy, ix])
        raw_val = int(self.series.raw_volume[self.current_slice_idx, iy, ix])
        if self.series.is_hu_calibrated:
            txt = f"({ix}, {iy}) · {hu_val:.1f} UH | brut {raw_val}"
        else:
            txt = f"({ix}, {iy}) · Intensité {raw_val}/255 (non calibré UH)"
        self._render_workspace_canvas(probe_text=txt)

    def _on_ws_canvas_press(self, event: object) -> None:
        ex, ey = getattr(event, "x", 0), getattr(event, "y", 0)
        if self.active_tool == "pan":
            self._drag_start = (ex, ey)
        elif self.active_tool == "zoom":
            self.zoom_factor = min(4.0, self.zoom_factor * 1.25)
            self._render_workspace_canvas()
        elif self.active_tool in ("brush_add", "brush_erase") and self.segmentation is not None:
            coords = self._canvas_to_image_xy(ex, ey)
            if coords is not None:
                sl_seg = self.segmentation.slices[self.current_slice_idx]
                apply_manual_brush(
                    sl_seg, coords[0], coords[1], radius_px=6, erase=(self.active_tool == "brush_erase")
                )
                self._brush_last_xy = coords
                if not self.show_overlay and self.view_layer not in ("Superposition", "Masque candidats (0/1)"):
                    self._toggle_overlay_visibility()
                else:
                    self._render_workspace_canvas()

    def _on_ws_canvas_drag(self, event: object) -> None:
        ex, ey = getattr(event, "x", 0), getattr(event, "y", 0)
        if self.active_tool == "pan" and self._drag_start is not None:
            self.pan_x += ex - self._drag_start[0]
            self.pan_y += ey - self._drag_start[1]
            self._drag_start = (ex, ey)
            self._render_workspace_canvas()
        elif self.active_tool in ("brush_add", "brush_erase") and self.segmentation is not None:
            coords = self._canvas_to_image_xy(ex, ey)
            if coords is not None:
                sl_seg = self.segmentation.slices[self.current_slice_idx]
                prev = self._brush_last_xy or coords
                apply_manual_brush_line(
                    sl_seg,
                    prev[0],
                    prev[1],
                    coords[0],
                    coords[1],
                    radius_px=6,
                    erase=(self.active_tool == "brush_erase"),
                )
                self._brush_last_xy = coords
                self._render_workspace_canvas()

    def _on_ws_canvas_release(self, _event: object) -> None:
        self._drag_start = None
        if self._brush_last_xy is not None:
            self._brush_last_xy = None
            self._recompute_active_volumes()
            self._refresh_workspace_result_card()
            self._render_workspace_canvas()

    def _on_ws_canvas_right_click(self, _event: object) -> None:
        if self.active_tool == "zoom":
            self.zoom_factor = max(0.5, self.zoom_factor / 1.25)
            self._render_workspace_canvas()

    def _on_ws_canvas_wheel(self, event: object) -> None:
        if self.series is None:
            return
        delta = getattr(event, "delta", 0)
        if self.active_tool == "zoom" and self.active_view == "workspace":
            factor = 1.15 if delta > 0 else (1.0 / 1.15)
            self.zoom_factor = max(0.5, min(4.0, self.zoom_factor * factor))
            self._render_workspace_canvas()
            return

        step = -1 if delta > 0 else 1
        n = self.series.geometry.num_slices
        new_idx = max(0, min(n - 1, self.current_slice_idx + step))
        if new_idx != self.current_slice_idx:
            self.current_slice_idx = new_idx
            if self.active_view == "workspace":
                self.ws_slider.set(new_idx)
                self.lbl_ws_slice_counter.configure(text=f"{new_idx + 1} / {n}")
                self._render_workspace_canvas()
            elif self.active_view == "progress":
                self._render_progress_canvas()

    # ------------------------------------------------------------------
    # Real 5-Stage Analysis Pipeline + View 3 Progress
    # ------------------------------------------------------------------
    def _on_run_full_pipeline(self) -> None:
        if self.active_exam is None or self.active_exam.series is None:
            messagebox.showinfo("Examen manquant", "Ouvrir d'abord un examen DICOM ou JPG/PNG.")
            return
        if self._analysis_running:
            return

        series = self.active_exam.series
        cfg = self._current_app_config()
        run_hem = bool(self.var_hem.get())
        run_isc = bool(self.var_isc.get())

        self._analysis_running = True
        self._prog_result_mode = False
        self._cancel_event = threading.Event()
        self._worker_queue = queue.Queue()
        self._analysis_start_ts = time.perf_counter()
        self.prog_result_card.grid_remove()
        self.btn_prog_cancel.configure(state="normal", text="Annuler")

        for name_lbl, stat_lbl in self.prog_step_labels:
            name_lbl.configure(text_color=TEXT_MUTED, font=ctk.CTkFont(size=12))
            stat_lbl.configure(text="en attente", text_color=TEXT_MUTED)
        self._prog_fraction = 0.02
        self._prog_spinner_idx = 0
        self._prog_sweep_pos = 0.0
        self._prog_sweep_dir = 1
        self._prog_title_base = "Analyse en cours : préparation"
        self.lbl_prog_sub.configure(text="Traitement coupe par coupe sur ce poste.")
        self.lbl_prog_stage_desc.configure(
            text="Le défilement des coupes à la molette reste actif pendant l'analyse."
        )
        self._draw_prog_gradient_bar(0.02)
        self.lbl_prog_title.configure(text=f"{SPINNER_FRAMES[0]}  {self._prog_title_base}")

        self._show_view("progress")
        self._render_progress_canvas()
        self._tick_progress_timer()

        worker = threading.Thread(
            target=self._run_pipeline_worker,
            args=(series, cfg, run_hem, run_isc, self._cancel_event),
            daemon=True,
        )
        worker.start()

    def _draw_prog_gradient_bar(self, fraction: float) -> None:
        if not hasattr(self, "prog_bar_canvas"):
            return
        self._prog_fraction = max(0.0, min(1.0, float(fraction)))
        cw = max(80, self.prog_bar_canvas.winfo_width())
        ch = max(8, self.prog_bar_canvas.winfo_height())
        if cw < 20:
            cw = 600
        self.prog_bar_canvas.delete("all")
        self.prog_bar_canvas.create_rectangle(0, 0, cw, ch, fill="#1B2A22", outline="")
        fill_w = max(6, int(round(cw * self._prog_fraction))) if self._prog_fraction > 0 else 0
        if fill_w > 0:
            resized = self._prog_strip_img.resize((max(6, fill_w), ch), Image.BILINEAR)
            self._prog_bar_photo = ImageTk.PhotoImage(resized)
            self.prog_bar_canvas.create_image(0, 0, image=self._prog_bar_photo, anchor="nw")

    def _poll_worker_queue(self) -> None:
        while True:
            try:
                msg = self._worker_queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "bar":
                self._draw_prog_gradient_bar(float(msg[1]))  # type: ignore[arg-type]
            elif kind == "step":
                _, step_idx, status, frac, title = msg
                self._update_progress_step_ui(int(step_idx), str(status), float(frac), str(title))  # type: ignore[arg-type]
            elif kind == "cancelled":
                self._finish_cancelled_analysis()
            elif kind == "error":
                self._finish_error_analysis(msg[1])  # type: ignore[arg-type]
            elif kind == "done":
                _, prep, seg, calc_v, val_v, summ, el = msg
                self._finish_completed_analysis(prep, seg, calc_v, val_v, summ, float(el))  # type: ignore[arg-type]

    def _tick_progress_timer(self) -> None:
        self._poll_worker_queue()
        if not self._analysis_running:
            return
        elapsed = time.perf_counter() - self._analysis_start_ts
        self._prog_spinner_idx = (self._prog_spinner_idx + 1) % len(SPINNER_FRAMES)
        self.lbl_prog_title.configure(
            text=f"{SPINNER_FRAMES[self._prog_spinner_idx]}  {self._prog_title_base}"
        )
        self.lbl_prog_timer.configure(
            text=f"Temps écoulé : {elapsed:.1f} s".replace(".", ",")
        )
        # Animated lime scan sweep line over the CT canvas
        if hasattr(self, "prog_canvas"):
            cw = max(120, self.prog_canvas.winfo_width())
            ch = max(120, self.prog_canvas.winfo_height())
            self._prog_sweep_pos += 0.045 * self._prog_sweep_dir
            if self._prog_sweep_pos >= 0.96:
                self._prog_sweep_pos = 0.96
                self._prog_sweep_dir = -1
            elif self._prog_sweep_pos <= 0.04:
                self._prog_sweep_pos = 0.04
                self._prog_sweep_dir = 1
            sy = int(ch * self._prog_sweep_pos)
            self.prog_canvas.delete("scan_sweep")
            self.prog_canvas.create_line(0, sy, cw, sy, fill=ACCENT_TEAL, width=2, tags="scan_sweep")
            self.prog_canvas.create_line(0, max(0, sy - 4), cw, max(0, sy - 4), fill="#5B8F14", width=1, tags="scan_sweep")
        self.after(55, self._tick_progress_timer)

    def _on_cancel_analysis(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _update_progress_step_ui(self, step_idx: int, status: str, frac: float, title: str) -> None:
        if not self._analysis_running:
            return
        self._prog_title_base = title
        self.lbl_prog_title.configure(
            text=f"{SPINNER_FRAMES[self._prog_spinner_idx]}  {title}"
        )
        self._draw_prog_gradient_bar(frac)
        stage_notes = [
            "Réduction du bruit tout en préservant les contours tissulaires.",
            "Isolement du parenchyme cérébral par rapport à la voûte crânienne.",
            "Recherche des foyers hyperdenses et des asymétries hypodenses.",
            "Construction des masques binaires et filtrage morphologique.",
            "Calcul des surfaces par coupe et estimation volumique totale.",
        ]
        if 0 <= step_idx < len(stage_notes):
            self.lbl_prog_stage_desc.configure(text=stage_notes[step_idx])
        for idx, (name_lbl, stat_lbl) in enumerate(self.prog_step_labels):
            if idx == step_idx:
                if status == "en cours":
                    name_lbl.configure(text_color=TEXT_PRIMARY, font=ctk.CTkFont(size=12, weight="bold"))
                    stat_lbl.configure(text="en cours", text_color=ACCENT_TEXT)
                else:
                    name_lbl.configure(text_color=TEXT_PRIMARY, font=ctk.CTkFont(size=12))
                    stat_lbl.configure(text=status, text_color=ACCENT_TEXT)

    def _run_pipeline_worker(
        self,
        series: DicomSeries,
        cfg: AppConfig,
        run_hem: bool,
        run_isc: bool,
        cancel: threading.Event,
    ) -> None:
        n = series.geometry.num_slices
        is_hu = series.is_hu_calibrated
        q = self._worker_queue

        try:
            # Stage 1: Filtrage du bruit
            q.put(("step", 0, "en cours", 0.08, "Analyse en cours : filtrage du bruit"))
            t0 = time.perf_counter()
            windowed_list: list[np.ndarray] = []
            filtered_disp_list: list[np.ndarray] = []
            hu_work_list: list[np.ndarray] = []
            for i in range(n):
                if cancel.is_set():
                    q.put(("cancelled",))
                    return
                hu_sl = series.hu_volume[i]
                win = apply_windowing(hu_sl, width=cfg.window.width, center=cfg.window.center)
                if cfg.preprocessing.enable_median_filter:
                    fd = apply_median_filter(win, kernel_size=cfg.preprocessing.median_kernel_size)
                    hw = apply_median_filter(
                        hu_sl.astype(np.float32, copy=True), kernel_size=cfg.preprocessing.median_kernel_size
                    )
                else:
                    fd = win.copy()
                    hw = hu_sl.astype(np.float32, copy=True)
                windowed_list.append(win)
                filtered_disp_list.append(fd)
                hu_work_list.append(hw)
                q.put(("bar", 0.08 + 0.14 * ((i + 1) / max(1, n))))
            d1 = time.perf_counter() - t0
            q.put(("step", 0, f"{d1:.1f} s".replace(".", ","), 0.22, "Analyse en cours : extraction du cerveau"))

            # Stage 2: Extraction du cerveau
            q.put(("step", 1, "en cours", 0.25, "Analyse en cours : extraction du cerveau"))
            t1 = time.perf_counter()
            prep_slices: list[PreprocessedSlice] = []
            for i in range(n):
                if cancel.is_set():
                    q.put(("cancelled",))
                    return
                bm = (
                    extract_brain_mask(hu_work_list[i], cfg.preprocessing, is_hu_calibrated=is_hu)
                    if cfg.preprocessing.enable_brain_mask
                    else np.ones(hu_work_list[i].shape, dtype=np.uint8)
                )
                prep_slices.append(
                    PreprocessedSlice(
                        windowed=windowed_list[i],
                        filtered_display=filtered_disp_list[i],
                        hu_working=hu_work_list[i],
                        brain_mask=bm,
                        window_width=float(cfg.window.width),
                        window_center=float(cfg.window.center),
                        median_applied=bool(cfg.preprocessing.enable_median_filter),
                        brain_mask_applied=bool(cfg.preprocessing.enable_brain_mask),
                    )
                )
                q.put(("bar", 0.25 + 0.20 * ((i + 1) / max(1, n))))
            d2 = time.perf_counter() - t1
            prep_series = PreprocessedSeries(
                slices=tuple(prep_slices), config=cfg.preprocessing, window=cfg.window, is_hu_calibrated=is_hu
            )
            q.put(("step", 1, f"{d2:.1f} s".replace(".", ","), 0.45, "Analyse en cours : détection"))

            # Stage 3: Détection
            q.put(("step", 2, "en cours", 0.48, "Analyse en cours : détection"))
            t2 = time.perf_counter()
            raw_hem_results: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int, tuple[float, float], tuple[int, int, int, int]]]]] = []
            raw_isc_results: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int, tuple[float, float], tuple[int, int, int, int]]]]] = []
            for i in range(n):
                if cancel.is_set():
                    q.put(("cancelled",))
                    return
                hu = prep_slices[i].hu_working
                bm = prep_slices[i].brain_mask
                hem_res = (
                    segment_hemorrhage_slice(hu, bm, cfg.hemorrhage, is_hu_calibrated=is_hu)
                    if run_hem
                    else (np.zeros_like(bm), np.zeros(bm.shape, dtype=np.int32), [])
                )
                isc_res = (
                    segment_ischemia_slice(hu, bm, cfg.ischemia, is_hu_calibrated=is_hu)
                    if run_isc
                    else (np.zeros_like(bm), np.zeros(bm.shape, dtype=np.int32), [])
                )
                raw_hem_results.append(hem_res)
                raw_isc_results.append(isc_res)
                q.put(("bar", 0.48 + 0.27 * ((i + 1) / max(1, n))))
            d3 = time.perf_counter() - t2
            q.put(("step", 2, f"{d3:.1f} s".replace(".", ","), 0.75, "Analyse en cours : segmentation"))

            # Stage 4: Segmentation
            q.put(("step", 3, "en cours", 0.78, "Analyse en cours : segmentation"))
            t3 = time.perf_counter()
            warnings: list[str] = []
            if not is_hu:
                warnings.append("Analyse visuelle (0-255) sur image PNG/JPG : seuils non calibrés en UH.")
            if run_hem:
                warnings.append("Piste hyperdense : calcifications ou os proches possibles en faux positifs.")
            if run_isc:
                warnings.append("Piste hypodense : l'ischémie précoce reste subtile sur scanner.")

            slice_segs: list[SliceSegmentation] = []
            next_cid = 1
            for i in range(n):
                if cancel.is_set():
                    q.put(("cancelled",))
                    return
                hu = prep_slices[i].hu_working
                bm = prep_slices[i].brain_mask
                h, w = hu.shape
                hem_mask, hem_labels, hem_comps = raw_hem_results[i]
                isc_mask, isc_labels, isc_comps = raw_isc_results[i]
                label_map = np.zeros((h, w), dtype=np.int32)
                cands: list[CandidateRegion] = []

                for local_id, area, cyx, bbox in hem_comps:
                    px = hem_labels == local_id
                    vals = hu[px]
                    cid = next_cid
                    next_cid += 1
                    label_map[px] = cid
                    cands.append(
                        CandidateRegion(
                            candidate_id=cid,
                            slice_index=i,
                            anomaly_type="hyperdense_hemorrhagic",
                            anomaly_label_fr="Région hyperdense candidate (piste hémorragique)",
                            pixel_count=area,
                            mean_hu=float(np.mean(vals)),
                            min_hu=float(np.min(vals)),
                            max_hu=float(np.max(vals)),
                            centroid_yx=cyx,
                            bbox_xywh=bbox,
                            location_label=_describe_location(cyx[1], bm),
                            status="calculated",
                        )
                    )

                for local_id, _area, cyx, bbox in isc_comps:
                    px = (isc_labels == local_id) & (label_map == 0)
                    eff_area = int(np.count_nonzero(px))
                    if eff_area < int(cfg.ischemia.min_area_px):
                        isc_mask[isc_labels == local_id] = 0
                        continue
                    vals = hu[px]
                    cid = next_cid
                    next_cid += 1
                    label_map[px] = cid
                    cands.append(
                        CandidateRegion(
                            candidate_id=cid,
                            slice_index=i,
                            anomaly_type="hypodense_ischemic",
                            anomaly_label_fr="Région hypodense/asymétrique candidate (piste ischémique)",
                            pixel_count=eff_area,
                            mean_hu=float(np.mean(vals)),
                            min_hu=float(np.min(vals)),
                            max_hu=float(np.max(vals)),
                            centroid_yx=cyx,
                            bbox_xywh=bbox,
                            location_label=_describe_location(cyx[1], bm),
                            status="calculated",
                        )
                    )

                calc_mask = ((hem_mask > 0) | (isc_mask > 0)).astype(np.uint8)
                slice_segs.append(
                    SliceSegmentation(
                        slice_index=i,
                        hemorrhage_mask=(hem_mask > 0).astype(np.uint8),
                        ischemia_mask=(isc_mask > 0).astype(np.uint8),
                        calculated_mask=calc_mask,
                        label_map=label_map,
                        manual_add_mask=np.zeros((h, w), dtype=np.uint8),
                        manual_erase_mask=np.zeros((h, w), dtype=np.uint8),
                        candidates=cands,
                        has_manual_edits=False,
                    )
                )
            seg_series = SeriesSegmentation(
                slices=tuple(slice_segs),
                hemorrhage_config=cfg.hemorrhage,
                ischemia_config=cfg.ischemia,
                run_hemorrhage=run_hem,
                run_ischemia=run_isc,
                is_hu_calibrated=is_hu,
                warnings=tuple(warnings),
            )
            d4 = time.perf_counter() - t3
            q.put(("step", 3, f"{d4:.1f} s".replace(".", ","), 0.90, "Analyse en cours : volume"))

            # Stage 5: Volume
            q.put(("step", 4, "en cours", 0.92, "Analyse en cours : volume"))
            t4 = time.perf_counter()
            calc_vol = compute_volume_from_masks(
                seg_series.calculated_mask_volume,
                series.geometry,
                label="Régions candidates calculées",
                mm3_per_ml=DEFAULT_CONFIG.volume.mm3_per_ml,
            )
            val_vol = compute_volume_from_masks(
                seg_series.validated_mask_volume,
                series.geometry,
                label="Régions validées par l'utilisateur",
                mm3_per_ml=DEFAULT_CONFIG.volume.mm3_per_ml,
            )
            summary = summarize_exam_analysis(seg_series, series.geometry, use_validated=False)
            d5 = time.perf_counter() - t4
            total_elapsed = time.perf_counter() - self._analysis_start_ts
            q.put(("step", 4, f"{d5:.1f} s".replace(".", ","), 1.0, "Analyse terminée"))
            q.put(("done", prep_series, seg_series, calc_vol, val_vol, summary, total_elapsed))
        except Exception as exc:
            q.put(("error", exc))

    def _finish_cancelled_analysis(self) -> None:
        self._analysis_running = False
        self._show_view("workspace")

    def _finish_error_analysis(self, exc: Exception) -> None:
        self._analysis_running = False
        messagebox.showerror("Erreur pendant l'analyse", str(exc))
        self._show_view("workspace")

    def _finish_completed_analysis(
        self,
        prep: PreprocessedSeries,
        seg: SeriesSegmentation,
        calc_vol: VolumeReport,
        val_vol: VolumeReport,
        summary: ExamAnalysisSummary,
        elapsed: float,
    ) -> None:
        self._analysis_running = False
        self._prog_result_mode = True
        if self.active_exam is not None:
            self.active_exam.preprocessed = prep
            self.active_exam.segmentation = seg
            self.active_exam.calc_volume = calc_vol
            self.active_exam.val_volume = val_vol
            self.active_exam.summary = summary
            self.active_exam.elapsed_seconds = elapsed
            if summary.affected_slices and (self.current_slice_idx + 1) not in summary.affected_slices:
                self.current_slice_idx = summary.affected_slices[0] - 1

        # Remove animated sweep line & show annotated reference slice
        self.prog_canvas.delete("scan_sweep")
        self._render_progress_canvas()
        self._draw_prog_gradient_bar(1.0)
        self.lbl_prog_title.configure(text="Analyse terminée")
        self.lbl_prog_sub.configure(text="Vérifier la synthèse ci-contre ou télécharger le rapport PDF.")
        self.lbl_prog_timer.configure(text=f"Durée : {elapsed:.1f} s".replace(".", ","))
        self.btn_prog_cancel.configure(state="disabled", text="Terminé")

        # Populate rich non-diagnostic description card
        suspected = summary.suspected_label
        is_hu = bool(self.active_exam and self.active_exam.series and self.active_exam.series.is_hu_calibrated)
        vol_txt = _fmt_ml(calc_vol.total_volume_ml) if is_hu else "Mode visuel (sans mL)"
        n_slices = len(summary.affected_slices)
        if n_slices == 0:
            desc = (
                "Aucune zone candidate majeure n'a été isolée sur les coupes analysées. "
                "Examiner la série dans la visionneuse avant toute conclusion."
            )
        else:
            s_range = f"{summary.affected_slices[0]}–{summary.affected_slices[-1]}"
            desc = (
                f"{summary.num_candidates} zone(s) candidate(s) repérée(s) sur les coupes {s_range}. "
                "Aide à la décision uniquement : inspecter les masques puis télécharger le rapport PDF."
            )
        self.lbl_prog_res_badge.configure(text=suspected)
        self.lbl_prog_res_vol.configure(text=vol_txt)
        self.lbl_prog_res_desc.configure(text=desc)
        self.prog_result_card.grid(row=1, column=0, sticky="ew")

    def _recompute_active_volumes(self) -> None:
        ex = self.active_exam
        if ex is None or ex.series is None or ex.segmentation is None:
            return
        ex.calc_volume = compute_volume_from_masks(
            ex.segmentation.calculated_mask_volume,
            ex.series.geometry,
            label="Régions candidates calculées",
            mm3_per_ml=DEFAULT_CONFIG.volume.mm3_per_ml,
        )
        ex.val_volume = compute_volume_from_masks(
            ex.segmentation.validated_mask_volume,
            ex.series.geometry,
            label="Régions validées par l'utilisateur",
            mm3_per_ml=DEFAULT_CONFIG.volume.mm3_per_ml,
        )

    # ------------------------------------------------------------------
    # Candidate Review Modal (F-11) & Save Session
    # ------------------------------------------------------------------
    def _open_review_modal(self) -> None:
        ex = self.active_exam
        if ex is None or ex.segmentation is None or ex.series is None:
            return

        modal = ctk.CTkToplevel(self)
        modal.title("Revue des zones candidates")
        modal.geometry("680x520")
        modal.configure(fg_color=BG_APP)
        modal.transient(self)
        modal.grab_set()

        top = ctk.CTkFrame(modal, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(14, 8))
        ctk.CTkLabel(
            top, text="Accepter ou rejeter les régions candidates", font=ctk.CTkFont(size=15, weight="bold")
        ).pack(side="left")

        ctk.CTkButton(
            top,
            text="Tout accepter",
            fg_color=ACCENT_TEAL,
            text_color=TEXT_ON_TEAL,
            width=105,
            height=28,
            command=lambda: (set_all_candidates_status(ex.segmentation, "accepted"), self._after_review_change(modal)),
        ).pack(side="right", padx=4)
        ctk.CTkButton(
            top,
            text="Tout rejeter",
            fg_color=BADGE_RED_BG,
            border_color=BADGE_RED_BORDER,
            border_width=1,
            text_color=BADGE_RED_TEXT,
            width=100,
            height=28,
            command=lambda: (set_all_candidates_status(ex.segmentation, "rejected"), self._after_review_change(modal)),
        ).pack(side="right", padx=4)
        if ex.segmentation.has_manual_edits:
            ctk.CTkButton(
                top,
                text="Annuler retouches",
                fg_color=BTN_DARK,
                hover_color=BTN_DARK_HOVER,
                text_color=TEXT_SECONDARY,
                width=120,
                height=28,
                command=lambda: (clear_manual_edits(ex.segmentation), self._after_review_change(modal)),
            ).pack(side="right", padx=4)

        scroll = ctk.CTkScrollableFrame(modal, fg_color=BG_CARD, border_color=BORDER_CARD, border_width=1)
        scroll.pack(fill="both", expand=True, padx=16, pady=(0, 14))

        unit_lbl = "UH" if ex.series.is_hu_calibrated else "/ 255"
        if not ex.segmentation.all_candidates:
            ctk.CTkLabel(
                scroll,
                text="Aucun candidat automatique détecté (retouches manuelles actives).",
                font=ctk.CTkFont(size=12),
                text_color=TEXT_SECONDARY,
            ).pack(anchor="w", padx=12, pady=12)
        for cand in ex.segmentation.all_candidates:
            card = ctk.CTkFrame(scroll, fg_color=BG_CARD_ALT, corner_radius=6)
            card.pack(fill="x", padx=6, pady=4)
            card.grid_columnconfigure(0, weight=1)

            kind = "Hyperdense" if cand.anomaly_type == "hyperdense_hemorrhagic" else "Hypodense"
            info = (
                f"#{cand.candidate_id} · Coupe {cand.slice_index + 1} · {kind} · "
                f"{cand.pixel_count} px · Moy. {cand.mean_hu:.1f} {unit_lbl}\n"
                f"{cand.location_label} · Statut : {cand.status.upper()}"
            )
            ctk.CTkLabel(card, text=info, justify="left", font=ctk.CTkFont(size=12)).grid(
                row=0, column=0, sticky="w", padx=10, pady=8
            )

            btns = ctk.CTkFrame(card, fg_color="transparent")
            btns.grid(row=0, column=1, sticky="e", padx=8)
            ctk.CTkButton(
                btns,
                text="Voir",
                width=50,
                height=26,
                fg_color=BTN_DARK,
                command=lambda s=cand.slice_index: (
                    setattr(self, "current_slice_idx", s),
                    self.ws_slider.set(s),
                    self._render_workspace_canvas(),
                ),
            ).pack(side="left", padx=2)
            ctk.CTkButton(
                btns,
                text="Accepter",
                width=72,
                height=26,
                fg_color=BADGE_GREEN_BG,
                text_color=BADGE_GREEN_TEXT,
                command=lambda cid=cand.candidate_id: (
                    set_candidate_status(ex.segmentation, cid, "accepted"),
                    self._after_review_change(modal),
                ),
            ).pack(side="left", padx=2)
            ctk.CTkButton(
                btns,
                text="Rejeter",
                width=68,
                height=26,
                fg_color=BADGE_RED_BG,
                text_color=BADGE_RED_TEXT,
                command=lambda cid=cand.candidate_id: (
                    set_candidate_status(ex.segmentation, cid, "rejected"),
                    self._after_review_change(modal),
                ),
            ).pack(side="left", padx=2)

    def _after_review_change(self, modal: ctk.CTkToplevel) -> None:
        self._recompute_active_volumes()
        self._refresh_workspace_result_card()
        self._render_workspace_canvas()
        modal.destroy()
        self._open_review_modal()

    def _on_save_session(self) -> None:
        ex = self.active_exam
        if ex is None or ex.series is None:
            messagebox.showinfo("Information", "Aucun examen actif à enregistrer.")
            return

        DATA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_json = DATA_RESULTS_DIR / f"session_{ex.series.case_id}_{stamp}.json"
        payload = {
            "exam_label": ex.exam_label,
            "case_id": ex.series.case_id,
            "timestamp": stamp,
            "app_version": APP_VERSION,
            "is_hu_calibrated": ex.series.is_hu_calibrated,
            "num_slices": ex.series.geometry.num_slices,
            "summary": {
                "suspected_type": ex.summary.suspected_type_label if ex.summary else None,
                "total_pixels": ex.summary.total_pixels if ex.summary else None,
                "total_volume_ml": ex.summary.total_volume_ml if ex.summary else None,
                "largest_zone_ml": ex.summary.largest_zone_volume_ml if ex.summary else None,
                "affected_slices": ex.summary.affected_slices_text if ex.summary else None,
            },
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        messagebox.showinfo("Enregistré", f"Session enregistrée dans :\n{out_json}")

    # ------------------------------------------------------------------
    # VIEW 4 : Evaluation Logic & Refresh
    # ------------------------------------------------------------------
    def _refresh_evaluation_view(self) -> None:
        for child in self.eval_table_frame.winfo_children():
            child.destroy()

        headers = ["EXAMEN", "RÉFÉRENCE (RADIOLOGUES)", "PRÉDIT", "PLUS GRANDE ZONE", "VERDICT"]
        hdr_row = ctk.CTkFrame(self.eval_table_frame, fg_color="transparent")
        hdr_row.pack(fill="x", pady=(0, 4))
        widths = [125, 165, 165, 115, 90]
        for title, w in zip(headers, widths):
            ctk.CTkLabel(
                hdr_row,
                text=title,
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color=TEXT_SECONDARY,
                width=w,
                anchor="w",
            ).pack(side="left", padx=4)

        summary = aggregate_batch_evaluation(self._eval_entries)
        self._eval_summary = summary

        if not summary.entries:
            display_rows = [
                ("Examen 001", "—", "—", "— mL", "—"),
                ("Examen 002", "—", "—", "— mL", "—"),
                ("Examen 003", "—", "—", "— mL", "—"),
            ]
        else:
            display_rows = [
                (
                    e.exam_label,
                    e.reference_label,
                    e.predicted_label,
                    e.largest_zone_text,
                    f"Dice {e.metrics.dice:.2f}".replace(".", ","),
                )
                for e in summary.entries
            ]

        for rdata in display_rows:
            ctk.CTkFrame(self.eval_table_frame, fg_color=BORDER_CARD, height=1).pack(fill="x", pady=4)
            r = ctk.CTkFrame(self.eval_table_frame, fg_color="transparent")
            r.pack(fill="x", pady=4)
            for idx_col, (cell, w) in enumerate(zip(rdata, widths)):
                ctk.CTkLabel(
                    r,
                    text=cell,
                    font=ctk.CTkFont(size=12, weight="bold" if idx_col == 0 else "normal"),
                    text_color=TEXT_PRIMARY,
                    width=w,
                    anchor="w",
                ).pack(side="left", padx=4)

        if not summary.entries:
            self.eval_kpi_labels["sens"].configure(text="—")
            self.eval_kpi_subs["sens"].configure(text="à calculer")
            self.eval_kpi_labels["spec"].configure(text="—")
            self.eval_kpi_subs["spec"].configure(text="à calculer")
            self.eval_kpi_labels["dice"].configure(text="—")
            self.eval_kpi_subs["dice"].configure(text="à calculer")
            self.eval_kpi_labels["time"].configure(text="—")
            self.eval_kpi_subs["time"].configure(text="cible : < 15 s")
            self.lbl_cm_vp.configure(text="VP —")
            self.lbl_cm_fn.configure(text="FN —")
            self.lbl_cm_fp.configure(text="FP —")
            self.lbl_cm_vn.configure(text="VN —")
            return

        n_cases = len(summary.entries)
        if summary.case_sensitivity is not None:
            self.eval_kpi_labels["sens"].configure(text=f"{summary.case_sensitivity * 100:.1f} %".replace(".", ","))
            self.eval_kpi_subs["sens"].configure(
                text=f"{summary.case_tp}/{summary.case_tp + summary.case_fn} cas positifs"
            )
        else:
            self.eval_kpi_labels["sens"].configure(text="—")
            self.eval_kpi_subs["sens"].configure(text="aucun cas positif")

        if summary.case_specificity is not None:
            self.eval_kpi_labels["spec"].configure(text=f"{summary.case_specificity * 100:.1f} %".replace(".", ","))
            self.eval_kpi_subs["spec"].configure(
                text=f"{summary.case_tn}/{summary.case_tn + summary.case_fp} cas sains"
            )
        else:
            self.eval_kpi_labels["spec"].configure(text="—")
            self.eval_kpi_subs["spec"].configure(text="aucun cas sain (voir voxel)")

        self.eval_kpi_labels["dice"].configure(
            text=f"{summary.mean_dice:.3f}".replace(".", ",") if summary.mean_dice is not None else "—"
        )
        self.eval_kpi_subs["dice"].configure(text=f"sur {n_cases} examen(s)")

        if summary.mean_elapsed_seconds is not None:
            self.eval_kpi_labels["time"].configure(
                text=f"{summary.mean_elapsed_seconds:.2f} s".replace(".", ",")
            )
        else:
            self.eval_kpi_labels["time"].configure(text="< 15 s")
        self.eval_kpi_subs["time"].configure(text="objectif : moins de 15 s")

        self.lbl_cm_vp.configure(text=f"VP {summary.case_tp}")
        self.lbl_cm_fn.configure(text=f"FN {summary.case_fn}")
        self.lbl_cm_fp.configure(text=f"FP {summary.case_fp}")
        self.lbl_cm_vn.configure(text=f"VN {summary.case_tn}")

    def _upsert_eval_entry(self, entry: ExamEvaluationEntry) -> None:
        self._eval_entries = [e for e in self._eval_entries if e.exam_label != entry.exam_label]
        self._eval_entries.append(entry)

    def _on_reset_evaluation(self) -> None:
        self._eval_entries.clear()
        self._refresh_evaluation_view()

    def _on_run_evaluation(self) -> None:
        if self.active_exam is None or self.active_exam.series is None or self.active_exam.segmentation is None:
            messagebox.showinfo(
                "Information",
                "Ouvrez et analysez d'abord un examen, ou utilisez « Évaluer un lot » sur un dossier de cas.",
            )
            return

        path = filedialog.askopenfilename(
            title="Sélectionner le masque de référence (.npy)",
            filetypes=[("Masques NumPy", "*.npy")],
        )
        if not path:
            return
        try:
            ref_mask = np.load(path)
            seg = self.active_exam.segmentation
            use_val = any(c.status == "accepted" for c in seg.all_candidates) or seg.has_manual_edits
            pred_mask = seg.validated_mask_volume if use_val else seg.calculated_mask_volume
            metrics = evaluate_segmentation(pred_mask, ref_mask, geometry=self.active_exam.series.geometry)
        except Exception as exc:
            messagebox.showerror("Erreur d'évaluation", str(exc))
            return

        self.active_exam.eval_metrics = metrics
        ref_pos = int(np.count_nonzero(ref_mask)) > 0
        pred_pos = int(np.count_nonzero(pred_mask)) > 0
        ref_str = "Lésion présente" if ref_pos else "Sain"
        pred_str = self.active_exam.summary.suspected_type_label if self.active_exam.summary else ("Positif" if pred_pos else "Sain")
        largest_str = (
            _fmt_ml(self.active_exam.summary.largest_zone_volume_ml)
            if self.active_exam.summary and self.active_exam.summary.largest_zone_volume_ml is not None
            else f"{self.active_exam.summary.largest_zone_pixels} px"
            if self.active_exam.summary
            else "— mL"
        )
        self._upsert_eval_entry(
            ExamEvaluationEntry(
                exam_label=self.active_exam.exam_label,
                reference_positive=ref_pos,
                predicted_positive=pred_pos,
                reference_label=ref_str,
                predicted_label=pred_str,
                largest_zone_text=largest_str,
                metrics=metrics,
                elapsed_seconds=self.active_exam.elapsed_seconds,
            )
        )
        self._refresh_evaluation_view()

    def _on_run_batch_evaluation(self) -> None:
        """Evaluate all case subfolders containing DICOM slices and a .npy reference mask."""
        initial = str(DATA_IMAGES_DIR) if DATA_IMAGES_DIR.exists() else "."
        root_folder = filedialog.askdirectory(
            initialdir=initial,
            title="Sélectionner le dossier du lot d'évaluation (sous-dossiers avec DICOM + .npy)",
        )
        if not root_folder:
            return

        self.evaluate_batch_directory(Path(root_folder))

    def evaluate_batch_directory(self, root_dir: Path) -> int:
        """Run pipeline and reference evaluation across every valid case subfolder under root_dir."""
        case_dirs = sorted(p for p in Path(root_dir).iterdir() if p.is_dir())
        if not case_dirs:
            messagebox.showinfo("Lot vide", "Aucun sous-dossier d'examen trouvé dans ce dossier.")
            return 0

        cfg = self._current_app_config()
        evaluated_count = 0
        skipped: list[str] = []

        for case_dir in case_dirs:
            ref_candidates = [
                case_dir / name
                for name in ("ref_mask.npy", "reference_mask.npy", "mask.npy", "ref.npy", "seg.npy")
                if (case_dir / name).is_file()
            ]
            if not ref_candidates:
                npy_files = sorted(case_dir.glob("*.npy"))
                ref_candidates = npy_files[:1]

            if not ref_candidates:
                skipped.append(f"{case_dir.name} (masque .npy manquant)")
                continue

            try:
                t_start = time.perf_counter()
                series = load_dicom_series(case_dir, volume_config=DEFAULT_CONFIG.volume)
                prep = preprocess_series(series, window_cfg=cfg.window, prep_cfg=cfg.preprocessing)
                seg = segment_series(
                    prep,
                    hemorrhage_cfg=cfg.hemorrhage,
                    ischemia_cfg=cfg.ischemia,
                    run_hemorrhage=bool(self.var_hem.get()),
                    run_ischemia=bool(self.var_isc.get()),
                )
                elapsed = time.perf_counter() - t_start
                ref_mask = np.load(ref_candidates[0])
                pred_mask = seg.calculated_mask_volume
                metrics = evaluate_segmentation(pred_mask, ref_mask, geometry=series.geometry)
                summary = summarize_exam_analysis(seg, series.geometry, use_validated=False)

                ref_pos = int(np.count_nonzero(ref_mask)) > 0
                pred_pos = int(np.count_nonzero(pred_mask)) > 0
                largest_str = (
                    _fmt_ml(summary.largest_zone_volume_ml)
                    if summary.largest_zone_volume_ml is not None
                    else f"{summary.largest_zone_pixels} px"
                )
                self._upsert_eval_entry(
                    ExamEvaluationEntry(
                        exam_label=case_dir.name,
                        reference_positive=ref_pos,
                        predicted_positive=pred_pos,
                        reference_label="Lésion présente" if ref_pos else "Sain",
                        predicted_label=summary.suspected_type_label,
                        largest_zone_text=largest_str,
                        metrics=metrics,
                        elapsed_seconds=elapsed,
                    )
                )
                evaluated_count += 1
            except Exception as exc:
                skipped.append(f"{case_dir.name} ({exc})")

        self._refresh_evaluation_view()
        if evaluated_count == 0:
            messagebox.showwarning(
                "Aucun examen évalué",
                "Aucun sous-dossier exploitable (DICOM + masque .npy) n'a été trouvé.\n"
                + ("\n".join(skipped[:5]) if skipped else ""),
            )
        elif skipped:
            messagebox.showinfo(
                "Évaluation du lot terminée",
                f"{evaluated_count} examen(s) évalué(s).\nIgnorés ({len(skipped)}) : {', '.join(skipped[:4])}",
            )
        return evaluated_count

    # ------------------------------------------------------------------
    # VIEW 5 : Report Preview & Export
    # ------------------------------------------------------------------
    def _open_report_view(self) -> None:
        if self.active_exam is None or self.active_exam.segmentation is None:
            messagebox.showinfo("Information", "Lancez d'abord l'analyse complète avant de générer le rapport.")
            return
        self._show_view("report")

    def _refresh_report_view(self) -> None:
        ex = self.active_exam
        if ex is None or ex.series is None or ex.preprocessed is None or ex.segmentation is None or ex.summary is None:
            return

        use_val = any(c.status == "accepted" for c in ex.segmentation.all_candidates) or ex.segmentation.has_manual_edits
        summary = summarize_exam_analysis(ex.segmentation, ex.series.geometry, use_validated=use_val)
        ex.summary = summary

        title_suffix = " (modifié manuellement)" if ex.segmentation.has_manual_edits else ""
        self.lbl_paper_title.configure(text=f"Rapport d'analyse · {ex.exam_label}{title_suffix}")
        self.paper_kv_labels["type"].configure(text=summary.suspected_type_label)

        if summary.total_volume_ml is not None:
            vol_txt = _fmt_ml(summary.total_volume_ml)
            lg_txt = _fmt_ml(summary.largest_zone_volume_ml)
        else:
            vol_txt = f"{summary.total_pixels} px (volume mL bloqué)"
            lg_txt = f"{summary.largest_zone_pixels} px"

        self.paper_kv_labels["volume"].configure(text=vol_txt)
        self.paper_kv_labels["largest"].configure(text=lg_txt)
        self.paper_kv_labels["slices"].configure(text=summary.affected_slices_text)

        if ex.series.is_hu_calibrated:
            win_txt = f"Cérébrale · W {int(round(self.window_width_val))} / L {int(round(self.window_center_val))}"
        else:
            win_txt = f"Visuel 0-255 · W {int(round(self.window_width_val))} / L {int(round(self.window_center_val))}"
        self.paper_kv_labels["window"].configure(text=win_txt)
        self.lbl_ctrl_measured.configure(text=vol_txt)

        # Render representative slice thumbnail onto black box (always Superposition)
        rep_idx = (summary.affected_slices[0] - 1) if summary.affected_slices else self.current_slice_idx
        overlay_rgb = self._build_slice_rgb(rep_idx, include_overlay=True, layer_override="Superposition")
        pil_thumb = Image.fromarray(overlay_rgb).resize((172, 172), Image.BILINEAR)
        self._report_img_ref = ctk.CTkImage(light_image=pil_thumb, dark_image=pil_thumb, size=(172, 172))
        self.lbl_paper_thumb.configure(image=self._report_img_ref, text="")

    def _on_copy_report_text(self) -> None:
        ex = self.active_exam
        if ex is None or ex.summary is None:
            return
        abc2 = self.ent_abc2.get().strip() or "non saisi"
        vol_txt = (
            _fmt_ml(ex.summary.total_volume_ml)
            if ex.summary.total_volume_ml is not None
            else f"{ex.summary.total_pixels} px (sans géométrie mL)"
        )
        txt = (
            f"Rapport d'analyse - {ex.exam_label}\n"
            f"Type suspecté : {ex.summary.suspected_type_label}\n"
            f"Volume détecté : {vol_txt}\n"
            f"Coupes concernées : {ex.summary.affected_slices_text}\n"
            f"Estimation ABC/2 : {abc2}\n"
            "Ce rapport est une aide à la décision. Il ne constitue pas un diagnostic."
        )
        self.clipboard_clear()
        self.clipboard_append(txt)
        self.lbl_report_status.configure(text="Texte copié dans le presse-papiers.")

    def _on_export_pdf(self) -> None:
        ex = self.active_exam
        if (
            ex is None
            or ex.series is None
            or ex.preprocessed is None
            or ex.segmentation is None
            or ex.calc_volume is None
            or ex.val_volume is None
        ):
            messagebox.showinfo("Information", "Aucune analyse disponible à exporter.")
            return

        DATA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        default_name = f"rapport_{ex.series.case_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        out_path = filedialog.asksaveasfilename(
            initialdir=str(DATA_RESULTS_DIR),
            initialfile=default_name,
            defaultextension=".pdf",
            filetypes=[("Documents PDF", "*.pdf")],
            title="Exporter le rapport PDF",
        )
        if not out_path:
            return

        try:
            pdf_path = generate_pdf_report(
                output_path=out_path,
                series=ex.series,
                preprocessed=ex.preprocessed,
                segmentation=ex.segmentation,
                calculated_volume=ex.calc_volume,
                validated_volume=ex.val_volume,
                app_config=self._current_app_config(),
                evaluation_metrics=ex.eval_metrics,
                abc2_estimate=self.ent_abc2.get(),
            )
        except Exception as exc:
            messagebox.showerror("Erreur PDF", f"Impossible de générer le PDF : {exc}")
            return

        self.lbl_report_status.configure(text=f"PDF exporté : {pdf_path.name}")
        messagebox.showinfo("Rapport exporté", f"Rapport PDF généré avec succès :\n{pdf_path}")


def launch_app() -> None:
    """Create and run the AVC-Vision CustomTkinter application."""
    app = StrokeAnalyzerApp()
    app.mainloop()
