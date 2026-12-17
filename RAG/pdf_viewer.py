"""A small Tkinter PDF viewer with precise text highlighting using PDF coordinates."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

import fitz
from PIL import Image, ImageDraw, ImageTk


class PDFViewer(ttk.Frame):
    """Render one PDF page at a time and highlight exact passages using PDF coordinates."""

    # Light green for highest-similarity highlight (RGB: 0.56, 0.93, 0.56) with ~45% opacity
    PRIMARY_HIGHLIGHT_FILL = (143, 237, 143, 115)   # Light green with opacity
    PRIMARY_HIGHLIGHT_OUTLINE = (100, 200, 100, 200)
    
    # Yellow for secondary highlights (kept for compatibility)
    SECONDARY_HIGHLIGHT_FILL = (255, 218, 74, 105)
    SECONDARY_HIGHLIGHT_OUTLINE = (225, 148, 0, 220)

    def __init__(
        self,
        parent: tk.Misc,
        pdf_path: str | Path,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent, **kwargs)
        self.pdf_path = Path(pdf_path)
        self.pdf = fitz.open(self.pdf_path)
        self.page_number = 1
        self.primary_highlight_rects: list[tuple[float, float, float, float]] = []
        self.secondary_highlight_rects: list[tuple[float, float, float, float]] = []
        self._photo: ImageTk.PhotoImage | None = None
        self._resize_job: str | None = None

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=8, pady=8)
        self.previous_button = ttk.Button(
            controls, text="◀ Previous", command=self.previous_page
        )
        self.previous_button.pack(side="left")
        self.page_label = ttk.Label(controls, anchor="center")
        self.page_label.pack(side="left", expand=True, fill="x", padx=8)
        self.next_button = ttk.Button(
            controls, text="Next ▶", command=self.next_page
        )
        self.next_button.pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, background="#dce2e8", highlightthickness=0)
        vertical_scroll = ttk.Scrollbar(
            body, orient="vertical", command=self.canvas.yview
        )
        horizontal_scroll = ttk.Scrollbar(
            body, orient="horizontal", command=self.canvas.xview
        )
        self.canvas.configure(
            yscrollcommand=vertical_scroll.set,
            xscrollcommand=horizontal_scroll.set,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical_scroll.grid(row=0, column=1, sticky="ns")
        horizontal_scroll.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.canvas.bind("<Configure>", self._schedule_render)
        self.show_page(1)

    def show_page(
        self,
        page_number: int,
        primary_rects: list[tuple[float, float, float, float]] | None = None,
        secondary_rects: list[tuple[float, float, float, float]] | None = None,
    ) -> None:
        """Show a page with primary (light green) and secondary (yellow) highlights."""
        self.page_number = min(max(page_number, 1), len(self.pdf))
        self.primary_highlight_rects = primary_rects if primary_rects is not None else []
        self.secondary_highlight_rects = secondary_rects if secondary_rects is not None else []
        self._render_page()

    def previous_page(self) -> None:
        self.show_page(self.page_number - 1, [], [])

    def next_page(self) -> None:
        self.show_page(self.page_number + 1, [], [])

    def _schedule_render(self, _event: tk.Event) -> None:
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._render_page)

    def _render_page(self) -> None:
        self._resize_job = None
        if not self.winfo_exists():
            return

        page = self.pdf[self.page_number - 1]
        canvas_width = max(self.canvas.winfo_width() - 24, 320)
        canvas_height = max(self.canvas.winfo_height() - 24, 400)
        scale = min(
            canvas_width / page.rect.width,
            canvas_height / page.rect.height,
            2.0,
        )
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

        if self.primary_highlight_rects or self.secondary_highlight_rects:
            draw = ImageDraw.Draw(image, "RGBA")

            # Draw secondary highlights first (yellow)
            for x0, y0, x1, y1 in self.secondary_highlight_rects:
                draw.rectangle(
                    (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                    fill=self.SECONDARY_HIGHLIGHT_FILL,
                    outline=self.SECONDARY_HIGHLIGHT_OUTLINE,
                    width=2,
                )

            # Draw primary highlights on top (light green)
            for x0, y0, x1, y1 in self.primary_highlight_rects:
                draw.rectangle(
                    (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                    fill=self.PRIMARY_HIGHLIGHT_FILL,
                    outline=self.PRIMARY_HIGHLIGHT_OUTLINE,
                    width=2,
                )

        self._photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(12, 12, anchor="nw", image=self._photo)
        self.canvas.configure(
            scrollregion=(0, 0, image.width + 24, image.height + 24)
        )
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self.page_label.configure(
            text=f"Page {self.page_number} of {len(self.pdf)}"
        )
        self.previous_button.configure(
            state="normal" if self.page_number > 1 else "disabled"
        )
        self.next_button.configure(
            state="normal" if self.page_number < len(self.pdf) else "disabled"
        )

    def destroy(self) -> None:
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
            self._resize_job = None
        self.pdf.close()
        super().destroy()