"""Full-screen Textual dashboard prototype for training logs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from dataclasses import dataclass, field
from math import cos, sin
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.reactive import reactive
from textual.widgets import DataTable, Footer, Header, Static

from .display import SCALAR_METRIC_SPECS, TrainerDisplay, TrainerDisplayConfig


@dataclass
class DashboardFrame:
    """One synthetic training snapshot for the demo dashboard."""

    epoch: int
    max_epoch: int
    marker: str
    train_loss: float
    valid_loss: float
    recon_train: float
    recon_valid: float
    book_train: float
    book_valid: float
    dead_train: float
    dead_valid: float
    coll_train: float
    coll_valid: float
    codes: int

    @property
    def progress(self) -> float:
        return self.epoch / self.max_epoch


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))


def build_demo_frame(epoch: int, *, max_epoch: int = 1200) -> DashboardFrame:
    """Produce one deterministic dashboard frame."""

    progress = epoch / max_epoch
    recon_base = 0.0408 - progress * 0.0081
    recon_valid = recon_base + 0.00028 * sin(epoch * 0.23) + 0.00011 * cos(epoch * 0.07)
    recon_train = recon_valid + 0.00018 + 0.00008 * sin(epoch * 0.16 + 0.4)

    train_loss = recon_train + 0.00005 * sin(epoch * 0.09)
    valid_loss = recon_valid + 0.00305 + 0.00025 * cos(epoch * 0.18)

    book_valid = 0.00355 - progress * 0.00065 + 0.00016 * sin(epoch * 0.19 + 0.7)
    dead_valid = _clamp(0.16 - progress * 0.095 + 0.003 * sin(epoch * 0.11), 0.062, 0.18)
    coll_valid = _clamp(0.016 - progress * 0.0035 + 0.00065 * cos(epoch * 0.17 + 0.5), 0.009, 0.019)
    codes = round(832 + progress * 160 + 7 * sin(epoch * 0.15))

    improved = []
    if epoch % 5 == 0:
        improved.append("usage")
    if epoch % 7 == 0:
        improved.append("recon")
    if epoch % 11 == 0:
        improved.append("coll")

    if len(improved) > 1:
        marker = "multi"
    elif improved:
        marker = improved[0]
    else:
        marker = "eval"

    return DashboardFrame(
        epoch=epoch,
        max_epoch=max_epoch,
        marker=marker,
        train_loss=train_loss,
        valid_loss=valid_loss,
        recon_train=recon_train,
        recon_valid=recon_valid,
        book_train=0.0,
        book_valid=book_valid,
        dead_train=dead_valid,
        dead_valid=dead_valid,
        coll_train=_clamp(coll_valid * 0.52 + 0.0008 * sin(epoch * 0.13), 0.004, 0.012),
        coll_valid=coll_valid,
        codes=codes,
    )


def best_metric_rows(current_epoch: int, *, max_epoch: int = 1200) -> list[tuple[str, str, int, str, str]]:
    """Build per-metric best rows for the demo table."""

    directions = {
        "loss": "min",
        "recon": "min",
        "book": "min",
        "dead": "min",
        "coll": "min",
        "codes": "max",
    }
    best_rows: dict[str, tuple[str, str, int, str, str] | None] = {name: None for name in directions}

    for epoch in range(1, current_epoch + 1):
        frame = build_demo_frame(epoch, max_epoch=max_epoch)
        values = {
            "loss": (frame.train_loss, frame.valid_loss),
            "recon": (frame.recon_train, frame.recon_valid),
            "book": (frame.book_train, frame.book_valid),
            "dead": (frame.dead_train, frame.dead_valid),
            "coll": (frame.coll_train, frame.coll_valid),
            "codes": (float(frame.codes), float(frame.codes)),
        }
        for name, (train_value, valid_value) in values.items():
            current = best_rows[name]
            if current is None:
                improved = True
            else:
                _, direction, _, _, current_valid = current
                best_value = float(current_valid.split("/")[0]) if name == "codes" else float(current_valid)
                improved = valid_value > best_value if direction == "max" else valid_value < best_value
            if improved:
                if name == "codes":
                    train_text = f"{int(train_value)}/1024"
                    valid_text = f"{int(valid_value)}/1024"
                elif name in {"dead", "coll"}:
                    train_text = f"{train_value:.3f}"
                    valid_text = f"{valid_value:.3f}"
                else:
                    train_text = f"{train_value:.4f}"
                    valid_text = f"{valid_value:.4f}"
                best_rows[name] = (name, directions[name], epoch, train_text, valid_text)

    return [row for row in best_rows.values() if row is not None]


class Board(Vertical):
    """One bordered panel inside the dashboard."""


class DashboardTitle(Static):
    """Large headline panel."""


class MetricStatic(Static):
    """Reusable metric block."""


class TrainingDashboardApp(App[None]):
    """Interactive demo of a full-screen training dashboard."""

    CSS = """
    Screen {
        background: #071116;
        color: #ebf7f3;
        layout: vertical;
    }

    Header {
        background: #0d1d25;
        color: #ebf7f3;
    }

    Footer {
        background: #0d1d25;
        color: #8ca8a5;
    }

    #layout {
        layout: vertical;
        padding: 1 2;
        height: 1fr;
    }

    #topbar, #midbar, #mainbar {
        layout: horizontal;
        height: auto;
        margin-bottom: 1;
    }

    #mainbar {
        height: 1fr;
    }

    Board {
        border: round #2b4c56;
        background: #0d171d 80%;
        padding: 1 2;
        margin-right: 1;
    }

    #mainbar Board:last-child,
    #midbar Board:last-child,
    #topbar Board:last-child {
        margin-right: 0;
    }

    #hero {
        width: 2fr;
        min-height: 11;
    }

    #run-meta {
        width: 1fr;
        min-height: 11;
    }

    #progress-board {
        width: 2fr;
        min-height: 9;
    }

    #health-board {
        width: 1fr;
        min-height: 9;
    }

    #history-board {
        width: 2fr;
        height: 1fr;
    }

    #best-board {
        width: 1fr;
        height: 1fr;
    }

    .board-title {
        text-style: bold;
        color: #76e3d8;
        margin-bottom: 1;
    }

    #hero-copy {
        color: #8ca8a5;
    }

    #hero-headline {
        color: #f4fffc;
        text-style: bold;
    }

    .metric-grid {
        layout: grid;
        grid-size: 2;
        grid-gutter: 1 2;
    }

    MetricStatic {
        height: auto;
        color: #ebf7f3;
    }

    .metric-label {
        color: #8ca8a5;
    }

    .metric-value {
        color: #ebf7f3;
        text-style: bold;
    }

    .metric-good {
        color: #b8dd49;
        text-style: bold;
    }

    .metric-bad {
        color: #ff6b63;
        text-style: bold;
    }

    .metric-warn {
        color: #f1c76d;
        text-style: bold;
    }

    .metric-cyan {
        color: #76e3d8;
        text-style: bold;
    }

    #epoch-big {
        color: #f1c76d;
        text-style: bold;
    }

    #phase-big {
        color: #76e3d8;
        text-style: bold;
    }

    #recent-table, #best-table {
        height: 1fr;
    }

    """

    BINDINGS = [("q", "quit", "Quit"), ("space", "toggle", "Pause")]

    epoch = reactive(398)
    paused = reactive(False)
    max_epoch = 1200

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="layout"):
            with Horizontal(id="topbar"):
                with Board(id="hero"):
                    yield Static("AUTOENCODERS / TRAINING MONITOR", classes="board-title")
                    yield Static("Quantized Runboard", id="hero-headline")
                    yield Static(
                        "A Textual prototype for a real full-screen terminal training page: "
                        "whole-page refresh, responsive panels, recent evaluation frames, and "
                        "a per-metric best ledger.",
                        id="hero-copy",
                    )
                with Board(id="run-meta"):
                    yield Static("RUN META", classes="board-title")
                    yield Static("", id="run-meta-body")
            with Horizontal(id="midbar"):
                with Board(id="progress-board"):
                    yield Static("TRAINING PROGRESS", classes="board-title")
                    yield Static("", id="progress-body")
                with Board(id="health-board"):
                    yield Static("QUANTIZER HEALTH", classes="board-title")
                    yield Static("", id="health-body")
            with Horizontal(id="mainbar"):
                with Board(id="history-board"):
                    yield Static("RECENT EVALUATION FRAMES", classes="board-title")
                    yield DataTable(id="recent-table", zebra_stripes=True, cursor_type="row")
                with Board(id="best-board"):
                    yield Static("BEST METRIC LEDGER", classes="board-title")
                    yield DataTable(id="best-table", zebra_stripes=True, cursor_type="row")
        yield Footer()

    def on_mount(self) -> None:
        recent = self.query_one("#recent-table", DataTable)
        recent.add_columns("State", "Marker", "Epoch", "Train", "Valid", "Recon", "Book", "Dead", "Coll", "Codes")
        best = self.query_one("#best-table", DataTable)
        best.add_columns("Metric", "Dir", "Epoch", "Train", "Valid")
        self.set_interval(1.2, self.advance_epoch)
        self.refresh_dashboard()

    def action_toggle(self) -> None:
        self.paused = not self.paused
        self.refresh_dashboard()

    def advance_epoch(self) -> None:
        if self.paused:
            return
        self.epoch = 398 if self.epoch >= 1114 else self.epoch + 1
        self.refresh_dashboard()

    def refresh_dashboard(self) -> None:
        frame = build_demo_frame(self.epoch, max_epoch=self.max_epoch)
        progress_percent = frame.progress * 100
        rate = 2.4 + 0.18 * sin(frame.epoch * 0.2)
        eta_epochs = self.max_epoch - frame.epoch
        eta_minutes = max(1, round(eta_epochs / rate))

        self.query_one("#run-meta-body", Static).update(
            "\n".join(
                [
                    "[#8ca8a5]MODEL[/]   [#ebf7f3]ResidualQuantizedAutoencoderModel[/]",
                    "[#8ca8a5]DATA[/]    [#ebf7f3]mind / llama3[/]",
                    "[#8ca8a5]DEVICE[/]  [#ebf7f3]cuda:0[/]",
                    "[#8ca8a5]MODE[/]    [#ebf7f3]full_dataset_as_splits[/]",
                    "",
                    f"[#8ca8a5]EPOCH[/]   [#f1c76d bold]{frame.epoch}[/]",
                    f"[#8ca8a5]MARKER[/]  [#76e3d8 bold]{frame.marker.upper()}[/]",
                ]
            )
        )

        self.query_one("#progress-body", Static).update(
            "\n".join(
                [
                    f"[#f4fffc bold]{progress_percent:5.1f}%[/]   [#8ca8a5]{frame.epoch}/{self.max_epoch} epochs[/]",
                    f"[#76e3d8]{'█' * int(progress_percent / 4):<25}[/] [#8ca8a5]{progress_percent:5.1f}%[/]",
                    "",
                    f"[#8ca8a5]EPOCH RATE[/] [#ebf7f3]{rate:0.2f}/min[/]    "
                    f"[#8ca8a5]ETA[/] [#ebf7f3]{eta_minutes} min[/]    "
                    f"[#8ca8a5]REFRESH[/] [#ebf7f3]1.2 s[/]    "
                    f"[#8ca8a5]STATE[/] [#ebf7f3]{'paused' if self.paused else 'live'}[/]"
                ]
            )
        )

        self.query_one("#health-body", Static).update(
            "\n".join(
                [
                    f"[#8ca8a5]RECON[/] [#b8dd49 bold]{frame.recon_valid:0.4f}[/]",
                    f"[#8ca8a5]BOOK [/][#ff6b63 bold]{frame.book_valid:0.4f}[/]",
                    f"[#8ca8a5]DEAD [/][#f1c76d bold]{frame.dead_valid:0.3f}[/]",
                    f"[#8ca8a5]COLL [/][#f1c76d bold]{frame.coll_valid:0.3f}[/]",
                    f"[#8ca8a5]CODES[/][#ebf7f3 bold]{frame.codes}/1024[/]",
                    f"[#8ca8a5]LOSS [/][#ebf7f3 bold]{frame.train_loss:0.4f}/{frame.valid_loss:0.4f}[/]",
                ]
            )
        )

        recent = self.query_one("#recent-table", DataTable)
        recent.clear()
        for epoch in range(max(1, self.epoch - 20), self.epoch + 1):
            item = build_demo_frame(epoch, max_epoch=self.max_epoch)
            state = "BEST" if item.marker != "eval" else "EVAL"
            recent.add_row(
                state,
                f"<{item.marker[:5].ljust(5)}>",
                str(item.epoch),
                f"{item.train_loss:0.4f}",
                f"{item.valid_loss:0.4f}",
                f"{item.recon_train:0.4f}/{item.recon_valid:0.4f}",
                f"{item.book_train:0.4f}/{item.book_valid:0.4f}",
                f"{item.dead_train:0.3f}/{item.dead_valid:0.3f}",
                f"{item.coll_train:0.3f}/{item.coll_valid:0.3f}",
                f"{item.codes}/1024",
            )

        best = self.query_one("#best-table", DataTable)
        best.clear()
        for metric, direction, epoch, train_value, valid_value in best_metric_rows(self.epoch, max_epoch=self.max_epoch):
            best.add_row(metric, direction, str(epoch), train_value, valid_value)


@dataclass
class DashboardRecentRow:
    """One persisted evaluation or best-event row."""

    state: str
    marker: str
    epoch_label: str
    train_loss: str
    valid_loss: str
    recon: str
    book: str
    dead: str
    coll: str
    codes: str


@dataclass
class DashboardBestRow:
    """Best epoch summary for one tracked metric."""

    metric: str
    direction: str
    epoch_label: str
    train_value: str
    valid_value: str


@dataclass
class DashboardLiveState:
    """Mutable shared state between trainer and Textual app."""

    model_name: str = "unknown"
    dataset_name: str = "unknown"
    device: str = "unknown"
    epoch_budget: str = "?"
    current_epoch_label: str = "000"
    phase: str = "idle"
    batch_index: int = 0
    total_batches: int = 0
    recent_rows: list[DashboardRecentRow] = field(default_factory=list)
    best_rows: dict[str, DashboardBestRow] = field(default_factory=dict)
    live_metrics: dict[str, float] = field(default_factory=dict)
    metric_visibility: dict[str, bool] = field(default_factory=dict)
    finished: bool = False
    started: bool = False
    finished_at: float | None = None
    final_summary: dict[str, str] = field(default_factory=dict)


class DashboardStateController:
    """Thread-safe bridge between the trainer and the Textual UI."""

    def __init__(self, *, recent_limit: int = 24) -> None:
        self._lock = threading.Lock()
        self.recent_limit = recent_limit
        self.state = DashboardLiveState()

    def snapshot(self) -> DashboardLiveState:
        with self._lock:
            return DashboardLiveState(
                model_name=self.state.model_name,
                dataset_name=self.state.dataset_name,
                device=self.state.device,
                epoch_budget=self.state.epoch_budget,
                current_epoch_label=self.state.current_epoch_label,
                phase=self.state.phase,
                batch_index=self.state.batch_index,
                total_batches=self.state.total_batches,
                recent_rows=list(self.state.recent_rows),
                best_rows=dict(self.state.best_rows),
                live_metrics=dict(self.state.live_metrics),
                metric_visibility=dict(self.state.metric_visibility),
                finished=self.state.finished,
                started=self.state.started,
                finished_at=self.state.finished_at,
                final_summary=dict(self.state.final_summary),
            )

    def set_metric_visibility(self, visibility: dict[str, bool]) -> None:
        with self._lock:
            self.state.metric_visibility = dict(visibility)

    def set_run_meta(self, *, model_name: str, dataset_name: str, device: str, epoch_budget: str) -> None:
        with self._lock:
            self.state.model_name = model_name
            self.state.dataset_name = dataset_name
            self.state.device = device
            self.state.epoch_budget = epoch_budget
            self.state.started = True

    def update_progress(
        self,
        *,
        epoch_label: str,
        phase: str,
        batch_index: int,
        total_batches: int,
        metrics: dict[str, float],
    ) -> None:
        with self._lock:
            self.state.current_epoch_label = epoch_label
            self.state.phase = phase
            self.state.batch_index = batch_index
            self.state.total_batches = total_batches
            self.state.live_metrics = dict(metrics)

    def record_epoch_row(
        self,
        *,
        row: DashboardRecentRow,
        best_rows: dict[str, DashboardBestRow] | None = None,
    ) -> None:
        with self._lock:
            self.state.recent_rows.append(row)
            self.state.recent_rows = self.state.recent_rows[-self.recent_limit :]
            if best_rows:
                self.state.best_rows.update(best_rows)

    def mark_finished(self, *, final_summary: dict[str, str]) -> None:
        with self._lock:
            self.state.finished = True
            self.state.finished_at = time.monotonic()
            self.state.final_summary = dict(final_summary)


def _state_to_payload(state: DashboardLiveState) -> dict[str, object]:
    """Convert a live dashboard state into a JSON-serializable payload."""

    return {
        "model_name": state.model_name,
        "dataset_name": state.dataset_name,
        "device": state.device,
        "epoch_budget": state.epoch_budget,
        "current_epoch_label": state.current_epoch_label,
        "phase": state.phase,
        "batch_index": state.batch_index,
        "total_batches": state.total_batches,
        "recent_rows": [asdict(row) for row in state.recent_rows],
        "best_rows": {name: asdict(row) for name, row in state.best_rows.items()},
        "live_metrics": dict(state.live_metrics),
        "metric_visibility": dict(state.metric_visibility),
        "finished": state.finished,
        "started": state.started,
        "finished_at": state.finished_at,
        "final_summary": dict(state.final_summary),
    }


def _state_from_payload(payload: dict[str, object]) -> DashboardLiveState:
    """Rehydrate a dashboard state from a JSON payload."""

    recent_rows = [DashboardRecentRow(**row) for row in payload.get("recent_rows", [])]
    best_rows = {
        name: DashboardBestRow(**row)
        for name, row in (payload.get("best_rows", {}) or {}).items()
    }
    return DashboardLiveState(
        model_name=str(payload.get("model_name", "unknown")),
        dataset_name=str(payload.get("dataset_name", "unknown")),
        device=str(payload.get("device", "unknown")),
        epoch_budget=str(payload.get("epoch_budget", "?")),
        current_epoch_label=str(payload.get("current_epoch_label", "000")),
        phase=str(payload.get("phase", "idle")),
        batch_index=int(payload.get("batch_index", 0)),
        total_batches=int(payload.get("total_batches", 0)),
        recent_rows=recent_rows,
        best_rows=best_rows,
        live_metrics={key: float(value) for key, value in (payload.get("live_metrics", {}) or {}).items()},
        metric_visibility={key: bool(value) for key, value in (payload.get("metric_visibility", {}) or {}).items()},
        finished=bool(payload.get("finished", False)),
        started=bool(payload.get("started", False)),
        finished_at=float(payload["finished_at"]) if payload.get("finished_at") is not None else None,
        final_summary={key: str(value) for key, value in (payload.get("final_summary", {}) or {}).items()},
    )


def write_dashboard_state(path: Path, state: DashboardLiveState) -> None:
    """Persist a snapshot atomically so the Textual subprocess can poll it safely."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    payload = _state_to_payload(state)
    temp_path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
    temp_path.replace(path)


def read_dashboard_state(path: Path) -> DashboardLiveState:
    """Load the latest snapshot from disk, tolerating startup races."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return DashboardLiveState()
    return _state_from_payload(payload)


class LiveTrainingDashboardApp(App[None]):
    """Whole-page terminal dashboard backed by live trainer state."""

    CSS = TrainingDashboardApp.CSS

    def __init__(self, snapshot_provider, *, refresh_hz: float = 6.0, exit_delay: float = 1.0) -> None:
        super().__init__()
        self.snapshot_provider = snapshot_provider
        self.refresh_hz = refresh_hz
        self.exit_delay = exit_delay

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="layout"):
            with Horizontal(id="topbar"):
                with Board(id="hero"):
                    yield Static("AUTOENCODERS / TRAINING MONITOR", classes="board-title")
                    yield Static("Live Training Dashboard", id="hero-headline")
                    yield Static(
                        "A whole-page terminal view for real training runs: run state, "
                        "live progress, quantizer health, recent evaluation frames, and "
                        "a per-metric best ledger.",
                        id="hero-copy",
                    )
                with Board(id="run-meta"):
                    yield Static("RUN META", classes="board-title")
                    yield Static("", id="run-meta-body")
            with Horizontal(id="midbar"):
                with Board(id="progress-board"):
                    yield Static("TRAINING PROGRESS", classes="board-title")
                    yield Static("", id="progress-body")
                with Board(id="health-board"):
                    yield Static("QUANTIZER HEALTH", classes="board-title")
                    yield Static("", id="health-body")
            with Horizontal(id="mainbar"):
                with Board(id="history-board"):
                    yield Static("RECENT EVALUATION FRAMES", classes="board-title")
                    yield DataTable(id="recent-table", zebra_stripes=True, cursor_type="row")
                with Board(id="best-board"):
                    yield Static("BEST METRIC LEDGER", classes="board-title")
                    yield DataTable(id="best-table", zebra_stripes=True, cursor_type="row")
        yield Footer()

    def on_mount(self) -> None:
        recent = self.query_one("#recent-table", DataTable)
        recent.add_columns("State", "Marker", "Epoch", "Train", "Valid", "Recon", "Book", "Dead", "Coll", "Codes")
        best = self.query_one("#best-table", DataTable)
        best.add_columns("Metric", "Dir", "Epoch", "Train", "Valid")
        self.set_interval(1 / self.refresh_hz, self.refresh_from_state)
        self.refresh_from_state()

    def refresh_from_state(self) -> None:
        snapshot = self.snapshot_provider()
        self.query_one("#run-meta-body", Static).update(
            "\n".join(
                [
                    f"[#8ca8a5]MODEL[/]   [#ebf7f3]{snapshot.model_name}[/]",
                    f"[#8ca8a5]DATA[/]    [#ebf7f3]{snapshot.dataset_name}[/]",
                    f"[#8ca8a5]DEVICE[/]  [#ebf7f3]{snapshot.device}[/]",
                    "",
                    f"[#8ca8a5]EPOCH[/]   [#f1c76d bold]{snapshot.current_epoch_label}[/]",
                    f"[#8ca8a5]PHASE[/]   [#76e3d8 bold]{snapshot.phase.upper()}[/]",
                    f"[#8ca8a5]BUDGET[/]  [#ebf7f3]{snapshot.epoch_budget}[/]",
                ]
            )
        )

        progress = 0.0
        if "/" in snapshot.current_epoch_label:
            try:
                current, total = snapshot.current_epoch_label.split("/", 1)
                progress = int(current) / max(int(total), 1)
            except ValueError:
                progress = 0.0
        bar_width = 25
        filled = int(progress * bar_width)
        live_loss = snapshot.live_metrics.get("loss")
        self.query_one("#progress-body", Static).update(
            "\n".join(
                [
                    f"[#f4fffc bold]{progress * 100:5.1f}%[/]   [#8ca8a5]{snapshot.batch_index}/{max(snapshot.total_batches, 1)} batches[/]",
                    f"[#76e3d8]{'█' * filled}{'·' * (bar_width - filled)}[/] [#8ca8a5]{progress * 100:5.1f}%[/]",
                    "",
                    f"[#8ca8a5]LIVE LOSS[/] [#ebf7f3]{live_loss:.4f}[/]" if live_loss is not None else "[#8ca8a5]LIVE LOSS[/] [#ebf7f3]--[/]",
                ]
            )
        )

        def metric_text(name: str, *, fmt: str) -> str:
            value = snapshot.live_metrics.get(name)
            return format(value, fmt) if value is not None else "--"

        health_lines = [
            f"[#8ca8a5]RECON[/] [#b8dd49 bold]{metric_text('reconstruction_loss', fmt='.4f')}[/]",
            f"[#8ca8a5]BOOK [/][#ff6b63 bold]{metric_text('codebook_loss', fmt='.4f')}[/]",
            f"[#8ca8a5]DEAD [/][#f1c76d bold]{metric_text('dead_code_ratio', fmt='.3f')}[/]",
            f"[#8ca8a5]COLL [/][#f1c76d bold]{metric_text('collision_rate', fmt='.3f')}[/]",
        ]
        active_codes = snapshot.live_metrics.get("active_codes")
        codebook_size = snapshot.live_metrics.get("codebook_size")
        if active_codes is not None and codebook_size is not None:
            health_lines.append(f"[#8ca8a5]CODES[/][#ebf7f3 bold]{int(active_codes)}/{int(codebook_size)}[/]")
        ppl = snapshot.live_metrics.get("codebook_perplexity")
        if ppl is not None:
            health_lines.append(f"[#8ca8a5]PPL  [/][#76e3d8 bold]{ppl:.2f}[/]")
        self.query_one("#health-body", Static).update("\n".join(health_lines))

        recent = self.query_one("#recent-table", DataTable)
        recent.clear()
        for row in snapshot.recent_rows:
            recent.add_row(
                row.state,
                row.marker,
                row.epoch_label,
                row.train_loss,
                row.valid_loss,
                row.recon,
                row.book,
                row.dead,
                row.coll,
                row.codes,
            )

        best = self.query_one("#best-table", DataTable)
        best.clear()
        for metric_name in sorted(snapshot.best_rows):
            row = snapshot.best_rows[metric_name]
            best.add_row(row.metric, row.direction, row.epoch_label, row.train_value, row.valid_value)

        if snapshot.finished and snapshot.finished_at is not None and (time.monotonic() - snapshot.finished_at) >= self.exit_delay:
            self.exit()


class TextualTrainerDisplay(TrainerDisplay):
    """Trainer display backend that renders a full-screen Textual dashboard."""

    def __init__(
        self,
        config: TrainerDisplayConfig | None = None,
        *,
        refresh_hz: float = 6.0,
        exit_delay: float = 1.0,
        recent_limit: int = 24,
    ) -> None:
        super().__init__(config)
        self.refresh_hz = refresh_hz
        self.exit_delay = exit_delay
        self.controller = DashboardStateController(recent_limit=recent_limit)
        self._fallback = TrainerDisplay(config)
        self._process: subprocess.Popen[str] | None = None
        self._state_dir: tempfile.TemporaryDirectory[str] | None = None
        self._state_file: Path | None = None
        self._use_fallback_only = not sys.stdout.isatty()

    def configure_metric_visibility(self, visibility: dict[str, bool] | None) -> None:
        super().configure_metric_visibility(visibility)
        self._fallback.configure_metric_visibility(visibility)
        self.controller.set_metric_visibility(self._metric_visibility)

    def _ensure_app_started(self) -> None:
        if self._use_fallback_only or self._process is not None:
            return
        if self._state_dir is None:
            self._state_dir = tempfile.TemporaryDirectory(prefix="autoencoders-textual-")
            self._state_file = Path(self._state_dir.name) / "dashboard-state.json"
        assert self._state_file is not None
        self._publish_snapshot()
        command = [
            sys.executable,
            "-m",
            "autoencoders.training.textual_dashboard",
            "--state-file",
            str(self._state_file),
            "--refresh-hz",
            str(self.refresh_hz),
            "--exit-delay",
            str(self.exit_delay),
        ]
        self._process = subprocess.Popen(command)
        time.sleep(0.15)

    def _publish_snapshot(self) -> None:
        if self._use_fallback_only or self._state_file is None:
            return
        write_dashboard_state(self._state_file, self.controller.snapshot())

    def log_run_start(self, *, model_name: str, dataset_name: str, device: str, epoch_budget: str) -> None:
        if self._use_fallback_only:
            self._fallback.log_run_start(
                model_name=model_name,
                dataset_name=dataset_name,
                device=device,
                epoch_budget=epoch_budget,
            )
            return
        self.controller.set_run_meta(
            model_name=model_name,
            dataset_name=dataset_name,
            device=device,
            epoch_budget=epoch_budget,
        )
        self._ensure_app_started()
        self._publish_snapshot()

    def log_batch_progress(
        self,
        *,
        epoch_label: str,
        phase: str,
        batch_index: int,
        total_batches: int,
        metrics: dict[str, float],
    ) -> None:
        if self._use_fallback_only:
            self._fallback.log_batch_progress(
                epoch_label=epoch_label,
                phase=phase,
                batch_index=batch_index,
                total_batches=total_batches,
                metrics=metrics,
            )
            return
        self.controller.update_progress(
            epoch_label=epoch_label,
            phase=phase,
            batch_index=batch_index,
            total_batches=total_batches,
            metrics=metrics,
        )
        self._publish_snapshot()

    def _pair_text(self, epoch_metrics: dict[str, float | int], metric_name: str, *, fmt: str) -> str:
        train_key = f"train_{metric_name}"
        valid_key = f"validation_{metric_name}"
        if train_key not in epoch_metrics and valid_key not in epoch_metrics:
            return "--"
        if train_key in epoch_metrics and valid_key in epoch_metrics:
            return f"{format(float(epoch_metrics[train_key]), fmt)}/{format(float(epoch_metrics[valid_key]), fmt)}"
        value = epoch_metrics.get(valid_key, epoch_metrics.get(train_key))
        return format(float(value), fmt) if value is not None else "--"

    def _scalar_text(self, epoch_metrics: dict[str, float | int], metric_name: str, *, fmt: str) -> str:
        value = epoch_metrics.get(f"validation_{metric_name}")
        return format(float(value), fmt) if value is not None else "--"

    def _train_scalar_text(self, epoch_metrics: dict[str, float | int], metric_name: str, *, fmt: str) -> str:
        value = epoch_metrics.get(f"train_{metric_name}")
        return format(float(value), fmt) if value is not None else "--"

    def _codes_pair_text(self, epoch_metrics: dict[str, float | int]) -> str:
        active_codes = epoch_metrics.get("validation_active_codes")
        codebook_size = epoch_metrics.get("validation_codebook_size")
        if active_codes is None or codebook_size is None:
            return "--"
        return f"{int(active_codes)}/{int(codebook_size)}"

    def _build_recent_row(self, *, state: str, marker: str, epoch_label: str, epoch_metrics: dict[str, float | int]) -> DashboardRecentRow:
        return DashboardRecentRow(
            state=state,
            marker=self._format_best_metric_tag(marker),
            epoch_label=epoch_label,
            train_loss=self._train_scalar_text(epoch_metrics, "loss", fmt=".4f"),
            valid_loss=self._scalar_text(epoch_metrics, "loss", fmt=".4f"),
            recon=self._pair_text(epoch_metrics, "reconstruction_loss", fmt=".4f"),
            book=self._pair_text(epoch_metrics, "codebook_loss", fmt=".4f"),
            dead=self._pair_text(epoch_metrics, "dead_code_ratio", fmt=".3f"),
            coll=self._pair_text(epoch_metrics, "collision_rate", fmt=".3f"),
            codes=self._codes_pair_text(epoch_metrics),
        )

    def _best_row_for_metric(self, *, metric_name: str, epoch_label: str, epoch_metrics: dict[str, float | int]) -> DashboardBestRow:
        metric_key = None
        value_format = ".4f"
        for raw_name, short_name, _, fmt in SCALAR_METRIC_SPECS:
            if short_name == metric_name:
                metric_key = raw_name
                value_format = fmt
                break
        if metric_name == "usage":
            direction = "max"
        elif metric_name == "ppl":
            direction = "max"
        else:
            direction = "min"

        if metric_name == "codes":
            return DashboardBestRow(metric="usage", direction="max", epoch_label=epoch_label, train_value="--", valid_value="--")
        if metric_name == "usage":
            train_value = self._train_scalar_text(epoch_metrics, "codebook_usage_ratio", fmt=".3f")
            valid_value = self._scalar_text(epoch_metrics, "codebook_usage_ratio", fmt=".3f")
            return DashboardBestRow(metric="usage", direction=direction, epoch_label=epoch_label, train_value=train_value, valid_value=valid_value)
        if metric_name == "ppl":
            train_value = self._train_scalar_text(epoch_metrics, "codebook_perplexity", fmt=".2f")
            valid_value = self._scalar_text(epoch_metrics, "codebook_perplexity", fmt=".2f")
            return DashboardBestRow(metric="ppl", direction=direction, epoch_label=epoch_label, train_value=train_value, valid_value=valid_value)
        assert metric_key is not None
        return DashboardBestRow(
            metric=metric_name,
            direction=direction,
            epoch_label=epoch_label,
            train_value=self._train_scalar_text(epoch_metrics, metric_key, fmt=value_format),
            valid_value=self._scalar_text(epoch_metrics, metric_key, fmt=value_format),
        )

    def log_epoch_summary(self, *, epoch_label: str, epoch_metrics: dict[str, float | int], persist: bool) -> None:
        if self._use_fallback_only:
            self._fallback.log_epoch_summary(epoch_label=epoch_label, epoch_metrics=epoch_metrics, persist=persist)
            return
        self.controller.record_epoch_row(
            row=self._build_recent_row(state="EVAL", marker="eval", epoch_label=epoch_label, epoch_metrics=epoch_metrics),
        )
        self._publish_snapshot()

    def log_best_epoch(
        self,
        *,
        epoch_label: str,
        epoch_metrics: dict[str, float | int],
        metric_name: str = "loss",
        improved_metrics: list[str] | None = None,
    ) -> None:
        if self._use_fallback_only:
            self._fallback.log_best_epoch(
                epoch_label=epoch_label,
                epoch_metrics=epoch_metrics,
                metric_name=metric_name,
                improved_metrics=improved_metrics,
            )
            return
        resolved_metrics = list(improved_metrics or [metric_name])
        best_rows = {name: self._best_row_for_metric(metric_name=name, epoch_label=epoch_label, epoch_metrics=epoch_metrics) for name in resolved_metrics if name != "codes"}
        self.controller.record_epoch_row(
            row=self._build_recent_row(state="BEST", marker=metric_name, epoch_label=epoch_label, epoch_metrics=epoch_metrics),
            best_rows=best_rows,
        )
        self._publish_snapshot()

    def log_run_end(
        self,
        *,
        test_metrics: dict[str, float],
        output_dir: Path,
        metrics_path: Path,
        stopped_early: bool,
        best_epoch: int | None,
        current_epoch: int,
        best_output_dirs: dict[str, Path],
    ) -> None:
        if self._use_fallback_only:
            self._fallback.log_run_end(
                test_metrics=test_metrics,
                output_dir=output_dir,
                metrics_path=metrics_path,
                stopped_early=stopped_early,
                best_epoch=best_epoch,
                current_epoch=current_epoch,
                best_output_dirs=best_output_dirs,
            )
            return
        self.controller.mark_finished(
            final_summary={
                "test_loss": f"{test_metrics.get('loss', 0.0):.4f}",
                "output_dir": str(output_dir),
            }
        )
        self._publish_snapshot()
        if self._process is not None:
            try:
                self._process.wait(timeout=max(self.exit_delay + 1.0, 2.0))
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=1.0)
            self._process = None
        if self._state_dir is not None:
            self._state_dir.cleanup()
            self._state_dir = None
            self._state_file = None
        self._fallback.log_run_end(
            test_metrics=test_metrics,
            output_dir=output_dir,
            metrics_path=metrics_path,
            stopped_early=stopped_early,
            best_epoch=best_epoch,
            current_epoch=current_epoch,
            best_output_dirs=best_output_dirs,
        )

    def log_advice(self, advice: list[str]) -> None:
        self._fallback.log_advice(advice)

    def write_live_line(self, text: str) -> None:
        if self._use_fallback_only:
            self._fallback.write_live_line(text)

    def clear_live_line(self) -> None:
        if self._use_fallback_only:
            self._fallback.clear_live_line()


def run_textual_training_dashboard() -> None:
    """Run the full-screen Textual dashboard demo."""

    TrainingDashboardApp().run()


def run_textual_dashboard_from_state_file(
    state_file: str | os.PathLike[str],
    *,
    refresh_hz: float = 6.0,
    exit_delay: float = 1.0,
) -> None:
    """Run the live dashboard by polling snapshots from a state file."""

    state_path = Path(state_file)
    LiveTrainingDashboardApp(
        lambda: read_dashboard_state(state_path),
        refresh_hz=refresh_hz,
        exit_delay=exit_delay,
    ).run()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the autoencoders Textual dashboard.")
    parser.add_argument("--state-file", type=str, default=None, help="JSON snapshot file produced by the trainer.")
    parser.add_argument("--refresh-hz", type=float, default=6.0, help="Refresh rate for state polling.")
    parser.add_argument("--exit-delay", type=float, default=1.0, help="Delay before the dashboard exits after training ends.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.state_file:
        run_textual_dashboard_from_state_file(
            args.state_file,
            refresh_hz=args.refresh_hz,
            exit_delay=args.exit_delay,
        )
        return
    run_textual_training_dashboard()


if __name__ == "__main__":
    main()
