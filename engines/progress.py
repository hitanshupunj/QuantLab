"""Reusable Streamlit progress bar, step log, and ETA tracker."""

import time
from typing import Callable, List, Optional


def _format_seconds(secs: float) -> str:
    if secs < 60:
        return f"{secs:.1f}s"
    mins = int(secs // 60)
    rem = secs % 60
    return f"{mins}m {rem:.0f}s"


class StreamlitProgressTracker:
    """Renders a live progress bar, current step, elapsed time, and ETA in Streamlit."""

    def __init__(self, title: str = "Running task...") -> None:
        import streamlit as st

        self._st = st
        self._start = time.perf_counter()
        self._steps: List[str] = []
        self._status = st.status(title, expanded=True)
        with self._status:
            self._bar = st.progress(0.0, text="Initializing...")
            self._eta_text = st.caption("Elapsed: 0.0s | Estimating remaining time...")
            self._log_box = st.empty()

    def update(self, progress: float, message: str) -> None:
        pct = max(0.0, min(1.0, float(progress)))
        elapsed = time.perf_counter() - self._start

        if pct >= 1.0:
            eta_str = "Complete"
        elif pct >= 0.03:
            total_est = elapsed / pct
            rem = max(0.0, total_est - elapsed)
            eta_str = f"Est. remaining: ~{_format_seconds(rem)}"
        else:
            eta_str = "Estimating remaining time..."

        pct_int = int(round(pct * 100))
        self._bar.progress(pct, text=f"{pct_int}% — {message}")
        self._eta_text.caption(f"Elapsed: {_format_seconds(elapsed)} | {eta_str}")

        if not self._steps or self._steps[-1] != message:
            self._steps.append(message)
            self._log_box.markdown("\n".join(f"- {s}" for s in self._steps[-8:]))

    def complete(self, summary: str = "Done!") -> None:
        self.update(1.0, summary)
        self._status.update(label=summary, state="complete", expanded=False)

    def fail(self, error_msg: str) -> None:
        elapsed = time.perf_counter() - self._start
        self._eta_text.caption(f"Failed after {_format_seconds(elapsed)}")
        self._status.update(label=f"Failed: {error_msg}", state="error", expanded=True)


ProgressCallback = Optional[Callable[[float, str], None]]


def emit_progress(cb: ProgressCallback, progress: float, message: str) -> None:
    """Safely invoke a progress callback if provided."""
    if cb is not None:
        cb(progress, message)
