"""ROADWISE Real-Time & Replay Bird's-Eye Visualization Application (P4.4).

Consumes ``roadwise.shadow_frame.v1`` (shadow_frames.jsonl) alongside
shadow_steps.csv and delayed_eval.csv. Supports live Webots+SUMO tailing,
experiment replay with pause/seek/speed controls, per-vehicle inspection,
and headless PNG snapshot export.
"""

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
import time
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.data_loader import (
    DEFAULT_EXPERIMENTS_DIR,
    ShadowExperimentLoader,
    discover_experiments,
)
from visualization.renderer import (
    BirdseyeRenderer,
    RenderConfig,
    ViewportTransform,
    render_dashboard_snapshot,
)


class RoadwiseVisualizerApp:
    """Tkinter desktop visualization with Live Tail, Replay, and Vehicle Inspector."""

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
        live_mode: bool = False,
        playback_speed: float = 1.0,
        start_step: int = 0,
    ) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        from PIL import ImageTk

        self.tk = tk
        self.ttk = ttk
        self.ImageTk = ImageTk
        self.filedialog = filedialog
        self.messagebox = messagebox

        self.experiments_dir = Path(experiments_dir)
        self.live_mode = bool(live_mode)
        self.playing = not bool(live_mode)
        self.playback_speed = float(playback_speed)
        self.current_idx = max(0, int(start_step))
        self.selected_track_id: Optional[int] = None
        self.last_viewport: Optional[ViewportTransform] = None
        self.cfg = RenderConfig(width=1020, height=640)
        self.renderer = BirdseyeRenderer()
        self.loader: Optional[ShadowExperimentLoader] = None

        self._last_play_tick = time.perf_counter()
        self._accum_step_s = 0.0
        self._last_render_ms = 0.0
        self._photo_ref = None
        self._slider_updating = False

        self.root = tk.Tk()
        self.root.title("ROADWISE — Mixed-Traffic Prediction & Safety Visualizer (Shadow Mode)")
        self.root.configure(bg="#0F172A")
        self.root.geometry("1460x820")

        self._build_ui()
        self._refresh_experiments(select_dir=log_dir)
        self._schedule_tick()

    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk

        # --- Top Controls ---
        top = tk.Frame(self.root, bg="#1E293B", padx=8, pady=6)
        top.pack(fill=tk.X)

        tk.Label(top, text="Experiment:", bg="#1E293B", fg="#E2E8F0").pack(side=tk.LEFT)
        self.exp_var = tk.StringVar()
        self.exp_combo = ttk.Combobox(top, textvariable=self.exp_var, width=24, state="readonly")
        self.exp_combo.pack(side=tk.LEFT, padx=(4, 4))
        self.exp_combo.bind("<<ComboboxSelected>>", self._on_select_experiment)

        ttk.Button(top, text="Refresh", command=lambda: self._refresh_experiments()).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Open Dir...", command=self._browse_dir).pack(side=tk.LEFT, padx=2)

        self.live_var = tk.BooleanVar(value=self.live_mode)
        ttk.Checkbutton(top, text="Live Tail", variable=self.live_var, command=self._on_toggle_live).pack(
            side=tk.LEFT, padx=(8, 4)
        )

        self.play_btn = ttk.Button(top, text="Pause" if self.playing else "Play", command=self._toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="|<", width=3, command=lambda: self._step_delta(-1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(top, text=">|", width=3, command=lambda: self._step_delta(1)).pack(side=tk.LEFT, padx=1)

        tk.Label(top, text="Speed:", bg="#1E293B", fg="#E2E8F0").pack(side=tk.LEFT, padx=(8, 2))
        self.speed_var = tk.StringVar(value=f"{self.playback_speed:g}x")
        speed_cb = ttk.Combobox(
            top, textvariable=self.speed_var, values=["0.25x", "0.5x", "1x", "2x", "5x"], width=5, state="readonly"
        )
        speed_cb.pack(side=tk.LEFT, padx=2)
        speed_cb.bind("<<ComboboxSelected>>", self._on_speed_change)

        tk.Label(top, text="Span(m):", bg="#1E293B", fg="#E2E8F0").pack(side=tk.LEFT, padx=(8, 2))
        self.span_var = tk.StringVar(value="140")
        span_cb = ttk.Combobox(top, textvariable=self.span_var, values=["70", "100", "140", "180"], width=4, state="readonly")
        span_cb.pack(side=tk.LEFT, padx=2)
        span_cb.bind("<<ComboboxSelected>>", self._on_layer_change)

        self.follow_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Follow Ego", variable=self.follow_var, command=self._on_layer_change).pack(
            side=tk.LEFT, padx=6
        )

        ttk.Button(top, text="Save PNG", command=self._save_snapshot).pack(side=tk.RIGHT, padx=4)

        # --- Layer Toggles Bar ---
        layers = tk.Frame(self.root, bg="#0F172A", padx=8, pady=4)
        layers.pack(fill=tk.X)
        self.layer_vars: dict[str, Any] = {}
        layer_specs = [
            ("show_radar_detections", "Radar Dets", True),
            ("show_radar_fov", "Radar FOV", True),
            ("show_trails", "Trails", True),
            ("show_cv", "CV Pred", True),
            ("show_lstm", "LSTM Pred", True),
            ("show_adaptive", "Adaptive Pred", True),
            ("show_hypotheses", "5 Hypotheses", True),
            ("show_all_hypotheses", "All Hyps", False),
            ("show_sumo_gt", "SUMO Eval GT", True),
            ("show_risk_halos", "Risk Halos", True),
        ]
        for attr, label, default in layer_specs:
            var = tk.BooleanVar(value=default)
            self.layer_vars[attr] = var
            ttk.Checkbutton(layers, text=label, variable=var, command=self._on_layer_change).pack(side=tk.LEFT, padx=4)

        # Seek Slider Bar
        seek_bar = tk.Frame(self.root, bg="#0F172A", padx=8, pady=2)
        seek_bar.pack(fill=tk.X)
        self.seek_lbl = tk.Label(seek_bar, text="Step 0/0", bg="#0F172A", fg="#CBD5E1", width=16, anchor="w")
        self.seek_lbl.pack(side=tk.LEFT)
        self.seek_var = tk.IntVar(value=0)
        self.seek_scale = tk.Scale(
            seek_bar,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            variable=self.seek_var,
            showvalue=False,
            bg="#0F172A",
            fg="#E2E8F0",
            troughcolor="#1E293B",
            highlightthickness=0,
            command=self._on_seek,
        )
        self.seek_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        # --- Main Body: Bird's-Eye Canvas + Side Panel ---
        body = tk.Frame(self.root, bg="#0F172A")
        body.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        self.canvas_label = tk.Label(body, bg="#0D1321", cursor="crosshair")
        self.canvas_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas_label.bind("<Button-1>", self._on_canvas_click)

        panel = tk.Frame(body, bg="#111827", width=400, padx=10, pady=8)
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        panel.pack_propagate(False)

        tk.Label(
            panel, text="RESEARCH MONITORING PANEL", bg="#111827", fg="#38BDF8", font=("Consolas", 11, "bold")
        ).pack(anchor="w")

        self.metrics_text = tk.Text(
            panel,
            height=24,
            bg="#0B1220",
            fg="#E2E8F0",
            font=("Consolas", 9),
            relief=tk.FLAT,
            padx=6,
            pady=6,
        )
        self.metrics_text.pack(fill=tk.X, pady=(6, 8))
        self.metrics_text.configure(state=tk.DISABLED)

        insp_hdr = tk.Frame(panel, bg="#111827")
        insp_hdr.pack(fill=tk.X)
        tk.Label(
            insp_hdr, text="VEHICLE INSPECTOR:", bg="#111827", fg="#FACC15", font=("Consolas", 10, "bold")
        ).pack(side=tk.LEFT)
        self.track_var = tk.StringVar(value="None")
        self.track_combo = ttk.Combobox(insp_hdr, textvariable=self.track_var, width=22, state="readonly")
        self.track_combo.pack(side=tk.RIGHT)
        self.track_combo.bind("<<ComboboxSelected>>", self._on_select_track)

        self.inspector_text = tk.Text(
            panel,
            height=15,
            bg="#0B1220",
            fg="#E2E8F0",
            font=("Consolas", 9),
            relief=tk.FLAT,
            padx=6,
            pady=6,
        )
        self.inspector_text.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.inspector_text.configure(state=tk.DISABLED)

    def _refresh_experiments(self, select_dir: Optional[Path] = None) -> None:
        exps = discover_experiments(self.experiments_dir)
        self._exp_map = {
            f"{e.name}{' (frames)' if e.has_frames else ' (csv only)'}": e.path for e in exps
        }
        names = list(self._exp_map.keys())
        self.exp_combo["values"] = names
        if select_dir is not None:
            resolved = Path(select_dir)
            label = f"{resolved.name}{' (frames)' if (resolved / 'shadow_frames.jsonl').is_file() else ' (csv only)'}"
            if label not in self._exp_map:
                self._exp_map[label] = resolved
                names.insert(0, label)
                self.exp_combo["values"] = names
            self.exp_var.set(label)
            self._load_experiment(resolved)
        elif names:
            frames_first = [n for n in names if "(frames)" in n]
            chosen = frames_first[0] if frames_first else names[0]
            self.exp_var.set(chosen)
            self._load_experiment(self._exp_map[chosen])

    def _load_experiment(self, path: Path) -> None:
        self.loader = ShadowExperimentLoader(path)
        self.loader.poll_new_data()
        if self.live_mode and self.loader.frames:
            self.current_idx = len(self.loader.frames) - 1
        else:
            self.current_idx = min(self.current_idx, max(0, len(self.loader.frames) - 1))
        self._update_seek_bounds()
        self._render_current()

    def _browse_dir(self) -> None:
        chosen = self.filedialog.askdirectory(initialdir=str(self.experiments_dir))
        if chosen:
            self._refresh_experiments(select_dir=Path(chosen))

    def _on_select_experiment(self, _evt=None) -> None:
        key = self.exp_var.get()
        if key in self._exp_map:
            self.current_idx = 0
            self.selected_track_id = None
            self._load_experiment(self._exp_map[key])

    def _on_toggle_live(self) -> None:
        self.live_mode = bool(self.live_var.get())
        if self.live_mode:
            self.playing = False
            self.play_btn.configure(text="Play")
            if self.loader and self.loader.frames:
                self.current_idx = len(self.loader.frames) - 1
        self._render_current()

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self.live_mode = False
            self.live_var.set(False)
            self._last_play_tick = time.perf_counter()
        self.play_btn.configure(text="Pause" if self.playing else "Play")

    def _step_delta(self, delta: int) -> None:
        if not self.loader or not self.loader.frames:
            return
        self.playing = False
        self.live_mode = False
        self.live_var.set(False)
        self.play_btn.configure(text="Play")
        self.current_idx = max(0, min(len(self.loader.frames) - 1, self.current_idx + delta))
        self._render_current()

    def _on_speed_change(self, _evt=None) -> None:
        raw = self.speed_var.get().rstrip("x")
        try:
            self.playback_speed = float(raw)
        except ValueError:
            self.playback_speed = 1.0

    def _on_layer_change(self, _evt=None) -> None:
        for attr, var in self.layer_vars.items():
            setattr(self.cfg, attr, bool(var.get()))
        self.cfg.follow_ego = bool(self.follow_var.get())
        try:
            self.cfg.view_span_x_m = float(self.span_var.get())
        except ValueError:
            pass
        self._render_current()

    def _on_seek(self, val: str) -> None:
        if self._slider_updating or not self.loader or not self.loader.frames:
            return
        self.live_mode = False
        self.live_var.set(False)
        self.current_idx = max(0, min(len(self.loader.frames) - 1, int(float(val))))
        self._render_current()

    def _on_select_track(self, _evt=None) -> None:
        sel = self.track_var.get()
        if sel == "None":
            self.selected_track_id = None
        else:
            try:
                self.selected_track_id = int(sel.split()[0].lstrip("R"))
            except ValueError:
                self.selected_track_id = None
        self._render_current()

    def _on_canvas_click(self, event) -> None:
        if not self.loader or not self.last_viewport:
            return
        frame = self.loader.get_frame(self.current_idx)
        if not frame:
            return
        # Convert label widget click coords (centered image inside canvas_label)
        lbl_w = self.canvas_label.winfo_width()
        lbl_h = self.canvas_label.winfo_height()
        img_w = self.last_viewport.width
        img_h = self.last_viewport.height
        px = event.x - max(0, (lbl_w - img_w) // 2)
        py = event.y - max(0, (lbl_h - img_h) // 2)
        wx, wy = self.last_viewport.px_to_world(px, py)
        best_tid = None
        best_d = 6.0
        for tr in frame.get("tracks") or ():
            d = math.hypot(float(tr["x"]) - wx, float(tr["y"]) - wy)
            if d < best_d:
                best_d = d
                best_tid = int(tr["track_id"])
        self.selected_track_id = best_tid
        self._render_current()

    def _save_snapshot(self) -> None:
        if not self.loader:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.loader.log_dir / f"viz_step_{self.current_idx}_{stamp}.png"
        img = render_dashboard_snapshot(
            self.loader, self.current_idx, self.cfg, selected_track_id=self.selected_track_id
        )
        img.save(out_path)
        self.messagebox.showinfo("Snapshot Saved", f"Saved dashboard PNG:\n{out_path}")

    def _update_seek_bounds(self) -> None:
        n = len(self.loader.frames) if self.loader else 0
        self._slider_updating = True
        self.seek_scale.configure(to=max(0, n - 1))
        self.seek_var.set(self.current_idx)
        self.seek_lbl.configure(text=f"Step {self.current_idx + 1 if n else 0}/{n}")
        self._slider_updating = False

    def _render_current(self) -> None:
        t0 = time.perf_counter()
        w = max(640, self.canvas_label.winfo_width() or 1020)
        h = max(480, self.canvas_label.winfo_height() or 640)
        self.cfg.width = w
        self.cfg.height = h

        frame = self.loader.get_frame(self.current_idx) if self.loader else None
        trails = self.loader.get_trails_at_frame(self.current_idx) if self.loader else None
        fut = (
            self.loader.get_future_observed_trajectory(self.current_idx, self.selected_track_id)
            if (self.loader and self.selected_track_id is not None)
            else None
        )
        img, vp = self.renderer.render_frame(
            frame, self.cfg, trails=trails, selected_track_id=self.selected_track_id, future_observed=fut
        )
        self.last_viewport = vp
        self._photo_ref = self.ImageTk.PhotoImage(img)
        self.canvas_label.configure(image=self._photo_ref)
        self._last_render_ms = (time.perf_counter() - t0) * 1000.0
        self._update_seek_bounds()
        self._update_panels(frame)

    def _update_panels(self, frame: Optional[dict]) -> None:
        tk = self.tk
        lines: list[str] = []
        if frame is None or self.loader is None:
            lines.append("No shadow_frames.jsonl loaded.")
            lines.append("Select an experiment or start Webots+SUMO.")
        else:
            counts = frame.get("pipeline_counts") or {}
            lat = frame.get("latency_ms") or {}
            ego = frame.get("ego") or {}
            planner = frame.get("planner") or {}
            sup = frame.get("supervisor") or {}
            tracks = frame.get("tracks") or []
            coasting_n = sum(1 for t in tracks if t.get("coasting"))
            exp_risk = 1.0
            max_worst = 0.0
            min_fp = None
            for t in tracks:
                rk = t.get("risk") or {}
                exp_risk *= 1.0 - max(0.0, min(1.0, float(rk.get("expected_risk", 0.0))))
                max_worst = max(max_worst, float(rk.get("worst_case_risk", 0.0)))
                fp = rk.get("min_footprint_clearance_m")
                if fp is not None:
                    min_fp = float(fp) if min_fp is None else min(min_fp, float(fp))
            exp_risk = (1.0 - exp_risk) if tracks else 0.0
            eval_stats = self.loader.get_delayed_eval_metrics(up_to_time_s=frame.get("sim_time_s"))
            eff_fps = 1000.0 / max(1.0, self._last_render_ms)

            lines.extend([
                f"Mode      : {'LIVE TAIL' if self.live_mode else 'REPLAY'} | Exp: {self.loader.log_dir.name}",
                f"Sim Step  : {frame.get('sim_step')} | Sim Time: {frame.get('sim_time_s', 0):.2f} s",
                f"Ego State : ({ego.get('x', 0):.1f}, {ego.get('y', 0):.2f})m | {ego.get('speed_mps', 0):.2f} m/s",
                f"Detections: {counts.get('detections', 0)} | Active Tracks: {counts.get('active_tracks', 0)}",
                f"Pred/Immat: {counts.get('predicted_tracks', 0)} mature / {counts.get('immature_tracks', 0)} immature",
                f"Coast/Rej : {coasting_n} coast / {counts.get('rejected_tracks', 0)} rejected / {counts.get('invalid_tracks', 0)} inv",
                f"Pred Lat  : {lat.get('prediction', 0):.2f} ms | Total Shadow: {lat.get('total', 0):.2f} ms",
                f"Viz Perf  : {self._last_render_ms:.1f} ms/frame (max ~{eff_fps:.0f} FPS)",
                "-" * 44,
                f"Risk (Exp/Worst): {exp_risk:.3f} / {max_worst:.3f}",
                f"Min FP Clearance: {f'{min_fp:.2f} m' if min_fp is not None else 'Unavailable (no tracks)'}",
                f"Planner Action  : {planner.get('proposed_action', 'none')}",
                f"Supervisor      : {sup.get('approved_action', 'none')} | Int={sup.get('intervention')} (Cum={self.loader.cum_interventions[self.current_idx]})",
                "-" * 44,
            ])
            if eval_stats.get("available"):
                lines.extend([
                    f"Delayed Eval (n={eval_stats['count']}, Adapt<CV={eval_stats['adaptive_beats_cv_wins']}):",
                    f"  CV   ADE/FDE: {eval_stats['cv_ade_m']} / {eval_stats['cv_fde_m']} m",
                    f"  LSTM ADE/FDE: {eval_stats['lstm_ade_m']} / {eval_stats['lstm_fde_m']} m",
                    f"  Adpt ADE/FDE: {eval_stats['adaptive_ade_m']} / {eval_stats['adaptive_fde_m']} m",
                ])
            else:
                lines.append("Delayed Eval: Unavailable (0 completed to current t)")

            # Populate track dropdown
            opts = ["None"] + [
                f"R{t['track_id']} [{t.get('vehicle_class', '?')}] SUMO:{t.get('eval_sumo_id') or '--'}"
                for t in tracks
            ]
            self.track_combo["values"] = opts
            if self.selected_track_id is not None:
                cur_match = [o for o in opts if o.startswith(f"R{self.selected_track_id} ")]
                self.track_var.set(cur_match[0] if cur_match else "None")
            else:
                self.track_var.set("None")

        self.metrics_text.configure(state=tk.NORMAL)
        self.metrics_text.delete("1.0", tk.END)
        self.metrics_text.insert("1.0", "\n".join(lines))
        self.metrics_text.configure(state=tk.DISABLED)

        # Inspector details
        ilines: list[str] = []
        if frame and self.loader and self.selected_track_id is not None:
            sel = next(
                (t for t in (frame.get("tracks") or ()) if int(t.get("track_id", -1)) == self.selected_track_id),
                None,
            )
            if sel is None:
                ilines.append(f"Track R{self.selected_track_id} is not active at step {frame.get('sim_step')}.")
            else:
                spd = math.hypot(float(sel.get("vx", 0)), float(sel.get("vy", 0)))
                trajs = sel.get("trajectories") or {}
                rk = sel.get("risk") or {}
                ilines.extend([
                    f"Track ID   : R{sel['track_id']} (Hits={sel.get('hits')}, Age={sel.get('age_s')}s)",
                    f"SUMO EvalID: {sel.get('eval_sumo_id') or 'None (unmatched/radar-only)'}",
                    f"Class/Dims : {sel.get('vehicle_class')} ({sel.get('length')}m x {sel.get('width')}m)",
                    f"Pose/Speed : ({sel.get('x'):.2f}, {sel.get('y'):.2f})m | {spd:.2f} m/s",
                    f"Conf/Coast : {sel.get('confidence'):.3f} | coasting={sel.get('coasting')} | unc={sel.get('position_uncertainty_m'):.2f}m",
                    f"Pred Mode  : {trajs.get('behavior')} (w_LSTM={trajs.get('lstm_weight')}, w_CV={trajs.get('baseline_weight')})",
                    f"Risk/Clr   : exp={rk.get('expected_risk')} worst={rk.get('worst_case_risk')} clr={rk.get('min_footprint_clearance_m')}m",
                ])
                rep = self.loader.compute_track_replay_errors(self.current_idx, self.selected_track_id)
                if rep.get("status") == "evaluated":
                    cv_e, ls_e, ad_e = rep.get("cv"), rep.get("lstm"), rep.get("adaptive")
                    ilines.extend([
                        f"Subsequent Observed Comparison ({rep['matched_steps']} steps):",
                        f"  CV      ADE/FDE: {cv_e['ade_m']} / {cv_e['fde_m']} m" if cv_e else "  CV: N/A",
                        f"  RawLSTM ADE/FDE: {ls_e['ade_m']} / {ls_e['fde_m']} m" if ls_e else "  RawLSTM: Unavailable (immature)",
                        f"  Adaptive ADE/FDE: {ad_e['ade_m']} / {ad_e['fde_m']} m" if ad_e else "  Adaptive: Unavailable (immature)",
                    ])
                else:
                    ilines.append("Replay Comparison: Pending/Unavailable (no subsequent frames)")
        else:
            ilines.append("Click any vehicle in the bird's-eye view")
            ilines.append("or pick one above to inspect trajectories")
            ilines.append("and compare vs subsequent observed motion.")

        self.inspector_text.configure(state=tk.NORMAL)
        self.inspector_text.delete("1.0", tk.END)
        self.inspector_text.insert("1.0", "\n".join(ilines))
        self.inspector_text.configure(state=tk.DISABLED)

    def _schedule_tick(self) -> None:
        now = time.perf_counter()
        dt = now - self._last_play_tick
        self._last_play_tick = now

        if self.live_mode:
            # Auto-switch if a newer shadow_* directory with frames appeared while Webots starts
            newest = [e for e in discover_experiments(self.experiments_dir) if e.has_frames]
            if newest:
                if self.loader is None or (newest[0].path != self.loader.log_dir and newest[0].name > self.loader.log_dir.name):
                    self._refresh_experiments(select_dir=newest[0].path)
            if self.loader:
                added = self.loader.poll_new_data()
                if added > 0:
                    self.current_idx = len(self.loader.frames) - 1
                    self._render_current()
        elif self.playing and self.loader and self.loader.frames:
            self._accum_step_s += dt * self.playback_speed
            if self._accum_step_s >= 0.1:
                step_adv = int(self._accum_step_s / 0.1)
                self._accum_step_s -= step_adv * 0.1
                nxt = self.current_idx + step_adv
                if nxt >= len(self.loader.frames):
                    nxt = 0
                self.current_idx = nxt
                self._render_current()

        self.root.after(40, self._schedule_tick)

    def run(self) -> None:
        self.root.mainloop()


def export_headless_screenshot(
    log_dir: Path,
    output_path: Path,
    step_idx: int = -1,
    selected_track_id: Optional[int] = None,
    view_span_x_m: float = 140.0,
    resolution: str = "default",
) -> Path:
    """Render a complete Bird's-Eye + Research Monitoring PNG offscreen without GUI."""
    loader = ShadowExperimentLoader(Path(log_dir))
    loader.poll_new_data()
    if not loader.frames:
        raise RuntimeError(f"No frames found in {log_dir / 'shadow_frames.jsonl'}")

    idx = (len(loader.frames) - 1) if step_idx < 0 else max(0, min(len(loader.frames) - 1, step_idx))
    if selected_track_id is None:
        frame = loader.get_frame(idx) or {}
        mature_tracks = [t for t in (frame.get("tracks") or ()) if t.get("mature")]
        chosen_list = mature_tracks or (frame.get("tracks") or ())
        if chosen_list:
            selected_track_id = int(chosen_list[0]["track_id"])

    if resolution == "1080p":
        cfg = RenderConfig(width=1540, height=1080, view_span_x_m=view_span_x_m)
    else:
        cfg = RenderConfig(width=1120, height=660, view_span_x_m=view_span_x_m)
    img = render_dashboard_snapshot(loader, idx, cfg, selected_track_id=selected_track_id)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="ROADWISE Bird's-Eye Visualization (P4.4)")
    parser.add_argument("--log-dir", type=Path, default=None, help="Experiment shadow_* folder")
    parser.add_argument("--live", action="store_true", help="Start in live-tail mode for running Webots+SUMO")
    parser.add_argument("--replay", action="store_true", help="Start in replay mode (default)")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay playback speed multiplier")
    parser.add_argument("--step", type=int, default=0, help="Initial frame index (or screenshot step, -1 for last)")
    parser.add_argument("--track-id", type=int, default=None, help="Optional initial track ID to inspect")
    parser.add_argument("--headless-screenshot", type=Path, default=None, help="Render PNG snapshot without opening GUI")
    parser.add_argument("--resolution", choices=("default", "1080p"), default="default", help="Canvas preset (1080p = 1920x1080)")
    args = parser.parse_args()

    log_dir = args.log_dir
    if log_dir is None:
        exps = [e for e in discover_experiments(DEFAULT_EXPERIMENTS_DIR) if e.has_frames]
        if exps:
            log_dir = exps[0].path

    if args.headless_screenshot is not None:
        if log_dir is None:
            print("No experiment with shadow_frames.jsonl found.", file=sys.stderr)
            return 1
        out = export_headless_screenshot(
            log_dir=log_dir,
            output_path=args.headless_screenshot,
            step_idx=args.step,
            selected_track_id=args.track_id,
            resolution=args.resolution,
        )
        print(f"Saved headless snapshot: {out}")
        return 0

    app = RoadwiseVisualizerApp(
        log_dir=log_dir,
        live_mode=bool(args.live),
        playback_speed=float(args.speed),
        start_step=max(0, int(args.step)),
    )
    if args.track_id is not None:
        app.selected_track_id = int(args.track_id)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
