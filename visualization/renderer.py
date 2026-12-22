"""Lightweight Pillow-based bird's-eye renderer and research dashboard snapshotter."""

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

from safety.geometry import obb_corners


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["consolab.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["consola.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class RenderConfig:
    width: int = 1120
    height: int = 660
    view_span_x_m: float = 140.0
    follow_ego: bool = True
    center_x_m: float = -160.0
    center_y_m: float = 2.0
    show_radar_detections: bool = True
    show_radar_fov: bool = True
    show_trails: bool = True
    show_cv: bool = True
    show_lstm: bool = True
    show_adaptive: bool = True
    show_hypotheses: bool = True
    show_sumo_gt: bool = True
    show_risk_halos: bool = True
    show_all_hypotheses: bool = False
    show_uncertainty: bool = True


class ViewportTransform:
    """Bijective world (m, +X right, +Y up) <-> pixel (px, +x right, +y down) mapping."""

    def __init__(
        self,
        width: int,
        height: int,
        center_x: float,
        center_y: float,
        span_x_m: float,
    ) -> None:
        self.width = max(64, int(width))
        self.height = max(64, int(height))
        self.center_x = float(center_x)
        self.center_y = float(center_y)
        self.span_x_m = max(30.0, float(span_x_m))
        self.px_per_m = self.width / self.span_x_m

    def world_to_px(self, wx: float, wy: float) -> tuple[float, float]:
        px = 0.5 * self.width + (float(wx) - self.center_x) * self.px_per_m
        py = 0.5 * self.height - (float(wy) - self.center_y) * self.px_per_m
        return (px, py)

    def px_to_world(self, px: float, py: float) -> tuple[float, float]:
        wx = self.center_x + (float(px) - 0.5 * self.width) / self.px_per_m
        wy = self.center_y - (float(py) - 0.5 * self.height) / self.px_per_m
        return (wx, wy)


class BirdseyeRenderer:
    """Renders ROADWISE shadow_frame.v1 telemetry onto a crisp RGBA bird's-eye image."""

    BG_COLOR = (13, 19, 33, 255)
    ROAD_COLOR = (30, 41, 59, 255)
    PED_ZONE_COLOR = (69, 39, 32, 255)
    MEDIAN_COLOR = (51, 65, 85, 255)
    GRID_COLOR = (38, 50, 72, 255)

    CLASS_COLORS = {
        "ego": (56, 189, 248, 255),
        "car": (96, 165, 250, 255),
        "motorcycle": (192, 132, 252, 255),
        "bus": (251, 146, 60, 255),
        "truck": (45, 212, 191, 255),
        "trailer": (20, 184, 166, 255),
        "unknown": (148, 163, 184, 255),
    }

    def __init__(self) -> None:
        self.font_sm = _load_font(11, bold=False)
        self.font_md = _load_font(13, bold=False)
        self.font_bd = _load_font(13, bold=True)
        self.font_lg = _load_font(15, bold=True)

    def make_viewport(self, frame: Optional[dict], cfg: RenderConfig) -> ViewportTransform:
        if frame is not None and cfg.follow_ego and frame.get("ego"):
            ego = frame["ego"]
            h = float(ego.get("heading_rad", math.pi))
            # Shift camera center 32 m ahead along ego's travel axis so forward FOV fills canvas.
            cx = float(ego.get("x", cfg.center_x_m)) + 32.0 * math.cos(h)
            cy = 2.0
        else:
            cx = cfg.center_x_m
            cy = cfg.center_y_m
        return ViewportTransform(cfg.width, cfg.height, cx, cy, cfg.view_span_x_m)

    @staticmethod
    def _draw_dashed_line(
        draw: ImageDraw.ImageDraw,
        p0: tuple[float, float],
        p1: tuple[float, float],
        fill: tuple[int, ...],
        width: int = 2,
        dash_px: float = 10.0,
        gap_px: float = 8.0,
    ) -> None:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        total = math.hypot(dx, dy)
        if total <= 1e-3:
            return
        ux, uy = dx / total, dy / total
        pos = 0.0
        stride = dash_px + gap_px
        while pos < total:
            a = pos
            b = min(total, pos + dash_px)
            draw.line(
                [(p0[0] + ux * a, p0[1] + uy * a), (p0[0] + ux * b, p0[1] + uy * b)],
                fill=fill,
                width=width,
            )
            pos += stride

    def _draw_polyline(
        self,
        draw: ImageDraw.ImageDraw,
        vp: ViewportTransform,
        pts: Sequence[Sequence[float]],
        fill: tuple[int, ...],
        width: int = 2,
        style: str = "solid",
    ) -> None:
        if not pts or len(pts) < 2:
            return
        px_pts = [vp.world_to_px(p[0], p[1]) for p in pts]
        if style == "solid":
            draw.line(px_pts, fill=fill, width=width)
        elif style == "dashed":
            for i in range(len(px_pts) - 1):
                self._draw_dashed_line(draw, px_pts[i], px_pts[i + 1], fill, width=width, dash_px=8, gap_px=6)
        elif style == "dotted":
            for px, py in px_pts[::2]:
                r = max(2, width)
                draw.ellipse((px - r, py - r, px + r, py + r), fill=fill)

    def _draw_obb(
        self,
        draw: ImageDraw.ImageDraw,
        vp: ViewportTransform,
        cx: float,
        cy: float,
        heading: float,
        length: float,
        width: float,
        fill: Optional[tuple[int, ...]],
        outline: tuple[int, ...],
        outline_width: int = 2,
        dashed_outline: bool = False,
    ) -> list[tuple[float, float]]:
        corners_w = obb_corners(cx, cy, heading, length, width)
        corners_px = [vp.world_to_px(x, y) for x, y in corners_w]
        if fill is not None:
            draw.polygon(corners_px, fill=fill)
        if dashed_outline:
            for i in range(4):
                self._draw_dashed_line(
                    draw,
                    corners_px[i],
                    corners_px[(i + 1) % 4],
                    outline,
                    width=outline_width,
                    dash_px=6,
                    gap_px=4,
                )
        else:
            draw.polygon(corners_px, outline=outline, width=outline_width)
        return corners_px

    def _draw_road_geometry(
        self,
        draw: ImageDraw.ImageDraw,
        vp: ViewportTransform,
        road_bounds: Optional[Sequence[float]],
    ) -> None:
        w = vp.width
        wx_left, wy_top = vp.px_to_world(0, 0)
        wx_right, wy_bot = vp.px_to_world(w, vp.height)

        # Opposing (-Y) and Ego (+Y) carriageways
        _, y_opp_top = vp.world_to_px(0, -1.25)
        _, y_opp_bot = vp.world_to_px(0, -12.5)
        draw.rectangle([0, y_opp_top, w, y_opp_bot], fill=self.ROAD_COLOR)

        y_min_b, y_max_b = (float(road_bounds[0]), float(road_bounds[1])) if road_bounds else (1.25, 12.5)
        _, y_ego_top = vp.world_to_px(0, y_max_b)
        _, y_ego_bot = vp.world_to_px(0, y_min_b)
        draw.rectangle([0, y_ego_top, w, y_ego_bot], fill=self.ROAD_COLOR)

        # Pedestrian exclusion lane (Y > 12.5)
        _, y_ped_top = vp.world_to_px(0, 16.5)
        draw.rectangle([0, y_ped_top, w, y_ego_top], fill=self.PED_ZONE_COLOR)
        draw.text((12, max(36, y_ped_top + 2)), "PEDESTRIAN LANE (NON-DRIVABLE Y > 12.5m)", fill=(252, 165, 165, 210), font=self.font_sm)

        # Median barrier [-1.25, 1.25]
        draw.rectangle([0, y_ego_bot, w, y_opp_top], fill=self.MEDIAN_COLOR)

        # Vertical world X grid lines every 25 m
        step_x = 25.0
        gx = math.floor(wx_left / step_x) * step_x
        while gx <= wx_right:
            px, _ = vp.world_to_px(gx, 0)
            draw.line([(px, 34), (px, vp.height)], fill=self.GRID_COLOR, width=1)
            draw.text((px + 3, vp.height - 18), f"X={gx:.0f}m", fill=(148, 163, 184, 210), font=self.font_sm)
            gx += step_x

        # Lane dividers + drivable road bounds
        for ly in (5.0, 8.75, -5.0, -8.75):
            _, py = vp.world_to_px(0, ly)
            self._draw_dashed_line(draw, (0, py), (w, py), (100, 116, 139, 170), width=1, dash_px=14, gap_px=12)

        for bound_y in (y_min_b, y_max_b):
            _, py = vp.world_to_px(0, bound_y)
            draw.line([(0, py), (w, py)], fill=(245, 158, 11, 220), width=2)

    def _draw_radar_fov(
        self,
        overlay: ImageDraw.ImageDraw,
        vp: ViewportTransform,
        ego: dict,
        max_range: float = 100.0,
        half_fov: float = 0.70,
    ) -> None:
        h = float(ego.get("heading_rad", math.pi))
        rx = float(ego["x"]) + 4.11 * math.cos(h)
        ry = float(ego["y"]) + 4.11 * math.sin(h)
        pts_world = [(rx, ry)]
        for k in range(25):
            ang = h - half_fov + (2.0 * half_fov) * (k / 24.0)
            pts_world.append((rx + max_range * math.cos(ang), ry + max_range * math.sin(ang)))
        pts_px = [vp.world_to_px(x, y) for x, y in pts_world]
        overlay.polygon(pts_px, fill=(20, 184, 166, 28), outline=(45, 212, 191, 140))

        # Subtle range arcs at 25, 50, 75, 100 m
        for rad in (25.0, 50.0, 75.0, 100.0):
            arc_pts = [
                vp.world_to_px(
                    rx + rad * math.cos(h - half_fov + (2.0 * half_fov) * (k / 20.0)),
                    ry + rad * math.sin(h - half_fov + (2.0 * half_fov) * (k / 20.0)),
                )
                for k in range(21)
            ]
            overlay.line(arc_pts, fill=(45, 212, 191, 80 if rad < 100 else 150), width=1)

    def render_frame(
        self,
        frame: Optional[dict],
        cfg: RenderConfig,
        trails: Optional[dict[int, list[tuple[float, float]]]] = None,
        selected_track_id: Optional[int] = None,
        future_observed: Optional[Sequence[Sequence[float]]] = None,
    ) -> tuple[Image.Image, ViewportTransform]:
        """Render bird's-eye image and return (PIL RGB image, ViewportTransform)."""
        vp = self.make_viewport(frame, cfg)
        base = Image.new("RGBA", (vp.width, vp.height), self.BG_COLOR)
        draw = ImageDraw.Draw(base, "RGBA")

        road_bounds = None
        if frame is not None and frame.get("ego"):
            road_bounds = frame["ego"].get("road_bounds")
        self._draw_road_geometry(draw, vp, road_bounds)

        if frame is None:
            draw.text((24, 60), "No shadow frame loaded. Select an experiment or run Webots + SUMO.", fill=(226, 232, 240, 255), font=self.font_lg)
            return base.convert("RGB"), vp

        ego = frame.get("ego")
        if not ego:
            draw.text((24, 60), f"Invalid ego state at step {frame.get('sim_step', '?')}", fill=(248, 113, 113, 255), font=self.font_lg)
            return base.convert("RGB"), vp

        overlay = Image.new("RGBA", (vp.width, vp.height), (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay, "RGBA")

        # 1. Radar FOV boundary
        if cfg.show_radar_fov:
            self._draw_radar_fov(ov_draw, vp, ego)

        # 2. Ego risk-clearance halo (+1.5m safe buffer)
        ego_x = float(ego["x"])
        ego_y = float(ego["y"])
        ego_h = float(ego.get("heading_rad", math.pi))
        ego_l = float(ego.get("length", 4.93))
        ego_w = float(ego.get("width", 1.86))
        if cfg.show_risk_halos:
            self._draw_obb(
                ov_draw,
                vp,
                ego_x,
                ego_y,
                ego_h,
                ego_l + 3.0,
                ego_w + 3.0,
                fill=(56, 189, 248, 22),
                outline=(56, 189, 248, 130),
                outline_width=1,
                dashed_outline=True,
            )

        # 3. Separate SUMO ground-truth evaluation overlay (strictly distinct from radar)
        if cfg.show_sumo_gt:
            for gt in frame.get("sumo_eval_ground_truth") or ():
                gx, gy = float(gt["x"]), float(gt["y"])
                gl, gw = float(gt.get("length", 4.8)), float(gt.get("width", 1.9))
                gh = math.pi if gy >= 0.0 else 0.0
                self._draw_obb(
                    ov_draw,
                    vp,
                    gx,
                    gy,
                    gh,
                    gl,
                    gw,
                    fill=None,
                    outline=(251, 191, 36, 150),
                    outline_width=1,
                    dashed_outline=True,
                )

        base = Image.alpha_composite(base, overlay)
        draw = ImageDraw.Draw(base, "RGBA")

        # 4. Movement trails
        if cfg.show_trails and trails:
            for tid, pts in trails.items():
                col = (56, 189, 248, 160) if selected_track_id == tid else (100, 116, 139, 130)
                self._draw_polyline(draw, vp, pts, fill=col, width=2 if selected_track_id == tid else 1)

        # 5. Tracks, footprints, risk halos, predictions & hypotheses
        tracks = frame.get("tracks") or []
        for idx, tr in enumerate(tracks):
            tid = int(tr.get("track_id", -1))
            is_sel = selected_track_id is not None and tid == selected_track_id
            tx, ty = float(tr["x"]), float(tr["y"])
            th = float(tr.get("heading_rad", math.pi))
            tl, tw = float(tr.get("length", 4.8)), float(tr.get("width", 1.9))
            coasting = bool(tr.get("coasting", False))
            risk = tr.get("risk") or {}
            w_risk = float(risk.get("worst_case_risk", 0.0))
            fp_clear = risk.get("min_footprint_clearance_m")
            vclass = str(tr.get("vehicle_class", "unknown"))

            # Collision clearance / risk region around dangerous tracks
            if cfg.show_risk_halos and (w_risk >= 0.20 or (fp_clear is not None and float(fp_clear) < 3.0)):
                hal_col = (239, 68, 68, 70) if w_risk >= 0.5 else (245, 158, 11, 55)
                hal_out = (239, 68, 68, 220) if w_risk >= 0.5 else (245, 158, 11, 200)
                self._draw_obb(draw, vp, tx, ty, th, tl + 2.0, tw + 2.0, fill=hal_col, outline=hal_out, outline_width=1)

            # 5 Motion hypotheses
            if cfg.show_hypotheses and (cfg.show_all_hypotheses or is_sel or w_risk >= 0.2 or idx < 3):
                for hyp in tr.get("multi_hypotheses") or ():
                    h_pts = [[tx, ty]] + list(hyp.get("positions") or ())
                    self._draw_polyline(draw, vp, h_pts, fill=(96, 165, 250, 95), width=1)

            # Future trajectories (CV / Raw LSTM / Adaptive / GRU v3)
            trajs = tr.get("trajectories") or {}
            if cfg.show_cv and trajs.get("cv"):
                self._draw_polyline(draw, vp, [[tx, ty]] + trajs["cv"], fill=(226, 232, 240, 200), width=2, style="dashed")
            if cfg.show_lstm and trajs.get("lstm"):
                self._draw_polyline(draw, vp, [[tx, ty]] + trajs["lstm"], fill=(244, 114, 182, 220), width=2, style="dotted")
            if cfg.show_adaptive and trajs.get("adaptive"):
                self._draw_polyline(draw, vp, [[tx, ty]] + trajs["adaptive"], fill=(250, 204, 21, 240), width=3, style="solid")
            if cfg.show_adaptive and trajs.get("v3"):
                v3_pts = [[tx, ty]] + trajs["v3"]
                self._draw_polyline(draw, vp, v3_pts, fill=(34, 211, 238, 240), width=2, style="solid")
                if cfg.show_uncertainty:
                    v3_sig = trajs.get("v3_sigma_r")
                    sig_r = None
                    if isinstance(v3_sig, list) and v3_sig:
                        sig_r = float(v3_sig[-1])
                    elif risk.get("mean_uncertainty") is not None:
                        sig_r = float(risk.get("mean_uncertainty"))
                    if sig_r is not None and math.isfinite(sig_r) and sig_r > 0.1:
                        r_px = max(4.0, min(42.0, min(6.5, sig_r) * vp.px_per_m))
                        ux, uy = vp.world_to_px(float(v3_pts[-1][0]), float(v3_pts[-1][1]))
                        draw.ellipse(
                            (ux - r_px, uy - r_px, ux + r_px, uy + r_px),
                            fill=None,
                            outline=(34, 211, 238, 200),
                            width=2,
                        )
            elif cfg.show_uncertainty and cfg.show_adaptive and trajs.get("adaptive") and risk.get("mean_uncertainty") is not None:
                sig_r = float(risk.get("mean_uncertainty"))
                if math.isfinite(sig_r) and sig_r > 0.1:
                    r_px = max(4.0, min(42.0, min(6.5, sig_r) * vp.px_per_m))
                    pts_ad = trajs["adaptive"]
                    ux, uy = vp.world_to_px(float(pts_ad[-1][0]), float(pts_ad[-1][1]))
                    draw.ellipse(
                        (ux - r_px, uy - r_px, ux + r_px, uy + r_px),
                        fill=None,
                        outline=(250, 204, 21, 185),
                        width=2,
                    )

            # Subsequent observed trajectory when inspected in replay mode
            if is_sel and future_observed:
                obs_pts = [[tx, ty]] + [[pt[1], pt[2]] for pt in future_observed]
                self._draw_polyline(draw, vp, obs_pts, fill=(34, 197, 94, 245), width=3, style="solid")
                for pt in future_observed[::5]:
                    opx, opy = vp.world_to_px(pt[1], pt[2])
                    draw.ellipse((opx - 3, opy - 3, opx + 3, opy + 3), fill=(34, 197, 94, 255))

            # Vehicle footprint fill & outline
            base_col = self.CLASS_COLORS.get(vclass, self.CLASS_COLORS["unknown"])
            if w_risk >= 0.5:
                outline_col = (239, 68, 68, 255)
            elif w_risk >= 0.15:
                outline_col = (245, 158, 11, 255)
            elif coasting:
                outline_col = (165, 180, 252, 230)
            else:
                outline_col = base_col
            fill_col = (base_col[0], base_col[1], base_col[2], 95 if coasting else 155)
            self._draw_obb(
                draw,
                vp,
                tx,
                ty,
                th,
                tl,
                tw,
                fill=fill_col,
                outline=(255, 255, 255, 255) if is_sel else outline_col,
                outline_width=3 if is_sel else 2,
                dashed_outline=coasting,
            )

            # Orientation pointer inside footprint
            cx_px, cy_px = vp.world_to_px(tx, ty)
            nx_px, ny_px = vp.world_to_px(tx + 0.48 * tl * math.cos(th), ty + 0.48 * tl * math.sin(th))
            draw.line([(cx_px, cy_px), (nx_px, ny_px)], fill=(255, 255, 255, 220), width=2)

            # Separate Track ID + SUMO Eval ID labels
            coast_tag = " COAST" if coasting else ""
            mat_tag = "*" if tr.get("mature") else ""
            lbl_top = f"{tr.get('id', f'R{tid}')}{mat_tag} [{vclass[:4]} c={tr.get('confidence', 0):.2f}{coast_tag}]"
            draw.text((cx_px - 28, cy_px - 22), lbl_top, fill=(241, 245, 249, 245), font=self.font_sm)
            sumo_id = tr.get("eval_sumo_id")
            if sumo_id:
                draw.text((cx_px - 22, cy_px + 12), f"SUMO:{sumo_id}", fill=(251, 191, 36, 220), font=self.font_sm)

        # 6. Raw radar detections
        if cfg.show_radar_detections:
            for det in frame.get("radar_detections") or ():
                dx_px, dy_px = vp.world_to_px(float(det["x_world"]), float(det["y_world"]))
                r = 4
                draw.polygon(
                    [(dx_px, dy_px - r), (dx_px + r, dy_px), (dx_px, dy_px + r), (dx_px - r, dy_px)],
                    fill=(16, 185, 129, 245),
                    outline=(236, 253, 245, 255),
                )

        # 7. Ego vehicle footprint + planner action arrow
        self._draw_obb(
            draw,
            vp,
            ego_x,
            ego_y,
            ego_h,
            ego_l,
            ego_w,
            fill=(56, 189, 248, 220),
            outline=(224, 242, 254, 255),
            outline_width=2,
        )
        ex_px, ey_px = vp.world_to_px(ego_x, ego_y)
        enx_px, eny_px = vp.world_to_px(ego_x + 0.55 * ego_l * math.cos(ego_h), ego_y + 0.55 * ego_l * math.sin(ego_h))
        draw.line([(ex_px, ey_px), (enx_px, eny_px)], fill=(255, 255, 255, 255), width=3)
        draw.text((ex_px - 14, ey_px - 22), "EGO", fill=(125, 211, 252, 255), font=self.font_bd)

        planner = frame.get("planner") or {}
        supervisor = frame.get("supervisor") or {}
        prop_act = str(planner.get("proposed_action", "none"))
        appr_act = str(supervisor.get("approved_action", "none"))
        intervention = bool(supervisor.get("intervention", False))

        # Action arrow on Ego
        act_vec = {
            "accelerate": (10.0, 0.0),
            "maintain": (6.0, 0.0),
            "brake": (-6.0, 0.0),
            "move_left": (5.0, 3.2),
            "move_right": (5.0, -3.2),
        }.get(appr_act, (0.0, 0.0))
        if act_vec != (0.0, 0.0):
            ax_w = act_vec[0] * math.cos(ego_h) - act_vec[1] * math.sin(ego_h)
            ay_w = act_vec[0] * math.sin(ego_h) + act_vec[1] * math.cos(ego_h)
            apx, apy = vp.world_to_px(ego_x + ax_w, ego_y + ay_w)
            acol = (239, 68, 68, 255) if appr_act == "brake" else (34, 197, 94, 255)
            draw.line([(ex_px, ey_px), (apx, apy)], fill=acol, width=3)
            draw.ellipse((apx - 4, apy - 4, apx + 4, apy + 4), fill=acol)

        # 8. Top HUD Banner (Planner & Safety Supervisor Status + Closed-Loop Telemetry)
        cl = frame.get("closed_loop")
        hud_col = (127, 29, 29, 235) if (intervention or (cl and cl.get("estop_active"))) else (15, 23, 42, 225)
        draw.rectangle([0, 0, vp.width, 32], fill=hud_col)
        if isinstance(cl, dict):
            f_d = cl.get("following_distance_m")
            r_v = cl.get("relative_speed_mps")
            ttc_v = cl.get("ttc_s")
            fd_txt = f"{float(f_d):.1f}m" if f_d is not None else "Clear"
            rv_txt = f"{float(r_v):+.1f}m/s" if r_v is not None else "--"
            ttc_txt = f"{float(ttc_v):.1f}s" if ttc_v is not None else "inf"
            tgt_v = float(cl.get("cmd_speed_kmh", cl.get("target_speed_kmh", 0.0))) / 3.6
            hud_left = (
                f"t={frame.get('sim_time_s', 0):.2f}s | CLOSED-LOOP | Tgt={tgt_v:.1f} Act={ego.get('speed_mps', 0):.1f}m/s | "
                f"Follow={fd_txt} RelV={rv_txt} TTC={ttc_txt} | Plan={prop_act.upper()} | Sup={appr_act.upper()}"
            )
        else:
            alert_txt = (
                f"SHADOW MODE (OBS ONLY) | SUP INTERVENTION: {prop_act.upper()} -> {appr_act.upper()}"
                if intervention
                else f"SHADOW MODE — OBSERVATION AND EVALUATION ONLY | Plan={prop_act.upper()} | Sup={appr_act.upper()}"
            )
            hud_left = (
                f"t={frame.get('sim_time_s', 0):.2f}s | EGO={ego.get('speed_mps', 0):.1f}m/s | {alert_txt}"
            )
        draw.text((10, 8), hud_left, fill=(254, 226, 226, 255) if intervention else (226, 232, 240, 255), font=self.font_bd)

        # 9. Legend + Scale Bar
        self._draw_legend(draw, vp)
        return base.convert("RGB"), vp

    def _draw_legend(self, draw: ImageDraw.ImageDraw, vp: ViewportTransform) -> None:
        lx0, ly0, lx1, ly1 = 10, vp.height - 134, 345, vp.height - 24
        draw.rectangle([lx0, ly0, lx1, ly1], fill=(15, 23, 42, 215), outline=(71, 85, 105, 220), width=1)
        items = [
            ((56, 189, 248, 255), "Ego MKZ / +1.5m Safety Halo"),
            ((16, 185, 129, 255), "Radar Detection (raw) / FOV Cone"),
            ((226, 232, 240, 255), "CV Trajectory (dashed) | * Mature LSTM"),
            ((244, 114, 182, 255), "Raw LSTM Trajectory (dotted)"),
            ((250, 204, 21, 255), "Adaptive Fused / GRU v3 (cyan) | GT Gold"),
            ((96, 165, 250, 255), "5 Motion Hypotheses (thin) | Obs Green"),
        ]
        for row_i, (col, label) in enumerate(items):
            yy = ly0 + 8 + row_i * 17
            draw.rectangle([lx0 + 8, yy + 3, lx0 + 22, yy + 10], fill=col)
            draw.text((lx0 + 30, yy), label, fill=(226, 232, 240, 240), font=self.font_sm)

        # Scale bar (20 m)
        bar_px = 20.0 * vp.px_per_m
        bx1 = vp.width - 18
        bx0 = bx1 - bar_px
        by = vp.height - 34
        draw.line([(bx0, by), (bx1, by)], fill=(226, 232, 240, 240), width=2)
        draw.line([(bx0, by - 4), (bx0, by + 4)], fill=(226, 232, 240, 240), width=2)
        draw.line([(bx1, by - 4), (bx1, by + 4)], fill=(226, 232, 240, 240), width=2)
        draw.text((bx0 + 4, by - 16), "20 m", fill=(226, 232, 240, 240), font=self.font_sm)


def render_dashboard_snapshot(
    loader: Any,
    frame_idx: int,
    cfg: RenderConfig,
    selected_track_id: Optional[int] = None,
    panel_width: int = 380,
) -> Image.Image:
    """Compose bird's-eye view + research monitoring side panel into one PNG image."""
    renderer = BirdseyeRenderer()
    frame = loader.get_frame(frame_idx)
    trails = loader.get_trails_at_frame(frame_idx)
    fut = (
        loader.get_future_observed_trajectory(frame_idx, selected_track_id)
        if selected_track_id is not None
        else None
    )
    bev_img, _ = renderer.render_frame(
        frame, cfg, trails=trails, selected_track_id=selected_track_id, future_observed=fut
    )

    total_w = bev_img.width + panel_width
    canvas = Image.new("RGB", (total_w, bev_img.height), (17, 24, 39))
    canvas.paste(bev_img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    x0 = bev_img.width + 12
    y = 12
    draw.text((x0, y), "ROADWISE RESEARCH MONITOR", fill=(56, 189, 248), font=renderer.font_lg)
    y += 24
    if frame is None:
        draw.text((x0, y), "No frame available", fill=(248, 113, 113), font=renderer.font_md)
        return canvas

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
    unc_vals: list[float] = []
    for t in tracks:
        rk = t.get("risk") or {}
        if not rk.get("excluded_opposite", False):
            exp_risk *= 1.0 - max(0.0, min(1.0, float(rk.get("expected_risk", 0.0))))
            max_worst = max(max_worst, float(rk.get("worst_case_risk", 0.0)))
            fp = rk.get("min_footprint_clearance_m")
            if fp is not None:
                min_fp = float(fp) if min_fp is None else min(min_fp, float(fp))
        mu = rk.get("mean_uncertainty")
        if mu is not None and math.isfinite(float(mu)):
            unc_vals.append(float(mu))
        else:
            v3_sig = (t.get("trajectories") or {}).get("v3_sigma_r")
            if isinstance(v3_sig, list) and v3_sig:
                unc_vals.append(float(v3_sig[-1]))
            elif t.get("position_uncertainty_m") is not None and math.isfinite(float(t["position_uncertainty_m"])):
                unc_vals.append(float(t["position_uncertainty_m"]))
    exp_risk = (1.0 - exp_risk) if tracks else 0.0
    mean_unc_m = (sum(unc_vals) / len(unc_vals)) if unc_vals else None

    eval_stats = loader.get_delayed_eval_metrics(up_to_time_s=frame.get("sim_time_s"))

    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"Experiment : {loader.log_dir.name}", (203, 213, 225)),
        (f"Step / Time: {frame.get('sim_step')} / {frame.get('sim_time_s', 0):.2f} s", (226, 232, 240)),
        (f"Ego Speed  : {ego.get('speed_mps', 0):.2f} m/s ({ego.get('speed_mps', 0) * 3.6:.1f} km/h)", (226, 232, 240)),
        ("--- PERCEPTION & PIPELINE ---", (56, 189, 248)),
        (f"Detections : {counts.get('detections', 0)}   Active Tracks: {counts.get('active_tracks', 0)}", (226, 232, 240)),
        (f"Mature Pred: {counts.get('predicted_tracks', 0)}   Immature     : {counts.get('immature_tracks', 0)}", (226, 232, 240)),
        (f"Coasting   : {coasting_n}   Invalid/Rej  : {counts.get('invalid_tracks', 0)}/{counts.get('rejected_tracks', 0)}", (226, 232, 240)),
        (f"Pred Lat   : {lat.get('prediction', 0):.2f} ms | Total: {lat.get('total', 0):.2f} ms", (250, 204, 21)),
        ("--- SAFETY & PLANNING ---", (56, 189, 248)),
        (f"Expected R : {exp_risk:.3f}   Worst-Case R: {max_worst:.3f}", (226, 232, 240)),
        (f"Min Clr/Unc: {f'{min_fp:.2f}m' if min_fp is not None else 'Clear'} | PredUnc: {f'{mean_unc_m:.2f}m' if mean_unc_m is not None else 'N/A'}", (226, 232, 240)),
        (f"Planner    : {planner.get('proposed_action', 'none')}", (226, 232, 240)),
        (f"Supervisor : {sup.get('approved_action', 'none')} (Cum Int={loader.cum_interventions[frame_idx]})", (248, 113, 113) if sup.get("intervention") else (134, 239, 172)),
    ]
    cl_meta = frame.get("closed_loop")
    if isinstance(cl_meta, dict):
        fd_m = cl_meta.get("following_distance_m")
        rv_m = cl_meta.get("relative_speed_mps")
        ttc_m = cl_meta.get("ttc_s")
        lines.extend([
            ("--- CLOSED-LOOP FOLLOWING ---", (34, 211, 238)),
            (f"Target Cmd : {cl_meta.get('cmd_speed_kmh', 0):.1f} km/h (Cruise {cl_meta.get('target_speed_kmh', 0):.1f})", (226, 232, 240)),
            (f"Follow Gap : {f'{float(fd_m):.2f} m' if fd_m is not None else 'Clear'}  (Lead R{cl_meta.get('lead_track_id') or '-'})", (250, 204, 21)),
            (f"Rel Speed  : {f'{float(rv_m):+.2f} m/s' if rv_m is not None else 'N/A'} | TTC: {f'{float(ttc_m):.2f} s' if ttc_m is not None else 'inf'}", (226, 232, 240)),
            (f"Safety/Pred: {cl_meta.get('validation_reason', 'OK')} | {cl_meta.get('prediction_source', '')}", (134, 239, 172) if not cl_meta.get("estop_active") else (248, 113, 113)),
        ])
    lines.append(("--- DELAYED EVAL (TO CURRENT T) ---", (56, 189, 248)))
    if eval_stats.get("available"):
        cv_a = eval_stats["paired_cv_ade_m"] if eval_stats.get("paired_cv_ade_m") is not None else eval_stats["cv_ade_m"]
        cv_f = eval_stats["paired_cv_fde_m"] if eval_stats.get("paired_cv_fde_m") is not None else eval_stats["cv_fde_m"]
        lines.extend([
            (f"Completed  : n={eval_stats['count']} (Model<CV={eval_stats['adaptive_beats_cv_wins']})", (226, 232, 240)),
            (f"CV   ADE/FDE: {cv_a} / {cv_f} m", (226, 232, 240)),
        ])
        if eval_stats.get("gru_v3_ade_m") is not None:
            lines.append((f"GRU3 ADE/FDE: {eval_stats['gru_v3_ade_m']} / {eval_stats['gru_v3_fde_m']} m", (34, 211, 238)))
        if eval_stats.get("lstm_ade_m") is not None:
            lines.append((f"LSTM ADE/FDE: {eval_stats['lstm_ade_m']} / {eval_stats['lstm_fde_m']} m", (244, 114, 182)))
        if eval_stats.get("adaptive_ade_m") is not None:
            lines.append((f"Adpt ADE/FDE: {eval_stats['adaptive_ade_m']} / {eval_stats['adaptive_fde_m']} m", (250, 204, 21)))
    else:
        lines.append(("Delayed Eval: Unavailable (0 completed yet)", (148, 163, 184)))

    if selected_track_id is not None:
        sel = next((t for t in tracks if int(t.get("track_id", -1)) == selected_track_id), None)
        lines.append((f"--- VEHICLE INSPECTOR (R{selected_track_id}) ---", (56, 189, 248)))
        if sel is not None:
            tr_trajs = sel.get("trajectories") or {}
            tr_rk = sel.get("risk") or {}
            lines.extend([
                (f"Class/Dims : {sel.get('vehicle_class')} ({sel.get('length')}x{sel.get('width')}m)", (226, 232, 240)),
                (f"SUMO EvalID: {sel.get('eval_sumo_id') or 'None'} | Hits={sel.get('hits')}", (251, 191, 36)),
                (f"Conf/Coast : {sel.get('confidence'):.2f} / {sel.get('coasting')}", (226, 232, 240)),
                (f"Behavior   : {tr_trajs.get('behavior')} (w_L={tr_trajs.get('lstm_weight')})", (226, 232, 240)),
                (f"Risk/Clr   : worst={tr_rk.get('worst_case_risk')} clr={tr_rk.get('min_footprint_clearance_m')}m", (226, 232, 240)),
            ])
            rep_err = loader.compute_track_replay_errors(frame_idx, selected_track_id)
            if rep_err.get("status") == "evaluated":
                cv_e = rep_err.get("cv")
                ls_e = rep_err.get("lstm")
                ad_e = rep_err.get("adaptive")
                lines.append((f"Replay Horz: {rep_err['matched_steps']} future obs steps", (34, 197, 94)))
                lines.append((f"Obs vs CV  : {cv_e['ade_m'] if cv_e else 'N/A'} / {cv_e['fde_m'] if cv_e else 'N/A'} m", (226, 232, 240)))
                lines.append((f"Obs vs LSTM: {ls_e['ade_m'] if ls_e else 'Unavailable'} m", (244, 114, 182)))
                lines.append((f"Obs vs Adpt: {ad_e['ade_m'] if ad_e else 'Unavailable'} m", (250, 204, 21)))
            else:
                lines.append(("Replay Eval: Unavailable / horizon incomplete", (148, 163, 184)))
        else:
            lines.append(("Track not active at this step", (148, 163, 184)))

    row_step = 17 if isinstance(cl_meta, dict) else 20
    for text, color in lines:
        if y + 14 > bev_img.height:
            break
        draw.text((x0, y), text, fill=color, font=renderer.font_sm)
        y += row_step

    return canvas
