# -*-coding:utf-8 -*-
"""
File:        navigation.py
Created at:  2026/04/02 18:38:03
Author:      Warren Zamudio
Contact:     wzamudio@ucsb.edu
Description: None
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np

from matplotlib.patches import Rectangle


@dataclass
class DragStart:
    axis: object
    mode: str
    shift: bool
    ctrl: bool


@dataclass
class DragRelease:
    axis: object
    mode: str
    moved: bool
    shift: bool
    ctrl: bool
    x_press: float
    y_press: float
    x_release: float | None
    y_release: float | None
    zoom_applied: bool = False


class PlotNavigationController:
    """Reusable pan/zoom controller for one or more matplotlib axes.

    Behavior:
    - Mouse wheel: zoom around cursor
    - Shift + Left drag: pan
    - Ctrl + Left drag: rectangle zoom
    - R key can call ``reset_zoom()``
    - Optional nearby-data inspector with an annotation info box
    """

    def __init__(
        self,
        fig,
        axes: Iterable[object],
        *,
        toolbar_mode_active: Callable[[], bool] | None = None,
        drag_threshold_px: float = 3.0,
        scroll_base_scale: float = 1.20,
        rect_edgecolor: str = "#222222",
        rect_linestyle: str = "--",
        rect_linewidth: float = 1.6,
        rect_zorder: float = 15.0,
    ) -> None:
        self.fig = fig
        self.axes = set(axes)
        self.toolbar_mode_active = toolbar_mode_active
        self.drag_threshold_px = float(max(0.1, drag_threshold_px))
        self.scroll_base_scale = float(max(1.001, scroll_base_scale))
        self.rect_style = {
            "edgecolor": rect_edgecolor,
            "linestyle": rect_linestyle,
            "linewidth": float(rect_linewidth),
            "zorder": float(rect_zorder),
        }

        self.ctrl_down = False
        self.shift_down = False
        self.last_active_axis = None
        self.home_limits: dict[object, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.drag_state = {
            "active": False,
            "mode": None,
            "axis": None,
            "x_press": 0.0,
            "y_press": 0.0,
            "x_press_px": 0.0,
            "y_press_px": 0.0,
            "xlim": (0.0, 1.0),
            "ylim": (0.0, 1.0),
            "bbox_w": 1.0,
            "bbox_h": 1.0,
            "moved": False,
            "shift": False,
            "ctrl": False,
        }
        self.zoom_rect_artist = None
        self.selected_dot_artist = None
        self.info_annotation = None
        self.selected_nearby: Any = None
        self.nearest_picker: Callable[[object, float, float, float], Any | None] | None = None
        self.nearest_formatter: Callable[[Any], str] | None = None
        self.nearest_on_select: Callable[[Any], None] | None = None
        self.show_selected_dot = True
        self.selected_dot_style: dict[str, Any] = {
            "marker": "o",
            "markersize": 6.0,
            "markerfacecolor": "black",
            "markeredgecolor": "black",
            "markeredgewidth": 0.8,
            "linestyle": "None",
            "zorder": 31.0,
        }
        self.pick_radius_px = 10.0
        self.follow_nearby_drag = {
            "enabled": False,
            "active": False,
            "axis": None,
            "button": 1,
            "clear_on_miss": False,
            "consume_on_miss": False,
        }
        self.refresh_home_limits()

    def is_managed_axis(self, ax) -> bool:
        return ax in self.axes

    def on_key_press(self, event) -> None:
        key = str(getattr(event, "key", "") or "").lower()
        if key in {"control", "ctrl"}:
            self.ctrl_down = True
        if key == "shift":
            self.shift_down = True

    def on_key_release(self, event) -> None:
        key = str(getattr(event, "key", "") or "").lower()
        if key in {"control", "ctrl"}:
            self.ctrl_down = False
        if key == "shift":
            self.shift_down = False

    def event_has_ctrl(self, event) -> bool:
        key = str(getattr(event, "key", "") or "").lower()
        return self.ctrl_down or ("control" in key) or ("ctrl" in key)

    def event_has_shift(self, event) -> bool:
        key = str(getattr(event, "key", "") or "").lower()
        return self.shift_down or ("shift" in key)

    def refresh_home_limits(self, target_ax=None) -> None:
        if target_ax is None:
            for ax in self.axes:
                self.home_limits[ax] = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))
            return
        if target_ax in self.axes:
            self.home_limits[target_ax] = (tuple(target_ax.get_xlim()), tuple(target_ax.get_ylim()))

    def reset_zoom(self, target_ax=None, redraw: bool = True) -> None:
        if target_ax is None:
            for ax in self.axes:
                lims = self.home_limits.get(ax)
                if lims is None:
                    continue
                xlim, ylim = lims
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
        else:
            lims = self.home_limits.get(target_ax)
            if lims is not None:
                xlim, ylim = lims
                target_ax.set_xlim(xlim)
                target_ax.set_ylim(ylim)
        if redraw:
            self.fig.canvas.draw_idle()

    def _toolbar_active(self) -> bool:
        if self.toolbar_mode_active is None:
            return False
        try:
            return bool(self.toolbar_mode_active())
        except Exception:
            return False

    def clear_zoom_rect(self) -> None:
        if self.zoom_rect_artist is not None:
            try:
                self.zoom_rect_artist.remove()
            except Exception:
                pass
        self.zoom_rect_artist = None

    def _clear_info_annotation(self) -> None:
        if self.info_annotation is not None:
            try:
                self.info_annotation.remove()
            except Exception:
                pass
            self.info_annotation = None

    def clear_info_box(self, redraw: bool = True) -> None:
        if self.selected_dot_artist is not None:
            try:
                self.selected_dot_artist.remove()
            except Exception:
                pass
            self.selected_dot_artist = None
        self._clear_info_annotation()
        if redraw:
            self.fig.canvas.draw_idle()

    def set_nearest_picker(
        self,
        picker: Callable[[object, float, float, float], Any | None] | None,
        *,
        formatter: Callable[[Any], str] | None = None,
        on_select: Callable[[Any], None] | None = None,
        pick_radius_px: float | None = None,
        show_selected_dot: bool = True,
        dot_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Register callback used by `handle_select_nearby`.

        picker signature:
            picker(axis, x_data, y_data, radius_px) -> result | None
            or
            picker(axis, x_data, y_data, radius_px, event=..., nav=...) -> result | None

        Supported result forms:
        - dict with optional keys: {"x": x_data, "y": y_data, "text": "...", ...}
        - tuple/list: (x_data, y_data, text)
        - any object (formatted via formatter or str(result))
        """
        self.nearest_picker = picker
        self.nearest_formatter = formatter
        self.nearest_on_select = on_select
        self.show_selected_dot = bool(show_selected_dot)
        if dot_kwargs:
            self.selected_dot_style = dict(self.selected_dot_style)
            self.selected_dot_style.update(dot_kwargs)
        if pick_radius_px is not None:
            self.pick_radius_px = float(max(0.5, pick_radius_px))

    def configure_nearby_drag_follow(
        self,
        enabled: bool = True,
        *,
        button: int = 1,
        clear_on_miss: bool = False,
        consume_on_miss: bool = False,
    ) -> None:
        """Enable drag-follow nearest selection after an initial click pick."""
        self.follow_nearby_drag["enabled"] = bool(enabled)
        self.follow_nearby_drag["button"] = int(button)
        self.follow_nearby_drag["clear_on_miss"] = bool(clear_on_miss)
        self.follow_nearby_drag["consume_on_miss"] = bool(consume_on_miss)
        if not bool(enabled):
            self.cancel_nearby_drag_follow()

    def cancel_nearby_drag_follow(self) -> None:
        self.follow_nearby_drag["active"] = False
        self.follow_nearby_drag["axis"] = None

    def _call_nearest_picker(self, ax, x_data: float, y_data: float, *, event=None) -> Any | None:
        if self.nearest_picker is None:
            return None
        try:
            return self.nearest_picker(
                ax,
                float(x_data),
                float(y_data),
                float(self.pick_radius_px),
                event=event,
                nav=self,
            )
        except TypeError:
            return self.nearest_picker(ax, float(x_data), float(y_data), float(self.pick_radius_px))

    def nearest_index_pixels(
        self,
        ax,
        x_data: float,
        y_data: float,
        points_xy: np.ndarray | list[tuple[float, float]],
        *,
        max_dist_px: float | None = None,
    ) -> int | None:
        """Return nearest point index using pixel-space distance (zoom-safe)."""
        pts = np.asarray(points_xy, dtype=float)
        if pts.size == 0:
            return None
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points_xy must be shaped (N, 2)")

        thr = float(self.pick_radius_px if max_dist_px is None else max_dist_px)
        if thr <= 0:
            return None

        target_px = np.asarray(ax.transData.transform([[float(x_data), float(y_data)]]), dtype=float)[0]
        pts_px = np.asarray(ax.transData.transform(pts), dtype=float)
        d2 = np.sum((pts_px - target_px.reshape(1, 2)) ** 2, axis=1)
        j = int(np.argmin(d2))
        if float(d2[j]) <= float(thr * thr):
            return j
        return None

    def nearest_point_on_polyline_pixels(
        self,
        ax,
        x_data: float,
        y_data: float,
        polyline_xy: np.ndarray | list[tuple[float, float]],
        *,
        max_dist_px: float | None = None,
        closed: bool = False,
    ) -> dict[str, float | int] | None:
        """Nearest point on a polyline in pixel space (continuous segment projection)."""
        pts = np.asarray(polyline_xy, dtype=float)
        if pts.size == 0:
            return None
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("polyline_xy must be shaped (N, 2)")

        thr = float(self.pick_radius_px if max_dist_px is None else max_dist_px)
        if thr <= 0:
            return None

        if pts.shape[0] == 1:
            j = self.nearest_index_pixels(ax, float(x_data), float(y_data), pts, max_dist_px=thr)
            if j is None:
                return None
            return {
                "x": float(pts[0, 0]),
                "y": float(pts[0, 1]),
                "segment_index": 0,
                "t": 0.0,
                "distance_px": 0.0,
            }

        pts_eval = np.vstack([pts, pts[0:1]]) if bool(closed) else pts
        pts_px = np.asarray(ax.transData.transform(pts_eval), dtype=float)
        p = np.asarray(ax.transData.transform([[float(x_data), float(y_data)]]), dtype=float)[0]
        a = pts_px[:-1]
        b = pts_px[1:]
        v = b - a
        w = p.reshape(1, 2) - a
        vv = np.sum(v * v, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(vv > 0, np.sum(w * v, axis=1) / vv, 0.0)
        t = np.clip(t, 0.0, 1.0)
        proj = a + v * t.reshape(-1, 1)
        d2 = np.sum((proj - p.reshape(1, 2)) ** 2, axis=1)
        seg = int(np.argmin(d2))
        if float(d2[seg]) > float(thr * thr):
            return None

        proj_data = np.asarray(ax.transData.inverted().transform([proj[seg]]), dtype=float)[0]
        return {
            "x": float(proj_data[0]),
            "y": float(proj_data[1]),
            "segment_index": int(seg),
            "t": float(t[seg]),
            "distance_px": float(np.sqrt(float(d2[seg]))),
        }

    def _render_selected_dot(self, ax, x: float, y: float) -> None:
        if self.selected_dot_artist is None or self.selected_dot_artist.axes is not ax:
            if self.selected_dot_artist is not None:
                try:
                    self.selected_dot_artist.remove()
                except Exception:
                    pass
            self.selected_dot_artist = ax.plot(
                [float(x)],
                [float(y)],
                **self.selected_dot_style,
            )[0]
        else:
            self.selected_dot_artist.set_data([float(x)], [float(y)])

    def _render_info_box(self, ax, x: float, y: float, text: str) -> None:
        if self.info_annotation is None or self.info_annotation.axes is not ax:
            self._clear_info_annotation()
            self.info_annotation = ax.annotate(
                str(text),
                xy=(float(x), float(y)),
                xytext=(12, 10),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=9.0,
                color="black",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#2d3436", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#2d3436", lw=0.8),
                zorder=30.0,
                annotation_clip=True,
            )
        else:
            self.info_annotation.xy = (float(x), float(y))
            self.info_annotation.set_text(str(text))
        self.fig.canvas.draw_idle()

    def _normalize_pick_result(self, event, result: Any) -> tuple[float, float, str]:
        x = float(event.xdata)
        y = float(event.ydata)
        text: str | None = None

        if isinstance(result, dict):
            if "x" in result:
                x = float(result["x"])
            if "y" in result:
                y = float(result["y"])
            t = result.get("text")
            if t is not None:
                text = str(t)
            elif self.nearest_formatter is not None:
                text = str(self.nearest_formatter(result))
            else:
                text = str(result)
            return x, y, text

        if isinstance(result, (tuple, list)) and len(result) >= 3:
            try:
                x = float(result[0])
                y = float(result[1])
                text = str(result[2])
                return x, y, text
            except Exception:
                pass

        if self.nearest_formatter is not None:
            text = str(self.nearest_formatter(result))
        else:
            text = str(result)
        return x, y, text

    def handle_select_nearby(
        self,
        event,
        *,
        button: int = 1,
        require_ctrl: bool = False,
        require_shift: bool = False,
        clear_on_miss: bool = False,
        consume_on_miss: bool = False,
        start_drag_follow: bool = False,
    ) -> bool:
        """Try selecting nearby data and showing an info box.

        Returns True when the click should be treated as consumed.
        Set ``start_drag_follow=True`` (with ``configure_nearby_drag_follow(True)``)
        to keep tracking nearest data while dragging.
        """
        if self.nearest_picker is None:
            return False
        if getattr(event, "button", None) != int(button):
            return False
        ax = getattr(event, "inaxes", None)
        if not self.is_managed_axis(ax):
            return False
        if getattr(event, "xdata", None) is None or getattr(event, "ydata", None) is None:
            return False
        if require_ctrl and not self.event_has_ctrl(event):
            return False
        if require_shift and not self.event_has_shift(event):
            return False

        result = self._call_nearest_picker(ax, float(event.xdata), float(event.ydata), event=event)
        if result is None:
            if clear_on_miss:
                self.clear_info_box(redraw=True)
            return bool(consume_on_miss)

        self.selected_nearby = result
        x, y, text = self._normalize_pick_result(event, result)
        if self.show_selected_dot:
            self._render_selected_dot(ax, x, y)
        self._render_info_box(ax, x, y, text)
        self.last_active_axis = ax
        if self.nearest_on_select is not None:
            try:
                self.nearest_on_select(result)
            except Exception:
                pass
        if bool(start_drag_follow) and bool(self.follow_nearby_drag.get("enabled")):
            self.follow_nearby_drag["active"] = True
            self.follow_nearby_drag["axis"] = ax
            self.follow_nearby_drag["button"] = int(button)
            self.follow_nearby_drag["clear_on_miss"] = bool(clear_on_miss)
            self.follow_nearby_drag["consume_on_miss"] = bool(consume_on_miss)
        return True

    def _apply_rect_zoom(self, ax, x0: float, y0: float, x1: float, y1: float) -> bool:
        x_lo, x_hi = sorted([float(x0), float(x1)])
        y_lo, y_hi = sorted([float(y0), float(y1)])
        if (x_hi - x_lo) <= 1e-9 or (y_hi - y_lo) <= 1e-9:
            return False
        cur_xlim = tuple(ax.get_xlim())
        cur_ylim = tuple(ax.get_ylim())
        if cur_xlim[0] > cur_xlim[1]:
            ax.set_xlim(x_hi, x_lo)
        else:
            ax.set_xlim(x_lo, x_hi)
        if cur_ylim[0] > cur_ylim[1]:
            ax.set_ylim(y_hi, y_lo)
        else:
            ax.set_ylim(y_lo, y_hi)
        return True

    def start_drag(self, event) -> DragStart | None:
        if self._toolbar_active():
            return None
        if getattr(event, "button", None) != 1:
            return None
        ax = getattr(event, "inaxes", None)
        if not self.is_managed_axis(ax):
            return None
        if getattr(event, "xdata", None) is None or getattr(event, "ydata", None) is None:
            return None

        is_ctrl = self.event_has_ctrl(event)
        is_shift = self.event_has_shift(event)
        if is_ctrl:
            mode = "rect_zoom"
        elif is_shift:
            mode = "pan"
        else:
            return None

        self.drag_state["active"] = True
        self.drag_state["mode"] = mode
        self.drag_state["axis"] = ax
        self.drag_state["x_press"] = float(event.xdata)
        self.drag_state["y_press"] = float(event.ydata)
        self.drag_state["x_press_px"] = float(getattr(event, "x", 0.0) or 0.0)
        self.drag_state["y_press_px"] = float(getattr(event, "y", 0.0) or 0.0)
        self.drag_state["xlim"] = tuple(ax.get_xlim())
        self.drag_state["ylim"] = tuple(ax.get_ylim())
        self.drag_state["bbox_w"] = float(max(getattr(ax.bbox, "width", 1.0), 1.0))
        self.drag_state["bbox_h"] = float(max(getattr(ax.bbox, "height", 1.0), 1.0))
        self.drag_state["moved"] = False
        self.drag_state["shift"] = bool(is_shift)
        self.drag_state["ctrl"] = bool(is_ctrl)
        self.last_active_axis = ax

        self.clear_zoom_rect()
        if mode == "rect_zoom":
            self.zoom_rect_artist = Rectangle(
                (float(event.xdata), float(event.ydata)),
                0.0,
                0.0,
                fill=False,
                edgecolor=self.rect_style["edgecolor"],
                linestyle=self.rect_style["linestyle"],
                linewidth=self.rect_style["linewidth"],
                zorder=self.rect_style["zorder"],
            )
            ax.add_patch(self.zoom_rect_artist)
            self.fig.canvas.draw_idle()
        return DragStart(axis=ax, mode=mode, shift=bool(is_shift), ctrl=bool(is_ctrl))

    def handle_motion(self, event) -> bool:
        if not bool(self.drag_state["active"]):
            if bool(self.follow_nearby_drag.get("active")):
                ax = self.follow_nearby_drag.get("axis")
                if ax is None:
                    return True
                if event.inaxes is not ax or event.xdata is None or event.ydata is None:
                    return True
                result = self._call_nearest_picker(ax, float(event.xdata), float(event.ydata), event=event)
                if result is None:
                    if bool(self.follow_nearby_drag.get("clear_on_miss")):
                        self.clear_info_box(redraw=True)
                    return bool(self.follow_nearby_drag.get("consume_on_miss"))

                self.selected_nearby = result
                x, y, text = self._normalize_pick_result(event, result)
                if self.show_selected_dot:
                    self._render_selected_dot(ax, x, y)
                self._render_info_box(ax, x, y, text)
                self.last_active_axis = ax
                if self.nearest_on_select is not None:
                    try:
                        self.nearest_on_select(result)
                    except Exception:
                        pass
                return True
            return False
        ax = self.drag_state["axis"]
        if ax is None:
            return True
        if event.inaxes is not ax or event.xdata is None or event.ydata is None:
            return True

        dx_px = float((getattr(event, "x", 0.0) or 0.0) - float(self.drag_state["x_press_px"]))
        dy_px = float((getattr(event, "y", 0.0) or 0.0) - float(self.drag_state["y_press_px"]))
        if (dx_px * dx_px + dy_px * dy_px) >= float(self.drag_threshold_px * self.drag_threshold_px):
            self.drag_state["moved"] = True

        mode = str(self.drag_state["mode"] or "")
        if mode == "pan" and bool(self.drag_state["moved"]):
            x0, x1 = self.drag_state["xlim"]
            y0, y1 = self.drag_state["ylim"]
            bw = float(max(self.drag_state.get("bbox_w", 1.0), 1.0))
            bh = float(max(self.drag_state.get("bbox_h", 1.0), 1.0))
            dx_data = float(dx_px) * (float(x1) - float(x0)) / bw
            dy_data = float(dy_px) * (float(y1) - float(y0)) / bh
            ax.set_xlim(float(x0) - dx_data, float(x1) - dx_data)
            ax.set_ylim(float(y0) - dy_data, float(y1) - dy_data)
            self.fig.canvas.draw_idle()
            self.last_active_axis = ax
            return True

        if mode == "rect_zoom" and self.zoom_rect_artist is not None:
            x_start = float(self.drag_state["x_press"])
            y_start = float(self.drag_state["y_press"])
            x_cur = float(event.xdata)
            y_cur = float(event.ydata)
            self.zoom_rect_artist.set_x(min(x_start, x_cur))
            self.zoom_rect_artist.set_y(min(y_start, y_cur))
            self.zoom_rect_artist.set_width(abs(x_cur - x_start))
            self.zoom_rect_artist.set_height(abs(y_cur - y_start))
            self.fig.canvas.draw_idle()
            self.last_active_axis = ax
            return True

        return True

    def finish_drag(self, event) -> DragRelease | None:
        if bool(self.follow_nearby_drag.get("active")):
            btn = int(self.follow_nearby_drag.get("button") or 1)
            if getattr(event, "button", None) == btn:
                self.cancel_nearby_drag_follow()
                return None

        if not bool(self.drag_state["active"]):
            return None
        if getattr(event, "button", None) != 1:
            return None

        ax = self.drag_state["axis"]
        mode = str(self.drag_state["mode"] or "")
        moved = bool(self.drag_state["moved"])
        shift = bool(self.drag_state["shift"])
        ctrl = bool(self.drag_state["ctrl"])
        x0 = float(self.drag_state["x_press"])
        y0 = float(self.drag_state["y_press"])
        xr = float(event.xdata) if getattr(event, "xdata", None) is not None else None
        yr = float(event.ydata) if getattr(event, "ydata", None) is not None else None

        self.drag_state["active"] = False
        self.drag_state["mode"] = None
        self.drag_state["axis"] = None

        zoom_applied = False
        if mode == "rect_zoom":
            if moved and ax is not None and event.inaxes is ax and xr is not None and yr is not None:
                zoom_applied = self._apply_rect_zoom(ax, x0, y0, xr, yr)
            self.clear_zoom_rect()
            self.fig.canvas.draw_idle()

        if ax is not None:
            self.last_active_axis = ax
        return DragRelease(
            axis=ax,
            mode=mode,
            moved=moved,
            shift=shift,
            ctrl=ctrl,
            x_press=x0,
            y_press=y0,
            x_release=xr,
            y_release=yr,
            zoom_applied=zoom_applied,
        )

    def handle_scroll(self, event) -> bool:
        if self._toolbar_active():
            return False
        ax = getattr(event, "inaxes", None)
        if not self.is_managed_axis(ax):
            return False
        if event.xdata is None or event.ydata is None:
            return False

        if hasattr(event, "step") and event.step is not None and event.step != 0:
            scale = 1.0 / self.scroll_base_scale if float(event.step) > 0 else self.scroll_base_scale
        elif getattr(event, "button", None) == "up":
            scale = 1.0 / self.scroll_base_scale
        elif getattr(event, "button", None) == "down":
            scale = self.scroll_base_scale
        else:
            return False

        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        dx = x1 - x0
        dy = y1 - y0
        if dx == 0 or dy == 0:
            return False

        x = float(event.xdata)
        y = float(event.ydata)
        new_dx = dx * scale
        new_dy = dy * scale
        relx = (x - x0) / dx
        rely = (y - y0) / dy

        ax.set_xlim(x - new_dx * relx, x + new_dx * (1.0 - relx))
        ax.set_ylim(y - new_dy * rely, y + new_dy * (1.0 - rely))
        self.last_active_axis = ax
        self.fig.canvas.draw_idle()
        return True
