"""
Figure layout for the server notebooks (optional; existing modules are not modified).

``enable()`` changes two things for every matplotlib figure created afterwards:

1. Two panels side by side -> one above the other.  ``Figure.subplots`` / ``plt.subplots`` with
   ``nrows=1, ncols=2`` builds a 2 x 1 grid instead.  The returned axes keep the requested shape
   (``(2,)`` with squeeze, ``(1, 2)`` with ``squeeze=False``), so the plotting code works unchanged;
   ``width_ratios`` become ``height_ratios``, ``sharex/sharey`` keep their meaning, every panel keeps
   its own tick labels and axis labels, and the figure size becomes (max(0.6 w, min(w, 7)), 2 h).
   Grids with more panels (1 x 3, 2 x 4, ...) are not changed.

2. Labels do not overlap the plots.  Before a figure is written (``savefig``) or shown inline
   (both go through ``FigureCanvasBase.print_figure``):
   * a legend inside an axes that covers plotted data is moved to the best free place; if there is
     none, it is placed outside, to the right of the axes;
   * if titles, axis labels, tick labels, legends, figure legends or the suptitle overlap another
     panel or each other, the layout is recomputed (tight layout with room for figure legends) and,
     if still needed, the figure is enlarged step by step.
   Data, colours, text and file names are not changed.

``audit(fig)`` lists the remaining overlaps (used by the tests); ``disable()`` restores matplotlib.
"""
from __future__ import annotations

import warnings

import numpy as np

_ORIG = {}
log: list = []                 # (figure label, action) of every change, for the tests and the report
report: list = []              # (file name, overlaps before, overlaps after) of every written figure
MIN_AREA = 4.0                 # px^2 (at figure dpi) counted as an overlap
MAX_GROW = 4
_MODE = {"fix": True}


# ----------------------------------------------------------------------------- 1. vertical panels
def _vertical_kwargs(kw):
    kw = dict(kw)
    for k in ("sharex", "sharey"):
        v = kw.get(k, False)
        # 1 x 2: "row" = both panels share, "col" = none share; in 2 x 1 this is True / False
        kw[k] = {"row": True, "col": False, "all": True, "none": False}.get(v, v) if isinstance(v, str) else bool(v)
    gs = dict(kw.pop("gridspec_kw", None) or {})
    wr, hr = kw.pop("width_ratios", None), kw.pop("height_ratios", None)   # plt.subplots passes None
    if wr is not None:
        gs["width_ratios"] = wr
    if hr is not None:
        gs["height_ratios"] = hr
    if "width_ratios" in gs:
        gs["height_ratios"] = gs.pop("width_ratios")
    if "wspace" in gs:
        gs["hspace"] = gs.pop("wspace")
    if gs:
        kw["gridspec_kw"] = gs
    return kw


def _vertical_size(w, h):
    return max(0.6 * w, min(w, 7.0)), 2.0 * h


def _patched_fig_subplots(self, nrows=1, ncols=1, *args, **kw):
    if nrows == 1 and ncols == 2 and not args:
        squeeze = kw.pop("squeeze", True)
        kw = _vertical_kwargs(kw)
        if not getattr(self, "_pv_resized", False):
            w, h = self.get_size_inches()
            self.set_size_inches(*_vertical_size(w, h), forward=True)
            self._pv_resized = True
        axs = _ORIG["fig_subplots"](self, 2, 1, squeeze=False, **kw)
        for ax in axs.ravel():                       # each panel keeps its own labels
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.xaxis.label.set_visible(True); ax.yaxis.label.set_visible(True)
            ax.xaxis.offsetText.set_visible(True); ax.yaxis.offsetText.set_visible(True)
        log.append((self.get_label() or "fig", "1x2 -> 2x1"))
        return axs.ravel() if squeeze else axs.reshape(1, 2)
    return _ORIG["fig_subplots"](self, nrows, ncols, *args, **kw)


# ----------------------------------------------------------------------------- 2. overlaps
def _renderer(fig):
    fig.draw_without_rendering()
    return fig._get_renderer()


def _bb(a, r):
    try:
        if not a.get_visible():
            return None
        if hasattr(a, "get_text") and not str(a.get_text()).strip():
            return None
        b = a.get_window_extent(r)
        return b if b.width > 0 and b.height > 0 else None
    except Exception:
        return None


def _area(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def _decorations(ax, r):
    """Labels of one axes outside its plotting area: titles, axis labels, tick labels, outside legends."""
    out = []
    if not ax.axison:
        axes_ = []
    else:
        axes_ = [x for x in (ax.xaxis, ax.yaxis) if x.get_visible()]     # twinx/twiny hide one axis
    texts = [ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)]
    for x in axes_:
        texts += [x.label, x.offsetText]
    for t in texts:
        if t is not None:
            b = _bb(t, r)
            if b is not None:
                out.append(("label", t, b))
    if ax.name != "polar":
        for x in axes_:
            horiz = x is ax.xaxis
            for t in x.get_ticklabels():
                b = _bb(t, r)
                if b is None:
                    continue
                c = 0.5 * (b.x0 + b.x1) if horiz else 0.5 * (b.y0 + b.y1)      # ticks outside the view
                lo, hi = (ax.bbox.x0, ax.bbox.x1) if horiz else (ax.bbox.y0, ax.bbox.y1)  # are not drawn
                if lo - 1 <= c <= hi + 1:
                    out.append(("tick", t, b))
    leg = ax.get_legend()
    if leg is not None:
        b = _bb(leg, r)
        if b is not None and _area(b, ax.bbox) < 0.5 * b.width * b.height:
            out.append(("legend", leg, b))
    return out


def _data_points(ax, r):
    """Display coordinates of the plotted data (lines sampled every ~3 px, markers, bars, polygons)."""
    pts, boxes = [], []
    tdata = ax.transData
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        try:
            if not ln.get_transform().contains_branch(tdata):
                continue                              # axhline / axvline: reference lines
            xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        except Exception:
            continue
        xy = xy[np.isfinite(xy).all(1)]
        if len(xy) == 0:
            continue
        if ln.get_linestyle() not in ("None", "none", "", " ") and 1 < len(xy) <= 3000:   # sparse lines: sample
            seg = np.diff(xy, axis=0)
            n = np.clip((np.hypot(seg[:, 0], seg[:, 1]) / 3.0).astype(int), 1, 400)
            dense = [xy[i] + np.linspace(0, 1, k, endpoint=False)[:, None] * seg[i] for i, k in enumerate(n)]
            pts.append(np.vstack(dense + [xy[-1:]]))
        else:
            pts.append(xy)
    for c in ax.collections:
        if not c.get_visible():
            continue
        try:
            if not c.get_transform().contains_branch(tdata) and not c.get_offset_transform().contains_branch(tdata):
                continue
            offs = c.get_offsets()
            if len(offs) and c.get_offset_transform().contains_branch(tdata):
                xy = c.get_offset_transform().transform(np.asarray(offs, float))
                pts.append(xy[np.isfinite(xy).all(1)])
            if c.get_transform().contains_branch(tdata):
                for p in c.get_paths()[:2000]:      # polygons (fill_between, bars of hist2d, ...)
                    v = c.get_transform().transform(p.vertices)
                    v = v[np.isfinite(v).all(1)]
                    if len(v):
                        boxes.append((v.min(0), v.max(0)))
        except Exception:
            continue
    for p in ax.patches:
        try:
            if not p.get_visible() or not p.get_transform().contains_branch(tdata):
                continue                              # axvspan / axhspan background bands
            b = p.get_window_extent(r)
            boxes.append((np.array([b.x0, b.y0]), np.array([b.x1, b.y1])))
        except Exception:
            continue
    pts = np.vstack(pts) if pts else np.empty((0, 2))
    return pts, boxes


def _covers_data(bbox, pts, boxes):
    if len(pts):
        inside = ((pts[:, 0] > bbox.x0) & (pts[:, 0] < bbox.x1) & (pts[:, 1] > bbox.y0) & (pts[:, 1] < bbox.y1))
        if inside.any():
            return True
    for lo, hi in boxes:
        w = min(bbox.x1, hi[0]) - max(bbox.x0, lo[0])
        h = min(bbox.y1, hi[1]) - max(bbox.y0, lo[1])
        if w > 1 and h > 1:
            return True
    return False


def _inside_legends(fig, r):
    out = []
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None or not leg.get_visible():
            continue
        b = _bb(leg, r)
        if b is not None and _area(b, ax.bbox) >= 0.5 * b.width * b.height:
            out.append((ax, leg, b))
    return out


def _direction(a, o):
    """'h' if the two panels are side by side (same row), else 'v'."""
    A, B = a.bbox, o.bbox
    ov = min(A.y1, B.y1) - max(A.y0, B.y0)
    return "h" if ov > 0.3 * min(A.height, B.height) else "v"


def audit(fig):
    """List of the overlaps of labels with plots in ``fig`` (empty list = clean)."""
    r = _renderer(fig)
    issues = []
    axes = [a for a in fig.axes if a.get_visible()]
    deco = {a: _decorations(a, r) for a in axes}
    # legends inside an axes on top of the data
    for ax, leg, b in _inside_legends(fig, r):
        pts, boxes = _data_union(fig, ax, r)
        if _covers_data(b, pts, boxes):
            issues.append(("legend over data", ax.get_title() or "axes", "-"))
    # a legend outside an axes over the tick labels / axis labels of the same axes (or its twins)
    for a in axes:
        for kind, leg, b in deco[a]:
            if kind != "legend":
                continue
            own = [db for o in axes if o is a or o.bbox.bounds == a.bbox.bounds
                   for k, _, db in deco[o] if k != "legend"]
            if any(_area(b, db) > MIN_AREA for db in own):
                issues.append(("legend over labels", a.get_title() or "axes", "-"))
    # labels cut off at the figure border (matters when a figure is saved without bbox_inches="tight")
    W, H = fig.bbox.width, fig.bbox.height
    for a in axes:
        try:
            tb = a.get_tightbbox(r)
        except Exception:
            continue
        if tb is not None and (tb.x0 < -2 or tb.y0 < -2 or tb.x1 > W + 2 or tb.y1 > H + 2):
            issues.append(("label outside the figure", a.get_title() or "axes", "-"))
    # labels of one panel over another panel
    for a in axes:
        for kind, art, b in deco[a]:
            for o in axes:
                if o is a or o.bbox.bounds == a.bbox.bounds:
                    continue                          # twin axes share the plotting area
                if _area(b, o.bbox) > MIN_AREA:
                    issues.append((f"{kind} over panel", a.get_title() or "axes", _direction(a, o)))
                    break
    # labels of different panels over each other
    flat = [(a, k, b) for a in axes for k, _, b in deco[a]]
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            a, k1, b1 = flat[i]
            o, k2, b2 = flat[j]
            if a is not o and a.bbox.bounds != o.bbox.bounds and _area(b1, b2) > MIN_AREA:
                issues.append((f"{k1}/{k2} overlap", a.get_title() or "axes", _direction(a, o)))
    # figure-level texts and legends
    fl = []
    if getattr(fig, "_suptitle", None) is not None:
        fl.append(("suptitle", fig._suptitle))
    fl += [("figure text", t) for t in fig.texts if t is not getattr(fig, "_suptitle", None)]
    fl += [("figure legend", lg) for lg in fig.legends]
    for kind, art in fl:
        b = _bb(art, r)
        if b is None:
            continue
        for a in axes:
            if _area(b, a.bbox) > MIN_AREA or any(_area(b, db) > MIN_AREA for _, _, db in deco[a]):
                issues.append((f"{kind} over panel", a.get_title() or "axes", "v"))
                break
    return issues


def _main_axes(fig):
    """Panels without colorbars and twin axes."""
    out = []
    for a in fig.axes:
        if not a.get_visible() or getattr(a, "_colorbar", None) is not None or a.get_label() == "<colorbar>":
            continue
        if any(o is not a and o in out and o.bbox.bounds == a.bbox.bounds for o in out):
            continue
        out.append(a)
    return out


def _has_right_neighbour(fig, ax):
    A = ax.get_position()
    for o in _main_axes(fig):
        B = o.get_position()
        if o is not ax and B.x0 >= A.x1 - 1e-6 and min(A.y1, B.y1) - max(A.y0, B.y0) > 0.3 * A.height:
            return True
    return False


def _to_figure_legend(fig, ax, leg):
    handles = list(getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", []))
    labels = [t.get_text() for t in leg.get_texts()]
    fs = leg.get_texts()[0].get_fontsize() if leg.get_texts() else None
    title = leg.get_title().get_text()
    leg.remove()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(labels), 4),
               frameon=False, fontsize=fs, title=title or None)
    _relayout(fig)


_LOCS = ("upper right", "upper left", "lower left", "lower right", "center right", "center left",
         "upper center", "lower center")


def _data_union(fig, ax, r):
    """Data of the axes and of its twins (twinx/twiny share the plotting area and are drawn on top)."""
    P, B = [], []
    for a in fig.axes:
        if a is ax or (a.get_visible() and a.bbox.bounds == ax.bbox.bounds):
            p, b = _data_points(a, r)
            P.append(p); B += b
    return (np.vstack(P) if P else np.empty((0, 2))), B


def _candidate(ax, size, loc, pad):
    from matplotlib.transforms import Bbox
    A, (w, h) = ax.bbox, size
    x = {"left": A.x0 + pad, "right": A.x1 - pad - w, "center": 0.5 * (A.x0 + A.x1 - w)}
    y = {"upper": A.y1 - pad - h, "lower": A.y0 + pad, "center": 0.5 * (A.y0 + A.y1 - h)}
    v, _, hz = loc.partition(" ")
    if not hz:
        v, hz = "center", v
    return Bbox.from_bounds(x[hz], y[v], w, h)


def _right_offset(fig, ax, r):
    """Axes-fraction offset past the tick labels / label of a twin y axis on the right."""
    x1 = ax.bbox.x1
    for a in fig.axes:
        if a is not ax and a.bbox.bounds == ax.bbox.bounds and a.yaxis.get_visible():
            try:
                x1 = max(x1, a.yaxis.get_tightbbox(r).x1)
            except Exception:
                pass
    return 0.02 + (x1 - ax.bbox.x1) / max(ax.bbox.width, 1.0)


def _fix_outside_legends(fig):
    """Legend outside an axes that covers the axes' own tick labels / axis labels: moved past them."""
    r = _renderer(fig)
    for ax in fig.axes:
        leg = ax.get_legend()
        b = _bb(leg, r) if leg is not None else None
        if b is None or _area(b, ax.bbox) >= 0.5 * b.width * b.height:
            continue
        own = [db for o in fig.axes if o is ax or o.bbox.bounds == ax.bbox.bounds
               for k, _, db in _decorations(o, r) if k != "legend"]
        if not any(_area(b, db) > MIN_AREA for db in own):
            continue
        A = ax.bbox
        cx, cy = 0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1)
        if cy < A.y0:                                 # below the axes
            y = (min(db.y0 for db in own) - A.y0) / A.height - 0.02
            leg.set_loc("upper center"); leg.set_bbox_to_anchor(((cx - A.x0) / A.width, y), transform=ax.transAxes)
        elif cy > A.y1:                               # above the axes
            y = (max(db.y1 for db in own) - A.y0) / A.height + 0.02
            leg.set_loc("lower center"); leg.set_bbox_to_anchor(((cx - A.x0) / A.width, y), transform=ax.transAxes)
        elif cx > A.x1:                               # right of the axes
            x = (max(db.x1 for db in own) - A.x0) / A.width + 0.02
            leg.set_loc("upper left"); leg.set_bbox_to_anchor((x, 1.0), transform=ax.transAxes)
        else:                                         # left of the axes
            x = (min(db.x0 for db in own) - A.x0) / A.width - 0.02
            leg.set_loc("upper right"); leg.set_bbox_to_anchor((x, 1.0), transform=ax.transAxes)
        log.append((fig.get_label() or "fig", f"legend moved past the labels: {ax.get_title()[:40]}"))
        r = _renderer(fig)


def _fix_legends(fig):
    r = _renderer(fig)
    changed = False
    for ax, leg, b in _inside_legends(fig, r):
        pts, boxes = _data_union(fig, ax, r)
        if not _covers_data(b, pts, boxes):
            continue
        pad = leg.borderaxespad * leg.prop.get_size_in_points() * fig.dpi / 72.0
        free = [l for l in _LOCS if not _covers_data(_candidate(ax, (b.width, b.height), l, pad), pts, boxes)]
        label = fig.get_label() or "fig"
        if free:                                      # free corner / side inside the axes
            leg.set_bbox_to_anchor(None)
            leg.set_loc(free[0])
            log.append((label, f"legend to free place ({free[0]}): {ax.get_title()[:40]}"))
        elif _has_right_neighbour(fig, ax) and not fig.legends:
            _to_figure_legend(fig, ax, leg)           # grid: one legend under the panels
            log.append((label, f"legend below the panels: {ax.get_title()[:40]}"))
        else:                                         # right of the axes (past a twin y axis)
            leg.set_loc("upper left")
            leg.set_bbox_to_anchor((1.0 + _right_offset(fig, ax, r), 1.0), transform=ax.transAxes)
            log.append((label, f"legend outside: {ax.get_title()[:40]}"))
        changed = True
        r = _renderer(fig)
    return changed


def _rect_for_figure_artists(fig, r):
    """Room (figure fractions) for figure legends / texts above or below the panels."""
    lo, hi = 0.0, 1.0
    if not fig.axes:
        return (0, 0, 1, 1)
    y0 = min(a.get_position().y0 for a in fig.axes)
    y1 = max(a.get_position().y1 for a in fig.axes)
    H = fig.bbox.height
    for art in list(fig.legends) + [t for t in fig.texts if t is not getattr(fig, "_suptitle", None)]:
        b = _bb(art, r)
        if b is None:
            continue
        b0, b1 = b.y0 / H, b.y1 / H
        mid = 0.5 * (b0 + b1)
        if mid < 0.5 * (y0 + y1):
            lo = max(lo, min(b1 + 0.01, 0.45))
        else:
            hi = min(hi, max(b0 - 0.01, 0.55))
    return (0, lo, 1, hi)


def _relayout(fig):
    eng = fig.get_layout_engine()
    if eng is not None and type(eng).__name__ == "ConstrainedLayoutEngine":
        return False
    r = _renderer(fig)
    rect = _rect_for_figure_artists(fig, r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fig.tight_layout(rect=rect)
        except Exception:
            return False
    return True


def fix(fig):
    """Remove overlaps of labels with plots in ``fig`` (in place); returns the remaining issues."""
    if not fig.axes:
        return []
    _fix_legends(fig)
    _fix_outside_legends(fig)
    issues = audit(fig)
    if not issues:
        return []
    label = fig.get_label() or "fig"
    if _relayout(fig):
        log.append((label, "layout recomputed: " + "; ".join(sorted({k for k, _, _ in issues}))))
    for _ in range(MAX_GROW):
        issues = audit(fig)
        if not issues:
            break
        w, h = fig.get_size_inches()
        dirs = {d for _, _, d in issues}
        fig.set_size_inches(w * (1.15 if "h" in dirs else 1.0), h * (1.15 if "v" in dirs or "-" in dirs else 1.0),
                            forward=True)
        _relayout(fig)
        log.append((label, f"enlarged to {fig.get_size_inches().round(1).tolist()}"))
    _fix_legends(fig)                                 # the new layout may move data under a legend
    _fix_outside_legends(fig)
    if audit(fig):
        _relayout(fig)
    return audit(fig)


def _patched_print_figure(self, *args, **kwargs):
    fig = self.figure
    if not getattr(fig, "_pv_in_fix", False):
        fig._pv_in_fix = True
        try:
            before = audit(fig) if fig.axes else []
            after = fix(fig) if _MODE["fix"] else before
            name = args[0] if args and isinstance(args[0], str) else str(kwargs.get("filename", "<inline>"))
            report.append((name, before, after))
        except Exception as exc:                      # the layout step never blocks saving
            log.append((fig.get_label() or "fig", f"layout check skipped: {exc!r}"))
        finally:
            fig._pv_in_fix = False
    return _ORIG["print_figure"](self, *args, **kwargs)


# ----------------------------------------------------------------------------- switches
def enable(vertical: bool = True, declutter: bool = True, audit_only: bool = False) -> None:
    """``audit_only=True``: nothing is changed, the overlaps of every written figure are only recorded."""
    import matplotlib.backend_bases as mb
    import matplotlib.figure as mf
    if _ORIG:
        return
    _ORIG.update(fig_subplots=mf.Figure.subplots, print_figure=mb.FigureCanvasBase.print_figure)
    if vertical and not audit_only:                   # plt.subplots calls Figure.subplots
        mf.Figure.subplots = _patched_fig_subplots
    _MODE["fix"] = not audit_only
    if declutter or audit_only:
        mb.FigureCanvasBase.print_figure = _patched_print_figure


def disable() -> None:
    import matplotlib.backend_bases as mb
    import matplotlib.figure as mf
    if not _ORIG:
        return
    mf.Figure.subplots = _ORIG["fig_subplots"]
    mb.FigureCanvasBase.print_figure = _ORIG["print_figure"]
    _ORIG.clear()
