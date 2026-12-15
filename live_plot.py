"""
Shared live-plot engine for the S2Cool graph windows.

Each window is a column of plots sharing one time axis (e.g. inlet air -> model
predictions -> derived quantities). Every axis zooms to the data currently on
screen, so small changes stay visible. A plot can have a right-hand axis for a
quantity on a different scale. The latest value of each line is shown in the
plot title, with a dot at the newest point.

Used by humidifier_graph.py, hx_graph.py and wet_graph.py.
"""
import socket
import json
import threading
from collections import deque
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

BG, PANEL, GRID, SPINE = "#1e1e1e", "#2b2b2b", "#3a3a3a", "#555"


def run(port, title, plots, window=300, label="graph", figsize=(13, 9.5)):
    """
    port   : socket port to listen on (predictor.py sends one JSON line per row)
    plots  : list of dicts, top to bottom:
        title      plot name
        height     relative height (default 1)
        unit       left-axis unit, e.g. "°C"
        series     left-axis lines: [(payload_key, legend_label, color, linestyle, linewidth), ...]
        min_span   smallest left y-range shown (stops pure noise from filling the plot)
        fmt        number format for the title values, e.g. ".2f"
        right      optional right axis: dict(unit, series, min_span, fmt)
        extras     optional live numbers in the title only: [(payload_key, label, unit, fmt), ...]
        stats      optional RMSE boxes: [(name, pred_key, true_key), ...]
    window : points kept / shown (smaller = steeper, livelier lines)
    """
    keys = {"i"}
    for p in plots:
        keys |= {s[0] for s in p["series"]}
        if p.get("right"):
            keys |= {s[0] for s in p["right"]["series"]}
        keys |= {e[0] for e in p.get("extras", [])}
    data = {k: deque(maxlen=window) for k in keys}
    lock = threading.Lock()

    # ── socket listener ─────────────────────────────────────────
    def listen():
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("localhost", port))
        server.listen(1)
        print(f"✅ {label} listening on localhost:{port}")
        conn, addr = server.accept()
        print(f"✅ Connected: {addr}")
        buffer = ""
        while True:
            try:
                chunk = conn.recv(4096).decode("utf-8")
                if not chunk:
                    break
                buffer += chunk
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    with lock:
                        for k in keys:
                            v = row.get(k)
                            data[k].append(np.nan if v is None else float(v))
            except Exception as e:
                print(f"Socket error: {e}")
                break
        conn.close()
        server.close()

    threading.Thread(target=listen, daemon=True).start()

    # ── figure ──────────────────────────────────────────────────
    fig, axes = plt.subplots(len(plots), 1, figsize=figsize, sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [p.get("height", 1) for p in plots]})
    fig.patch.set_facecolor(BG)
    fig.suptitle(title, color="white", fontsize=14, fontweight="bold")
    axes = axes.ravel()

    def style(ax):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors="white", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(SPINE)

    def add_lines(ax, series):
        out = []
        for key, lab, color, ls, lw in series:
            ln, = ax.plot([], [], color=color, linestyle=ls, linewidth=lw, label=lab)
            dot, = ax.plot([], [], "o", color=color, markersize=5)
            out.append((key, lab, ln, dot))
        return out

    built = []
    for ax, p in zip(axes, plots):
        style(ax)
        ax.grid(True, color=GRID, linestyle="--", linewidth=0.5)
        ax.set_ylabel(p["unit"], color=p.get("unit_color", "white"), fontsize=9)
        ax.set_title(p["title"], color="white", fontsize=10, loc="left")   # reserve space before layout
        left = add_lines(ax, p["series"])
        axr, right = None, []
        if p.get("right"):
            axr = ax.twinx()
            style(axr)
            c = p["right"]["series"][0][2]
            axr.set_ylabel(p["right"]["unit"], color=c, fontsize=9)
            axr.tick_params(axis="y", colors=c)
            right = add_lines(axr, p["right"]["series"])
        handles = [l[2] for l in left + right]
        (axr or ax).legend(handles, [h.get_label() for h in handles], facecolor="#333", edgecolor=SPINE,
                           labelcolor="white", fontsize=7.5, loc="upper left")
        info = None
        if p.get("stats"):
            info = (axr or ax).text(0.995, 0.04, "", transform=ax.transAxes, color="white",
                                    fontsize=8, ha="right", va="bottom", family="monospace",
                                    bbox=dict(boxstyle="round", facecolor="#333", alpha=0.85))
        built.append((ax, left, axr, right, info))
    axes[-1].set_xlabel("Timestep", color="white", fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.4)

    def fit(ax, lines, snap, xs, spec_min_span):
        vals = []
        for key, lab, ln, dot in lines:
            y = snap[key]
            ln.set_data(xs, y)
            if not np.isnan(y[-1]):
                dot.set_data([xs[-1]], [y[-1]])
            else:
                dot.set_data([], [])
            vals.append(y[~np.isnan(y)])
        allv = np.concatenate(vals) if vals else np.array([])
        if allv.size:
            lo, hi = allv.min(), allv.max()
            span = max(hi - lo, spec_min_span)
            mid = (lo + hi) / 2
            ax.set_ylim(mid - span * 0.62, mid + span * 0.62)

    def title_parts(lines, snap, fmt):
        parts = []
        for key, lab, ln, dot in lines:
            v = snap[key][-1]
            if not np.isnan(v):
                parts.append(f"{lab.split(' (')[0]} {v:{fmt}}")
        return parts

    def update(frame):
        with lock:
            if len(data["i"]) < 2:
                return
            snap = {k: np.asarray(v, dtype=float) for k, v in data.items()}
        xs = snap["i"]
        x0, x1 = xs[0], (xs[-1] if xs[-1] > xs[0] else xs[0] + 1)

        for (ax, left, axr, right, info), p in zip(built, plots):
            fit(ax, left, snap, xs, p.get("min_span", 0.2))
            parts = title_parts(left, snap, p.get("fmt", ".2f"))
            if axr is not None:
                r = p["right"]
                fit(axr, right, snap, xs, r.get("min_span", 0.2))
                parts += title_parts(right, snap, r.get("fmt", ".2f"))
            for key, lab, unit, f in p.get("extras", []):
                v = snap[key][-1]
                if not np.isnan(v):
                    parts.append(f"{lab} {v:{f}}{unit}")
            ax.set_title(p["title"] + ("   —   " + "   |   ".join(parts) if parts else ""),
                         color="white", fontsize=10, loc="left")
            ax.set_xlim(x0, x1)

            if info is not None:
                lines = []
                for name, pk, tk in p["stats"]:
                    pred, true = snap[pk], snap[tk]
                    ok = ~np.isnan(true)
                    if ok.any():
                        err = pred[ok] - true[ok]
                        lines.append(f"{name}: RMSE {np.sqrt(np.mean(err**2)):.3f}  "
                                     f"MAE {np.mean(np.abs(err)):.3f}  Max {np.max(np.abs(err)):.3f} °C")
                    else:
                        lines.append(f"{name}: prediction only (no measured truth in window)")
                info.set_text("\n".join(lines))

    ani = animation.FuncAnimation(fig, update, interval=100, blit=False, cache_frame_data=False)
    fig._s2cool_ani = ani      # keep a reference so it isn't garbage collected
    fig._s2cool_update = update
    return fig


def show():
    plt.show()