"""Visualisation: bird's-eye-view PNG (matplotlib) and optional 3D view (open3d)."""
from __future__ import annotations

import numpy as np

COLORS = {"RED": "#d62728", "AMBER": "#ff9f0e", "GREEN": "#2ca02c"}


def plot_bev(res, out_path=None, x_max=150.0, y_lim=20.0, title=None, ax=None, show_all=False):
    import matplotlib
    if ax is None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    pts = res.points
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(15, 4.8), dpi=110)
    sel = (pts[:, 0] < x_max) & (np.abs(pts[:, 1]) < y_lim)
    g = sel & res.ground_mask
    ng = sel & ~res.ground_mask
    ax.scatter(pts[g, 0], pts[g, 1], s=0.2, c="#c8c8c8", linewidths=0)
    ax.scatter(pts[ng, 0], pts[ng, 1], s=0.8, c=np.clip(res.height[ng], 0, 4), cmap="viridis", linewidths=0)
    rm = res.track.rail_mask & sel
    ax.scatter(pts[rm, 0], pts[rm, 1], s=0.6, c="#e377c2", linewidths=0, label="rails")

    cor = res.corridor
    ax.add_patch(Polygon(cor.polygon(x_max, cor.half_width + cor.buffer), closed=True,
                         fc="#ff9f0e", alpha=0.08, ec="#ff9f0e", ls="--", lw=0.8, label="buffer"))
    ax.add_patch(Polygon(cor.polygon(x_max), closed=True, fc="#d62728", alpha=0.10, ec="#d62728", lw=1.0,
                         label="danger corridor"))
    xs = np.linspace(0, x_max, 200)
    ax.plot(xs, res.track.centre_y(xs), "k--", lw=0.6)
    s_stop = res.info["stopping_distance_m"]
    if s_stop <= x_max:
        ax.axvline(s_stop, color="#555", lw=0.8, ls=":")
        ax.text(s_stop, y_lim * 0.9, " stopping dist.", fontsize=7, color="#555")
    else:
        ax.text(x_max * 0.99, y_lim * 0.9, f"stopping distance {s_stop:.0f} m (beyond view)",
                fontsize=7, color="#555", ha="right")

    for a in res.alerts:
        if a.level == "GREEN" and a.zone == "outside" and not show_all:
            continue
        c = a.det.corners_bev
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=COLORS[a.level], lw=1.8))
        ax.text(c[:, 0].max() + 1, c[:, 1].max(), f"{a.det.label} {a.distance_m:.0f}m\n{a.level}",
                fontsize=7, color=COLORS[a.level], weight="bold")
    ax.set_xlim(0, x_max)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")
    ax.set_title(title or f"RailGuard - overall: {res.overall} | speed {res.info['speed_kmph']} km/h",
                 color=COLORS[res.overall], weight="bold")
    ax.legend(loc="lower left", fontsize=7, markerscale=8)
    if own_fig:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.tight_layout()
        if out_path:
            fig.savefig(out_path)
            plt.close(fig)
        return fig
    return ax


def show_3d(res):
    """Interactive 3D view (requires: pip install open3d)."""
    import open3d as o3d

    pts = res.points
    col = np.tile(np.array([[0.6, 0.6, 0.6]]), (len(pts), 1))
    col[~res.ground_mask] = [0.2, 0.4, 0.9]
    col[res.track.rail_mask] = [0.9, 0.2, 0.7]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[:, :3].astype(np.float64)))
    pcd.colors = o3d.utility.Vector3dVector(col)
    geoms = [pcd]
    rgb = {"RED": [1, 0, 0], "AMBER": [1, 0.6, 0], "GREEN": [0, 0.8, 0]}
    for a in res.alerts:
        x, y, z, dx, dy, dz, yaw = a.det.box
        ob = o3d.geometry.OrientedBoundingBox([x, y, z], o3d.geometry.get_rotation_matrix_from_xyz([0, 0, yaw]),
                                              [dx, dy, dz])
        ob.color = rgb[a.level]
        geoms.append(ob)
    o3d.visualization.draw_geometries(geoms)
