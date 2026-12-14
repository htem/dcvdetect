"""make_metrics_figure.py -- docs/metrics_exemplar.png: what the per-section DCV metrics measure.

One real DCV, measured by dcvdetect's own metrics code (the vendored export functions in
dcvdetect._upstream), with the regions and lines each column is computed from drawn on its EM:

  a  shape: the sub-pixel outline (the probability's iso-line at the model threshold), the
     binary instance mask's outline (the crop_ columns), the ellipse with the outline's second
     moments and its major and minor axes, and the circle of the same area (equivalent diameter).
  b  the binary regions of the intensity columns: core (mask eroded 2 px), shell (the rest of the
     mask) and ring (mask dilated 4 px, minus the mask and other DCVs), with their mean grey values.
  c  the regions of the appearance columns, by signed distance to the sub-pixel outline: core
     (16 nm or more inside), shell, ring (0-16 nm outside), halo (8-24 nm) and the cytoplasm
     reference band (16-48 nm), with their means over cyto_ref.
  d  the radial profile (mean grey value in 2 nm bins of signed distance, over cyto_ref) with
     edge_depth, membrane_thickness_nm, halo_extent_nm and edge_sharpness marked on it.

Data: public BANC EM from BossDB (no credentials; needs dcvdetect[cloud]), the DCV-rich cell body
of the walkthrough (docs/walkthrough.md): 7 sections of 768 x 768 px at 8 nm. Model: the default,
joint_fafb_banc_v1 with its BANC settings, on CPU (about a minute).

The DCV is chosen by a fixed rule, not by hand, for a typical dense-cored DCV: among each DCV's
representative section (is_rep_subpixel) with a closed outline, spanning at least 2 sections and
at least 64 px from the crop edge, keep those with area above the median, contrast_mean above the
median (the ring lighter than the vesicle), a binary core darker than its shell
(core_mean_intensity < shell_mean_intensity), dense_ratio <= 0.8 (the core clearly darker than
its ring) and eccentricity <= 0.7 (roughly round); take the candidate of median area. On this
crop 1,226 DCVs give one candidate. In BANC EM at 8 nm the binary shell holds the dark membrane,
so a core darker than the shell is rare (41 of 1,226 DCVs here) and mostly in small DCVs: an
upper-decile area threshold leaves no candidate in any quarter of this cell body, hence the
median. membrane_thickness_nm and halo_extent_nm are NaN for many DCVs (no lighter value inside
the dark band, as for most dense-cored DCVs); panel d says so when they are.
Every drawn region is recomputed from the same arrays and checked against the table's values
before drawing; the script stops if they disagree.

    uv run --with matplotlib python tools/make_metrics_figure.py [--out docs/metrics_exemplar.png]
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import dcvdetect
from dcvdetect._upstream import enriched as KMD
from dcvdetect._upstream import subpixel_geometry as SPG

BANC = (
    "precomputed://https://bossdb-open-data.s3.amazonaws.com/"
    "bates_phelps_kim_yang2025/banc/cns_001_alignment_aligned_v0"
)
ROI = (2026, 2033, 14944, 15712, 33744, 34512)  # z0 z1 y0 y1 x0 x1, BossDB voxels (45 x 8 x 8 nm)
HALF = 22  # crop half-width, 8 nm px (352 nm square)
NM = 8.0

COLOUR = {
    "outline": "#F2F2F2",
    "crop": "#F0B323",
    "major": "#1D4ED8",
    "minor": "#60A5FA",
    "equiv": "#E11D48",
    "core": "#C9791F",
    "shell": "#2E7D8F",
    "ring": "#7A5BA6",
    "halo": "#D946EF",
    "cyto": "#4C9F38",
    "ink": "#1A1A1A",
}


def choose(sections):
    """The rule in the module docstring; returns the chosen row's index."""
    rep = sections["is_rep_subpixel"].astype(bool) & sections["subpixel_ok"].astype(bool)
    x, y = sections["global_x_nm"] / NM, sections["global_y_nm"] / NM  # px from the crop's corner
    inner = (x > 64) & (x < ROI[5] - ROI[4] - 64) & (y > 64) & (y < ROI[3] - ROI[2] - 64)
    pool = rep & inner & (sections["n_slices"] >= 2)
    area = sections["area"]
    keep = (
        pool
        & (area > np.median(area[rep]))
        & (sections["contrast_mean"] > np.median(sections["contrast_mean"][rep]))
        & (sections["core_mean_intensity"] < sections["shell_mean_intensity"])
        & (sections["dense_ratio"] <= 0.8)
        & (sections["eccentricity"] <= 0.7)
    )
    candidates = np.flatnonzero(keep)
    if not len(candidates):
        raise SystemExit("no DCV passes the rule")
    by_area = candidates[np.argsort(area[candidates], kind="stable")]
    return int(by_area[(len(by_area) - 1) // 2]), int(keep.sum())


def profile(em, outline, other, nm_px):
    """The radial profile appearance() reduces to edge_depth etc. (same steps, kept for drawing)."""
    e = em.astype(np.float64)
    inside = SPG.polygon2mask(e.shape, outline)
    sd = np.where(
        inside, -(ndi.distance_transform_edt(inside) - 0.5), ndi.distance_transform_edt(~inside) - 0.5
    )
    sd = sd * nm_px
    ok = ~other
    cyt = ok & (sd >= 16) & (sd <= 48)
    ref = float(np.median(e[cyt]))
    lo, hi, st = SPG.PROFILE_NM
    edges = np.arange(lo, hi + st, st)
    mids = (edges[:-1] + edges[1:]) / 2
    b = np.digitize(sd, edges) - 1
    use = ok & (b >= 0) & (b < len(mids))
    cnt = np.bincount(b[use], minlength=len(mids))
    prof = np.bincount(b[use], weights=e[use], minlength=len(mids)) / np.maximum(cnt, 1)
    prof[cnt == 0] = np.nan
    prof = prof / ref
    f = np.isfinite(prof)
    prof = np.interp(mids, mids[f], prof[f], left=np.nan, right=np.nan)
    return mids, prof, sd, inside, ref


def main(out, cache=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    model = dcvdetect.load_model(name="joint_fafb_banc_v1", dataset="banc")
    if cache and Path(cache).exists():
        saved = np.load(cache)
        em, prob = saved["em"], saved["prob"]
    else:
        volume = model.open(BANC, None, ROI)
        em = np.asarray(volume.read(0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]))
        prob = model.predict(em, voxel_size_nm=(45, 8, 8))
        if cache:
            np.savez_compressed(cache, em=em, prob=prob)
    dcvs = model.segment(prob, em=em, voxel_size_nm=(45, 8, 8))
    m = dcvs.metrics
    i, n_pass = choose(m)
    row = m.row(i)
    gid, z = int(row["group_id"]), int(row["z"])
    print(
        f"{len(dcvs.table)} DCVs, {int(m['is_rep_subpixel'].sum())} representative sections; "
        f"{n_pass} pass the rule"
    )
    print(
        f"chosen: group_id {gid}, section {z}, BossDB voxel (z, y, x) = "
        f"({ROI[0] + z}, {ROI[2] + row['global_y_nm'] / NM:.0f}, {ROI[4] + row['global_x_nm'] / NM:.0f})"
    )

    # the section's masks on the 8 nm grid and the measuring window, exactly as enriched_rows
    # builds them: the 16 nm mask nearest-upsampled, other DCVs marked only inside the DCV's own
    # bounding box, and a window of that box plus CROP_PAD px
    k = KMD.PRED_STRIDE
    lab16 = np.asarray(dcvs.labels[z])
    own16 = lab16 == gid
    if ndi.label(own16)[1] != 1:
        raise SystemExit("the chosen DCV has two pieces in its section")
    sl = ndi.find_objects(own16.astype(int))[0]
    m16 = own16[sl]
    o16 = (lab16[sl] > 0) & ~m16
    up = lambda a: np.repeat(np.repeat(a, k, 0), k, 1)  # noqa: E731
    y0, x0 = sl[0].start * k, sl[1].start * k
    ya, yb = max(y0 - KMD.CROP_PAD, 0), min(y0 + k * m16.shape[0] + KMD.CROP_PAD, em.shape[1])
    xa, xb = max(x0 - KMD.CROP_PAD, 0), min(x0 + k * m16.shape[1] + KMD.CROP_PAD, em.shape[2])
    own_full = np.zeros(em.shape[1:], bool)
    other_full = np.zeros(em.shape[1:], bool)
    own_full[y0 : y0 + k * m16.shape[0], x0 : x0 + k * m16.shape[1]] = up(m16)
    other_full[y0 : y0 + k * m16.shape[0], x0 : x0 + k * m16.shape[1]] = up(o16)
    mwin = np.s_[ya:yb, xa:xb]
    mimg, mpr, mown, mother = em[z][mwin].astype(float), prob[z][mwin], own_full[mwin], other_full[mwin]

    shape = SPG.measure(mpr, mown, mother, model.threshold * 255.0, ero_px=KMD.ERO_ITER, return_outline=True)
    core_m = ndi.binary_erosion(mown, iterations=KMD.ERO_ITER)
    ring_m = ndi.binary_dilation(mown, iterations=KMD.DIL_ITER) & ~mown & ~mother
    ap = SPG.appearance(mimg, shape["outline"], mother, NM)
    mids, prof, msd, _, ref = profile(mimg, shape["outline"], mother, NM)

    # the display window (centred on the DCV) and every measured region pasted into it
    cy, cx = (int(round(v)) for v in np.argwhere(own_full).mean(0))
    dy, dx = cy - HALF, cx - HALF
    img = em[z][dy : dy + 2 * HALF, dx : dx + 2 * HALF].astype(float)

    def paste(a, fill=False):
        full = np.full(em.shape[1:], fill, dtype=a.dtype)
        full[mwin] = a
        return full[dy : dy + 2 * HALF, dx : dx + 2 * HALF]

    own, other = paste(mown), paste(mother)
    core_b, ring_b = paste(core_m), paste(ring_m)
    shell_b = own & ~core_b
    sd = paste(msd, np.nan)
    outline = shape["outline"] + [ya - dy, xa - dx]
    checks = {
        "area": shape["area"],
        "major_axis_length": shape["major_axis_length"],
        "core_mean_intensity": mimg[core_m].mean(),
        "shell_mean_intensity": mimg[mown & ~core_m].mean(),
        "ring_mean_intensity": mimg[ring_m].mean(),
        "mean_intensity": mimg[mown].mean(),
        "cyto_ref": ref,
        "edge_depth": ap["edge_depth"],
        "membrane_thickness_nm": ap["membrane_thickness_nm"],
        "halo_extent_nm": ap["halo_extent_nm"],
    }
    # the drawn regions must give the table's values
    for name, value in checks.items():
        if not np.isclose(value, row[name], rtol=1e-6, equal_nan=True):
            raise SystemExit(f"{name}: drawn {value} but the table says {row[name]}")

    def val(name, fmt="{:.2f}"):
        return fmt.format(float(row[name]))

    W, H = 7.6, 6.9
    fig = plt.figure(figsize=(W, H), dpi=150)
    side = 2.2  # EM panel side, inches
    axes = [fig.add_axes([(0.12 + j * 2.5) / W, 1 - (0.3 + side) / H, side / W, side / H]) for j in range(3)]
    vmin, vmax = np.percentile(em[z], [1, 99])

    def em_panel(ax, title):
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(title, fontsize=9, loc="left", pad=3)
        ax.plot([2, 2 + 100 / NM], [2 * HALF - 3] * 2, color="white", lw=2)  # 100 nm bar
        ax.text(2 + 50 / NM, 2 * HALF - 4.2, "100 nm", color="white", fontsize=6.5, ha="center", va="bottom")

    def overlay(ax, mask, colour, alpha=0.55):
        rgba = np.zeros(mask.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(colour)
        rgba[..., 3] = mask * alpha
        ax.imshow(rgba, interpolation="nearest")

    def key(ax, entries):
        for j, (kind, colour, text) in enumerate(entries):
            y = -0.075 - 0.1 * j
            if kind == "patch":
                ax.add_patch(
                    matplotlib.patches.Rectangle(
                        (0.0, y - 0.035),
                        0.07,
                        0.07,
                        transform=ax.transAxes,
                        color=colour,
                        alpha=0.8,
                        clip_on=False,
                        lw=0,
                    )
                )
            else:
                ax.plot(
                    [0.0, 0.07], [y, y], transform=ax.transAxes, color=colour, lw=1.6, ls=kind, clip_on=False
                )
            ax.text(
                0.1,
                y,
                text,
                transform=ax.transAxes,
                fontsize=7.2,
                va="center",
                ha="left",
                color=COLOUR["ink"],
            )

    # a: shape
    ax = axes[0]
    em_panel(ax, "a  shape: the outline")
    ax.contour(own.astype(float), levels=[0.5], colors=[COLOUR["crop"]], linewidths=0.9, linestyles=":")
    ax.plot(*np.vstack([outline, outline[:1]])[:, ::-1].T, color=COLOUR["outline"], lw=1.4)
    a_area, (r0, c0), (mxx, myy, mxy) = SPG._polygon_moments(outline)
    th = 0.5 * np.arctan2(2 * mxy, mxx - myy)  # major axis, in (row, col)
    semi = {"major": row["major_axis_length"] / 2, "minor": row["minor_axis_length"] / 2}
    for name, angle, ls in (("major", th, "-"), ("minor", th + np.pi / 2, "--")):
        dr, dc = semi[name] * np.cos(angle), semi[name] * np.sin(angle)
        ax.plot([c0 - dc, c0 + dc], [r0 - dr, r0 + dr], color=COLOUR[name], lw=1.5, ls=ls)
    t = np.linspace(0, 2 * np.pi, 200)
    u, v = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])  # (row, col) unit vectors
    ell = np.outer(semi["major"] * np.cos(t), u) + np.outer(semi["minor"] * np.sin(t), v) + [r0, c0]
    ax.plot(ell[:, 1], ell[:, 0], color=COLOUR["major"], lw=0.7, alpha=0.9)
    ax.add_patch(
        Circle((c0, r0), np.sqrt(a_area / np.pi), fill=False, ec=COLOUR["equiv"], lw=1.0, ls=(0, (1, 1.2)))
    )
    key(
        ax,
        [
            ("-", COLOUR["outline"], f"outline at p = {model.threshold:g}: area {val('area', '{:.0f}')} px²"),
            (":", COLOUR["crop"], f"binary mask (crop_area {val('crop_area', '{:.0f}')} px²)"),
            (
                (0, (1, 1.2)),
                COLOUR["equiv"],
                f"equivalent_diameter_area {row['equivalent_diameter_area'] * NM:.0f} nm",
            ),
            (
                "-",
                COLOUR["major"],
                f"moment ellipse; major_axis_length {row['major_axis_length'] * NM:.0f} nm",
            ),
            ("--", COLOUR["minor"], f"minor_axis_length {row['minor_axis_length'] * NM:.0f} nm"),
            ("-", "none", f"eccentricity {val('eccentricity')}, solidity {val('solidity')}"),
        ],
    )

    # b: binary regions
    ax = axes[1]
    em_panel(ax, "b  intensity: binary regions")
    for mask, name in ((ring_b, "ring"), (shell_b, "shell"), (core_b, "core")):
        overlay(ax, mask, COLOUR[name])
    key(
        ax,
        [
            ("patch", COLOUR["core"], f"core_mean_intensity {val('core_mean_intensity', '{:.0f}')}"),
            ("patch", COLOUR["shell"], f"shell_mean_intensity {val('shell_mean_intensity', '{:.0f}')}"),
            ("patch", COLOUR["ring"], f"ring_mean_intensity {val('ring_mean_intensity', '{:.0f}')}"),
            ("-", "none", f"mean_intensity {val('mean_intensity', '{:.0f}')} (core + shell)"),
            ("-", "none", f"contrast_mean {val('contrast_mean', '{:.0f}')} (ring - mean)"),
        ],
    )

    # c: outline regions
    ax = axes[2]
    em_panel(ax, "c  appearance: distance to outline")
    ok = ~other
    overlay(ax, ok & (sd >= 16) & (sd <= 48), COLOUR["cyto"], 0.35)
    overlay(ax, ok & (sd > 0) & (sd <= 16), COLOUR["ring"], 0.55)
    ax.contour(
        np.nan_to_num(sd, nan=1e3), levels=[8, 24], colors=[COLOUR["halo"]], linewidths=1.0, linestyles="--"
    )
    overlay(ax, ok & (sd > -16) & (sd <= 0), COLOUR["shell"], 0.5)
    overlay(ax, ok & (sd <= -16), COLOUR["core"], 0.6)
    ax.plot(*np.vstack([outline, outline[:1]])[:, ::-1].T, color=COLOUR["outline"], lw=0.8)
    key(
        ax,
        [
            ("patch", COLOUR["core"], f"core, ≤ -16 nm: cal_core {val('cal_core')}"),
            ("patch", COLOUR["shell"], f"shell, -16 to 0 nm: cal_shell {val('cal_shell')}"),
            ("patch", COLOUR["ring"], f"ring, 0 to 16 nm: cal_ring {val('cal_ring')}"),
            ("--", COLOUR["halo"], f"halo, 8 to 24 nm: cal_halo {val('cal_halo')}"),
            ("patch", COLOUR["cyto"], f"16 to 48 nm: cyto_ref {val('cyto_ref', '{:.0f}')} (median)"),
            ("-", "none", f"dense_ratio {val('dense_ratio')} (core / ring mean)"),
        ],
    )

    # d: radial profile
    ax = fig.add_axes([0.62 / W, 0.5 / H, 4.3 / W, 2.3 / H])
    ax.axhline(1.0, color=COLOUR["cyto"], lw=1, ls="--")
    ax.text(-23.5, 1.01, "cyto_ref (= 1)", color=COLOUR["cyto"], fontsize=7.5, ha="left", va="bottom")
    ax.axvline(0, color="0.6", lw=0.8)
    ax.text(0.4, 0.04, "outline", fontsize=7, color="0.4", transform=ax.get_xaxis_transform())
    ax.plot(mids, prof, "-o", color=COLOUR["ink"], ms=2.5, lw=1.2)
    w = (mids >= -12) & (mids <= 8) & np.isfinite(prof)
    i0 = np.flatnonzero(w)[np.nanargmin(prof[w])]
    depth = float(row["edge_depth"])
    ax.annotate(
        "",
        xy=(mids[i0], prof[i0]),
        xytext=(mids[i0], 1.0),
        arrowprops=dict(arrowstyle="<->", color=COLOUR["equiv"], lw=1.1),
    )
    ax.text(
        mids[i0] + 0.6,
        1 - 0.25 * depth,
        f"edge_depth {depth:.2f}",
        color=COLOUR["equiv"],
        fontsize=7.5,
        ha="left",
        va="center",
        bbox=dict(fc="white", ec="none", pad=0.5),
    )
    half = 1 - depth / 2
    if np.isfinite(row["membrane_thickness_nm"]):
        # the two half-depth crossings, as appearance() finds them
        def cross(step):
            j = i0
            while 0 <= j + step < len(mids) and prof[j + step] < half:
                j += step
            kk = j + step
            return mids[j] + (half - prof[j]) / (prof[kk] - prof[j]) * (mids[kk] - mids[j])

        a, b = cross(-1), cross(+1)
        ax.annotate(
            "",
            xy=(a, half),
            xytext=(b, half),
            arrowprops=dict(arrowstyle="<->", color=COLOUR["major"], lw=1.1),
        )
        ax.text(
            a,
            half + 0.015,
            f"membrane_thickness_nm {row['membrane_thickness_nm']:.0f}\n(width at half depth)",
            color=COLOUR["major"],
            fontsize=7.5,
            va="bottom",
            ha="left",
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    else:
        ax.axhline(half, color=COLOUR["major"], lw=0.8, ls=":")
        ax.text(
            0.98,
            0.04,
            "membrane_thickness_nm\nNaN on this DCV: no\nlighter value inside the\n"
            "dark band (dotted: half\nthe depth)",
            transform=ax.transAxes,
            color=COLOUR["major"],
            fontsize=7.5,
            ha="right",
            va="bottom",
        )
    if not np.isfinite(row["halo_extent_nm"]):
        ax.text(
            0.98,
            0.14,
            "halo_extent_nm: not measured on this DCV (NaN)",
            transform=ax.transAxes,
            color=COLOUR["halo"],
            fontsize=7.5,
            ha="right",
            va="top",
        )
    if np.isfinite(row["halo_extent_nm"]):
        h = float(row["halo_extent_nm"])
        ax.axvline(h, color=COLOUR["halo"], lw=1, ls=":")
        ax.text(
            h - 0.5,
            0.72,
            f"halo_extent_nm {h:.0f}\n(back within 10%\nof the depth)",
            color=COLOUR["halo"],
            fontsize=7.5,
            ha="right",
            va="top",
        )
    g = np.abs(np.diff(prof)) / 2.0
    gm = (mids[:-1] >= -12) & (mids[1:] <= 12) & np.isfinite(g)
    j = np.flatnonzero(gm)[np.nanargmax(g[gm])]
    ax.plot(mids[j : j + 2], prof[j : j + 2], color=COLOUR["minor"], lw=3, alpha=0.8, solid_capstyle="round")
    ax.text(
        mids[j] - 0.6,
        0.72,
        f"edge_sharpness {row['edge_sharpness']:.3f} per nm",
        color=COLOUR["minor"],
        fontsize=7.5,
        ha="right",
        va="top",
        bbox=dict(fc="white", ec="none", pad=0.5),
    )
    ax.set_xlim(-24, 24)
    ax.set_xlabel("signed distance to the outline (nm; inside negative)", fontsize=8)
    ax.set_ylabel("grey value / cyto_ref", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("d  radial profile across the edge (2 nm bins)", fontsize=9, loc="left", pad=3)

    # e: the rest of the row, as text
    ax = fig.add_axes([5.25 / W, 0.4 / H, 2.3 / W, 2.45 / H])
    ax.axis("off")
    lines = [
        ("inside the outline", None),
        ("core_fill", "{:.2f}"),
        ("core_gap_nm", "{:.1f}"),
        ("dark_frac", "{:.2f}"),
        ("membrane_frac", "{:.2f}"),
        ("core_cv", "{:.2f}"),
        ("grain_nm", "{:.0f}"),
        ("bimodality", "{:.2f}"),
        ("lacunarity", "{:.2f}"),
        ("detection", None),
        ("prob_mean", "{:.2f}"),
        ("diam_sensitivity", "{:.3f}"),
        ("n_slices", "{:.0f}"),
    ]
    y = 1.0
    for name, fmt in lines:
        if fmt is None:
            ax.text(0.04, y, name, fontsize=8, weight="bold", transform=ax.transAxes, va="top")
        else:
            ax.text(0.08, y, name, fontsize=7.5, family="monospace", transform=ax.transAxes, va="top")
            ax.text(
                0.92,
                y,
                fmt.format(float(row[name])),
                fontsize=7.5,
                transform=ax.transAxes,
                va="top",
                ha="right",
            )
        y -= 0.077
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for name in (
        "area",
        "equivalent_diameter_area",
        "major_axis_length",
        "minor_axis_length",
        "eccentricity",
        "solidity",
        "core_area",
        "mean_intensity",
        "core_mean_intensity",
        "shell_mean_intensity",
        "ring_mean_intensity",
        "contrast_mean",
        "cyto_ref",
        "cal_core",
        "cal_shell",
        "cal_ring",
        "cal_halo",
        "dense_ratio",
        "edge_depth",
        "membrane_thickness_nm",
        "halo_extent_nm",
        "edge_sharpness",
        "appearance_outline",
        "prob_mean",
    ):
        print(f"  {name} {row[name]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="docs/metrics_exemplar.png")
    parser.add_argument("--cache", help="an .npz to keep the EM and probability in, for re-drawing")
    args = parser.parse_args()
    main(args.out, args.cache)
