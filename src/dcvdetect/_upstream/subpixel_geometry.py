# GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.
# A byte-for-byte copy of htem/dcv-segmentation inference/pipeline/subpixel_geometry.py
# (sha256 in manifest.json). It measures the sub-pixel shape of each DCV section on the
# probability map, and the EM appearance columns of the published exports.
"""
subpixel_geometry.py
--------------------
Continuous (sub-pixel) shape metrics of one 2D DCV section, measured on the 8 nm probability
map instead of on the binary instance mask.

Why
---
The enriched metrics measure shape with skimage regionprops on the 16 nm instance mask,
nearest-upsampled to 8 nm. Upsampling a binary mask adds no information: every 16 nm pixel
becomes a 2 x 2 block, so area, diameter, perimeter, axis lengths and the eroded core still move
in 16 nm steps. A DCV is only ~5-8 such pixels across, so which step it lands on depends on
where its centre falls on the 16 nm grid ("crop phase"), not on the vesicle. Measured on the
analysis population (400,000 detections per dataset, 2026-11-11): the 4 nm crop origin's phase
on the coarse grid explains up to 16% of the variance of diameter, solidity and axis ratio, while
intensity metrics read from the EM are almost blind to it (<= 3%); and metric classes fitted on
these features come out almost pure in phase (e.g. one BANC class 100% one phase), with 88-100%
of a class at a single diameter value.

What
----
The 8 nm prediction carries the sub-pixel information the binary mask threw away. Here the
object's outline is the iso-line of the probability at the detection threshold, traced with
marching squares (skimage.measure.find_contours), which interpolates linearly between pixel
centres. Area, perimeter, centroid and second moments are exact functions of that polygon, so
they vary continuously as the vesicle moves against the grid.

The binary instance mask is used only to SELECT the object: the probability is kept inside the
own mask dilated by SELECT_MARGIN px and outside every other instance, so a neighbour that the
watershed split off cannot leak into the outline. Where two instances touch, the outline follows
that cut, which is the one place the result is still grid-limited.

Units are 8 nm px, as the columns they replace (area in px^2, lengths in px), so existing
filters (area 12-400, eccentricity < 0.82) keep their meaning.

From the EM at 4 nm (measure_em; BANC, whose EM is 4 nm and is only decimated to 8 nm for the
prediction): the outline is instead the iso-line of the Gaussian-smoothed (1 px) EM at half the
vesicle's contrast against the local cytoplasm, h = (ref + dark) / 2 (ref the median of an annulus
outside the vesicle, dark the 5th percentile inside the mask dilated 2 px), selected by the
instance mask the same way. This is the half-contrast edge of the vesicle in the image itself, at
4 nm, so it does not inherit the 8 nm prediction's own grid or the model's threshold. For a
light-cored vesicle the dark membrane is an annulus; the outer contour is taken, i.e. holes are
filled.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from skimage.measure import find_contours, points_in_poly
from skimage.draw import polygon2mask

SELECT_MARGIN = 2      # 8 nm px: one 16 nm pixel of slack around the own instance mask
CORE_SUPERSAMPLE = 8   # raster supersampling used only for the inset (core) area

# names of the shape columns this module measures; the binary-mask versions are kept as crop_<name>
SHAPE_COLUMNS = ("area", "perimeter", "equivalent_diameter_area", "major_axis_length",
                 "minor_axis_length", "eccentricity", "solidity", "core_area",
                 "convexity", "shape_residual", "diam_sensitivity")
# convexity: convex-hull perimeter / perimeter (1 for a convex outline, lower when lumpy or notched).
# shape_residual: RMS radial distance of the outline from the ellipse with the same second moments, over the
#   equivalent radius (0 for an exact ellipse; merged, dented or squashed objects score higher).
# diam_sensitivity: (diameter at SENS_LO x level - diameter at SENS_HI x level) / diameter, i.e. how far the
#   size moves when the threshold moves (0.7 vs 0.9 for the 0.8 probability threshold): a soft edge gives an
#   uncertain size. Positive; NaN when either alternative outline is missing.
SENS_LO, SENS_HI = 0.875, 1.125
# detection confidence, from the 8 nm probability (0-1) over the object's own instance mask
CONFIDENCE_COLUMNS = ("prob_max", "prob_mean")


try:
    from shapely.geometry import Polygon as _Polygon
except ImportError:                                     # pragma: no cover
    _Polygon = None
    import warnings
    warnings.warn("subpixel_geometry: shapely is not installed; core_area falls back to a supersampled raster "
                  "(1 nm), about 5x slower and accurate to ~1 nm^2 per pixel of outline")


def _inset_area(c, d, px_scale):
    """area of the polygon c inset by d px: exact (shapely buffer) or, without shapely, from a raster
    supersampled to ~1 nm"""
    if _Polygon is not None:
        g = _Polygon(c)
        if not g.is_valid:
            g = g.buffer(0)
        return float(g.buffer(-d).area)
    s = max(2, CORE_SUPERSAMPLE // px_scale)
    lo = np.floor(c.min(0)) - 1
    shp = (np.ceil(c.max(0) - lo).astype(int) + 2) * s
    m = polygon2mask(tuple(shp), (c - lo) * s)
    return float((ndi.distance_transform_edt(m) > d * s).sum()) / (s * s)


def _simple(c):
    """the contour as a SIMPLE polygon (no closing vertex). A marching-squares contour can touch or cross itself
    where the iso-line pinches (a dark membrane meeting a neighbour), and the shoelace sums of a self-crossing
    outline subtract the crossed loop: area and moments come out far too small. The repaired outline is the
    exterior of the largest piece of shapely's make_valid; without shapely the contour is used as traced."""
    c = c[:-1] if np.allclose(c[0], c[-1]) else c
    if _Polygon is None or len(c) < 4:
        return c
    g = _Polygon(c)
    if g.is_valid:
        return c
    from shapely.validation import make_valid
    parts = [p for p in getattr(make_valid(g), "geoms", [make_valid(g)]) if p.geom_type == "Polygon"]
    if not parts:
        return c
    return np.asarray(max(parts, key=lambda p: p.area).exterior.coords)[:-1]


def _polygon_moments(xy):
    """area, centroid and central second moments of a simple polygon (vertices in order)."""
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2.0
    if a == 0:
        return 0.0, (np.nan, np.nan), (np.nan, np.nan, np.nan)
    cx = ((x + x1) * cr).sum() / (6 * a)
    cy = ((y + y1) * cr).sum() / (6 * a)
    sxx = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12.0      # integral of x^2 over the polygon
    syy = ((y * y + y * y1 + y1 * y1) * cr).sum() / 12.0
    sxy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / 24.0
    # central moments per unit area (signs cancel for clockwise polygons)
    mxx = sxx / a - cx * cx
    myy = syy / a - cy * cy
    mxy = sxy / a - cx * cy
    return abs(a), (cx, cy), (mxx, myy, mxy)


def _pick(q, level, oc):
    """the closed contour of q at level that contains oc (else the largest), simplified; None if none"""
    contours = [c for c in find_contours(q, level) if len(c) >= 4 and np.allclose(c[0], c[-1])]
    if not contours:
        return None
    inside = [c for c in contours if points_in_poly(oc[None, :], c)[0]]
    cands = [_simple(c) for c in (inside if inside else contours)]
    return max(cands, key=lambda c: _polygon_moments(c)[0])


def _ellipse_residual(c, centre, l1, l2, mxx, myy, mxy):
    """RMS radial distance of outline c from the moment-matched ellipse, over the equivalent radius"""
    if not (l1 > 0 and l2 > 0):
        return np.nan
    th = 0.5 * np.arctan2(2 * mxy, mxx - myy)                 # major-axis direction
    d = c - np.asarray(centre)
    u = d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th); v = -d[:, 0] * np.sin(th) + d[:, 1] * np.cos(th)
    a, b = 2 * np.sqrt(l1), 2 * np.sqrt(l2)                   # semi-axes of the moment-matched ellipse
    r = np.hypot(u, v); phi = np.arctan2(v, u)
    re = 1.0 / np.sqrt((np.cos(phi) / a) ** 2 + (np.sin(phi) / b) ** 2)
    return float(np.sqrt(np.mean((r - re) ** 2)) / np.sqrt(a * b))


def confidence(prob, own, other, full=255.0):
    """prob_max, prob_mean (0-1) of the probability over the object's own instance mask"""
    m = own & ~other
    if not m.any():
        return {k: np.nan for k in CONFIDENCE_COLUMNS}
    v = prob[m].astype(np.float64) / full
    return {"prob_max": float(v.max()), "prob_mean": float(v.mean())}


def nan_shape():
    return {k: np.nan for k in SHAPE_COLUMNS} | {"subpixel_ok": False}


def measure(prob, own, other, level, ero_px=2, px_scale=1, return_outline=False):
    """Continuous shape of one object.

    prob   2D probability (any scale; `level` in the same scale), 8 nm grid
    own    2D bool, the object's instance mask on the same grid (selector only)
    other  2D bool, every other instance on the same grid
    level  the detection threshold (e.g. 0.8, or 204 for uint8)
    ero_px the core inset, in 8 nm px (the enriched metrics erode by 2)
    px_scale  input px per 8 nm px (1 for the 8 nm grid, 2 for 4 nm); results are in 8 nm px

    Returns the SHAPE_COLUMNS in 8 nm px units, plus subpixel_ok (False, with NaNs, when no
    closed outline encloses the object).
    """
    if not own.any():
        return nan_shape()
    region = ndi.binary_dilation(own, iterations=SELECT_MARGIN * px_scale) & ~other
    q = np.where(region, prob.astype(np.float64), 0.0)
    q = np.pad(q, 1)                                    # a zero border closes every contour
    oc = np.argwhere(own).mean(0) + 1                   # own centroid, in padded coordinates
    c = _pick(q, level, oc)
    if c is None:
        return nan_shape()
    a, centre, (mxx, myy, mxy) = _polygon_moments(c)
    if a <= 0:
        return nan_shape()
    seg = np.diff(np.vstack([c, c[:1]]), axis=0)
    perim = float(np.sqrt((seg ** 2).sum(1)).sum())
    tr, det = mxx + myy, mxx * myy - mxy * mxy
    disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 0.0)
    try:
        ch = ConvexHull(c); hull, hull_perim = ch.volume, ch.area     # 2D: .volume is the area, .area the perimeter
    except Exception:                                   # degenerate (collinear) outline
        hull = hull_perim = np.nan
    resid = _ellipse_residual(c, centre, l1, l2, mxx, myy, mxy)
    dd = []
    for f in (SENS_LO, SENS_HI):                        # the same object at a looser and a stricter level
        ca = _pick(q, f * level, oc)
        aa = _polygon_moments(ca)[0] if ca is not None else 0.0
        dd.append(np.sqrt(4 * aa / np.pi) if aa > 0 else np.nan)
    sens = float((dd[0] - dd[1]) / np.sqrt(4 * a / np.pi))
    core = _inset_area(c, ero_px * px_scale, px_scale)
    k = float(px_scale)                                  # to 8 nm px: lengths / k, areas / k^2
    a, perim, core, l1, l2, hull = a / k ** 2, perim / k, core / k ** 2, l1 / k ** 2, l2 / k ** 2, hull / k ** 2
    return {
        "area": float(a),
        "perimeter": perim,
        "equivalent_diameter_area": float(np.sqrt(4 * a / np.pi)),
        # regionprops convention: 4 sqrt(eigenvalue) of the region's coordinate covariance
        "major_axis_length": float(4 * np.sqrt(l1)),
        "minor_axis_length": float(4 * np.sqrt(l2)),
        "eccentricity": float(np.sqrt(1 - l2 / l1)) if l1 > 0 else np.nan,
        "solidity": float(a / hull) if hull and hull == hull else np.nan,
        "core_area": core,
        "convexity": float(hull_perim / (perim * k)) if hull_perim == hull_perim and perim > 0 else np.nan,
        "shape_residual": resid,
        "diam_sensitivity": sens,
        "subpixel_ok": True,
    } | ({"outline": c - 1} if return_outline else {})


def measure_em(em, own, other, ero_px=2, px_scale=2, sigma=1.0, return_outline=False):
    """Continuous shape from the EM itself (see the module docstring). em, own, other on the EM's
    grid (4 nm: px_scale 2). Returns measure()'s columns in 8 nm px, or NaNs when the vesicle has
    no contrast against its surround.

    A light-cored vesicle's dark membrane is a ring, often with a gap where it is faint. The half-contrast
    line would then trace the RING (out around the outside, back through the gap, round the inside), a
    valid but C-shaped polygon whose area is only the membrane's. So the dark region is closed by GAP_CLOSE
    nm and its holes filled, and the signal is raised above the level inside the filled lumen before tracing:
    the outline is the vesicle's outer edge, sub-pixel everywhere except across a closed gap."""
    if not own.any():
        return nan_shape()
    es = ndi.gaussian_filter(em.astype(np.float64), sigma)
    near = ndi.binary_dilation(own, iterations=2 * px_scale)
    ann = ndi.binary_dilation(own, iterations=6 * px_scale) & ~near & ~other
    inner = ndi.binary_dilation(own, iterations=px_scale) & ~other
    if ann.sum() < 8 or not inner.any():
        return nan_shape()
    ref, dark = float(np.median(es[ann])), float(np.percentile(es[inner], 5))
    if not ref > dark:
        return nan_shape()
    sig, lvl = ref - es, 0.5 * (ref - dark)
    region = ndi.binary_dilation(own, iterations=SELECT_MARGIN * px_scale) & ~other
    d = (sig >= lvl) & region
    lab, _ = ndi.label(d)
    keep = np.unique(lab[own & d]); keep = keep[keep > 0]
    if len(keep):
        d = np.isin(lab, keep)
        r = max(1, int(round(GAP_CLOSE / (8.0 / px_scale))))
        # the instance mask covers the whole vesicle, lumen included: its interior (eroded by one 16 nm px, so
        # the coarse mask edge cannot set the outline) is filled with the dark region, gaps closed by GAP_CLOSE
        interior = ndi.binary_erosion(own, iterations=2 * px_scale)
        filled = ndi.binary_fill_holes(ndi.binary_closing(d | interior, structure=_disk(r), iterations=1)) & region
        sig = np.where(filled & (sig < SENS_HI * lvl), (SENS_HI + 0.05) * lvl, sig)   # lvl > 0; above every level measure() traces
    return measure(sig, own, other, lvl, ero_px=ero_px, px_scale=px_scale, return_outline=return_outline)


GAP_CLOSE = 8.0     # nm: membrane gaps closed before the lumen is filled


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


# ---- appearance, measured against the outline and the local cytoplasm -----------------------------
APPEARANCE_COLUMNS = ("cyto_ref", "cyto_ref_sd", "cal_mean", "cal_p10", "cal_p90", "cal_core", "cal_shell", "cal_ring",
                      "cal_halo", "dense_ratio", "edge_depth", "membrane_thickness_nm", "edge_sharpness",
                      "halo_extent_nm", "core_cv", "spot_density", "hf_fraction", "dark_frac", "core_offset",
                      "core_fill", "core_gap_nm", "membrane_frac",
                      "grain_nm", "grain_strength", "core_coherence", "core_coherence_rel", "cal_skew", "bimodality",
                      "lacunarity")
GRAIN_SIGMA_PX = (1.0, 1.41, 2.0, 2.83)            # Laplacian-of-Gaussian scales (EM px) searched for the grain size
LACUNARITY_BOX_NM = 12.0
APPEARANCE_MARGIN_NM = 72.0       # crop margin around the outline: 48 nm reference annulus + 24 nm for the filters
PROFILE_NM = (-24.0, 24.0, 2.0)          # radial profile: signed distance to the outline, inside negative


def nan_appearance():
    return {k: np.nan for k in APPEARANCE_COLUMNS}


def appearance(em, outline, other, nm_px):
    """Intensity, membrane, halo and granularity of one section, against its sub-pixel outline and the local
    cytoplasm. em: raw EM on its grid; outline: the polygon in that grid's px (row, col); other: other instances
    on that grid (excluded from every region); nm_px: nm per EM px (4 for BANC, 8 for FAFB).

    Regions, by signed distance to the outline (inside negative): core <= -16 nm; shell -16 to 0; ring 0 to 16;
    halo 8 to 24; cytoplasm reference ("cyto_ref") the median over 16 to 48 nm outside (cyto_ref_sd its
    1.4826 MAD). cal_<region> = region mean / cyto_ref (cal_p10, cal_p90 over the inside). dense_ratio = core
    mean / ring mean (dense core < 1). Radial profile in 2 nm bins from -24 to +24 nm: edge_depth = 1 - its
    minimum within -12..+8 nm / cyto_ref; membrane_thickness_nm = width of the dark band around that minimum
    at half its depth (linear interpolation; NaN when that minimum is not a band with lighter values on both sides,
    as for most dense-cored vesicles, whose darkest point is the core); edge_sharpness = steepest slope within +-12 nm over the depth,
    per nm; halo_extent_nm = first distance outside the minimum where the profile is back within 10% of the
    depth of cyto_ref. Inside the core (or the inside inset by 4 nm when the core is empty): core_cv = sd /
    mean; spot_density = dark local minima of a band-pass (Gaussian 4 nm minus 8 nm) deeper than half the
    band-passed sd, per 1,000 nm^2; hf_fraction = variance of (EM - its 4 nm Gaussian) over the EM's variance;
    dark_frac = share of inside px darker than halfway from cyto_ref to the inside's 5th percentile (sparsity
    of the densities). core_offset = distance from the darkness-weighted centre to the outline's centroid,
    over the equivalent radius.

    Inner halo: the dense core is the largest connected set of inside px at least 8 nm in from the outline (clear
    of the membrane) that are darker than halfway from cyto_ref to the inside's 5th percentile, holes filled;
    core_fill = its area / the inside's area (0 when there is none); core_gap_nm = equivalent radius of the inside
    minus that of the core, i.e. the mean width of the pale gap plus membrane between core and outline (NaN with
    no core). membrane_frac: the boundary band (-8 to +4 nm) is split into angular sectors about the outline's
    centre (16 at 4 nm, 8 at 8 nm); the share of sectors whose band mean is darker than cyto_ref by both half
    edge_depth and one cyto_ref_sd, i.e. how continuous the dark edge is around the vesicle.

    Texture, inside the core (as for core_cv). Filters run on a copy of the EM in which every px outside the
    region is set to the region's mean, so the membrane and the outline's edge cannot enter. grain_nm: the size
    of the core's dark/light grains, 2 sqrt(2) sigma at the scale-normalised Laplacian-of-Gaussian scale
    (GRAIN_SIGMA_PX) with the most energy (variance over the core), refined by a parabola in log sigma (white
    noise smoothed at s peaks at sigma = sqrt(2) s; the searched range is 11-32 nm at 4 nm, 23-64 nm at 8 nm,
    and a value at either end means the grain is at or beyond it; grains approaching the core's own size are
    underestimated); grain_strength = that energy over the
    same scale's energy in the cytoplasm, so section noise and contrast cancel (1 = no more texture than the
    cytoplasm). core_coherence: (l1 - l2) / (l1 + l2) of the structure tensor (gradients at 1 px) summed over the
    core, 0 for isotropic texture, 1 for parallel stripes; core_coherence_rel = that minus the same over as many
    cytoplasm px (those nearest the outline), since a small region is never exactly 0. cal_skew: skewness of the
    lumen's px (inside, at least 8 nm in from the outline, clear of the membrane; negative = a dark minority, e.g. a compact dense core in a pale lumen). bimodality:
    Otsu's between-class share of the lumen's variance (1 = two clean levels; 2/pi = 0.64 for a single
    Gaussian level, so values near 0.64 mean one level plus noise). lacunarity: gliding-box
    lacunarity of the darkness (cyto_ref - EM, floored at 0) in LACUNARITY_BOX_NM boxes (at least 2 px) lying wholly in the lumen,
    E[M^2] / E[M]^2 (1 = evenly spread density; higher = clumped, gappy). cal_skew, bimodality and lacunarity are
    unchanged by brightness and contrast, so need no cytoplasm normalisation."""
    out = nan_appearance()
    if outline is None or len(outline) < 4:
        return out
    # work in a crop: the outline's box plus APPEARANCE_MARGIN_NM (the 48 nm cytoplasm reference plus room for the
    # widest filter), so every value is the same as on the full window but the filters touch ~4x fewer px
    mg = int(np.ceil(APPEARANCE_MARGIN_NM / nm_px))
    r0, c0 = np.maximum(np.floor(outline.min(0)).astype(int) - mg, 0)
    r1, c1 = np.minimum(np.ceil(outline.max(0)).astype(int) + mg + 1, em.shape)
    em, other, outline = em[r0:r1, c0:c1], other[r0:r1, c0:c1], outline - [r0, c0]
    e = em.astype(np.float64)
    inside = polygon2mask(e.shape, outline)
    if inside.sum() < 4:
        return out
    # signed nm from pixel CENTRES to the outline (inside negative): a pixel next to the edge is half a pixel from it
    sd = np.where(inside, -(ndi.distance_transform_edt(inside) - 0.5), ndi.distance_transform_edt(~inside) - 0.5) * nm_px
    ok = ~other
    def mean(m):
        m = m & ok
        return float(e[m].mean()) if m.any() else np.nan
    cyt = ok & (sd >= 16) & (sd <= 48)
    if cyt.sum() < 8:
        return out
    ref = float(np.median(e[cyt])); refsd = float(1.4826 * np.median(np.abs(e[cyt] - ref)))
    if not ref > 0:
        return out
    core, shell, ring, halo = sd <= -16, (sd > -16) & (sd <= 0), (sd > 0) & (sd <= 16), (sd > 8) & (sd <= 24)
    vi = e[inside & ok]
    out.update(cyto_ref=ref, cyto_ref_sd=refsd, cal_mean=float(vi.mean()) / ref, cal_p10=float(np.percentile(vi, 10)) / ref,
               cal_p90=float(np.percentile(vi, 90)) / ref, cal_core=mean(core) / ref, cal_shell=mean(shell) / ref,
               cal_ring=mean(ring) / ref, cal_halo=mean(halo) / ref)
    mr = mean(ring)
    out["dense_ratio"] = mean(core) / mr if (core & ok).any() and mr > 0 else np.nan   # mr 0: blank EM (missing data)
    # radial profile
    lo, hi, st = PROFILE_NM
    edges = np.arange(lo, hi + st, st); mids = (edges[:-1] + edges[1:]) / 2
    b = np.digitize(sd, edges) - 1; use = ok & (b >= 0) & (b < len(mids))
    cnt = np.bincount(b[use], minlength=len(mids)); prof = np.bincount(b[use], weights=e[use], minlength=len(mids)) / np.maximum(cnt, 1)
    prof[cnt == 0] = np.nan; prof = prof / ref
    f = np.isfinite(prof)                                 # bins no pixel centre falls in (coarse grids): interpolated
    if f.sum() >= 2:
        prof = np.interp(mids, mids[f], prof[f], left=np.nan, right=np.nan)
    w = (mids >= -12) & (mids <= 8) & np.isfinite(prof)
    if w.any():
        i0 = np.flatnonzero(w)[np.nanargmin(prof[w])]; pmin = prof[i0]; depth = 1 - pmin
        out["edge_depth"] = float(depth)
        if depth > 0:
            half = 1 - depth / 2
            def cross(step):
                j = i0
                while 0 <= j + step < len(mids) and np.isfinite(prof[j + step]) and prof[j + step] < half:
                    j += step
                k = j + step
                if not (0 <= k < len(mids)) or not np.isfinite(prof[k]):
                    return np.nan
                return mids[j] + (half - prof[j]) / (prof[k] - prof[j]) * (mids[k] - mids[j])
            a, z = cross(-1), cross(+1)
            out["membrane_thickness_nm"] = float(z - a) if np.isfinite(a) and np.isfinite(z) else np.nan
            g = np.abs(np.diff(prof)) / st; gm = (mids[:-1] >= -12) & (mids[1:] <= 12) & np.isfinite(g)
            out["edge_sharpness"] = float(np.nanmax(g[gm]) / depth) if gm.any() else np.nan
            back = np.flatnonzero((np.arange(len(mids)) > i0) & np.isfinite(prof) & (prof >= 1 - 0.1 * depth))
            out["halo_extent_nm"] = float(mids[back[0]]) if len(back) else np.nan
    # granularity and sparsity
    cm = core & ok
    if cm.sum() < 6:
        cm = (sd <= -4) & ok
    if cm.sum() >= 6:
        vc = e[cm]; out["core_cv"] = float(vc.std() / vc.mean()) if vc.mean() > 0 else np.nan
        s1, s2 = 4.0 / nm_px, 8.0 / nm_px
        bp = ndi.gaussian_filter(e, s1) - ndi.gaussian_filter(e, s2)
        thr = 0.5 * float(bp[cm].std())
        mins = (bp == ndi.minimum_filter(bp, size=3)) & (bp < -thr) & cm
        out["spot_density"] = float(mins.sum()) / (cm.sum() * nm_px * nm_px) * 1000.0
        hf = e - ndi.gaussian_filter(e, 4.0 / nm_px)
        out["hf_fraction"] = float(hf[cm].var() / vc.var()) if vc.var() > 0 else np.nan
    if cm.sum() >= 6:                                     # texture
        cyt_ok = cyt & ok
        def fill(m):                                      # the EM with everything outside m set to m's mean
            return np.where(m, e, float(e[m].mean()))
        ec_img, ey_img = fill(cm), fill(cyt_ok)
        best = []
        for s in GRAIN_SIGMA_PX:
            best.append((s * nm_px, float((s * s * ndi.gaussian_laplace(ec_img, s))[cm].var()),
                         float((s * s * ndi.gaussian_laplace(ey_img, s))[cyt_ok].var())))
        if len(best) >= 2:
            ecs = np.array([b[1] for b in best]); j = int(np.argmax(ecs)); ls = np.log([b[0] for b in best])
            lj = ls[j]
            if 0 < j < len(best) - 1:                     # parabola through the peak and its neighbours, in log sigma
                y0, y1, y2 = ecs[j - 1], ecs[j], ecs[j + 1]; den = y0 - 2 * y1 + y2
                if den < 0:
                    t = 0.5 * (y0 - y2) / den
                    lj = ls[j] + t * (ls[j + 1] - ls[j] if t > 0 else ls[j] - ls[j - 1])
            out["grain_nm"] = float(2 * np.sqrt(2) * np.exp(lj))
            out["grain_strength"] = float(best[j][1] / best[j][2]) if best[j][2] > 0 else np.nan
        def coh(m):
            gy, gx = np.gradient(ndi.gaussian_filter(fill(m), 1.0))
            jxx, jyy, jxy = (gx[m] ** 2).sum(), (gy[m] ** 2).sum(), (gx[m] * gy[m]).sum()
            tr = jxx + jyy
            return float(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / tr) if tr > 0 else np.nan
        out["core_coherence"] = coh(cm)
        ci = np.flatnonzero(cyt_ok.ravel())
        if len(ci) >= cm.sum():
            near = np.zeros(e.size, bool); near[ci[np.argsort(sd.ravel()[ci], kind="stable")[:int(cm.sum())]]] = True
            out["core_coherence_rel"] = out["core_coherence"] - coh(near.reshape(e.shape))
    lum = inside & ok & (sd <= -8)
    vl = e[lum]
    if len(vl) >= 6 and vl.std() > 0:
        z = (vl - vl.mean()) / vl.std(); out["cal_skew"] = float((z ** 3).mean())
        sv = np.sort(vl); n = len(sv); cs = np.cumsum(sv); w0 = np.arange(1, n) / n
        m0 = cs[:-1] / np.arange(1, n); m1 = (cs[-1] - cs[:-1]) / (n - np.arange(1, n))
        out["bimodality"] = float(np.max(w0 * (1 - w0) * (m0 - m1) ** 2) / vl.var())
    bx = max(2, int(round(LACUNARITY_BOX_NM / nm_px)))
    full = ndi.uniform_filter(lum.astype(float), bx, mode="constant") > 0.999
    if full.sum() >= 3:
        M = ndi.uniform_filter(np.clip(ref - e, 0, None) * lum, bx, mode="constant")[full]
        out["lacunarity"] = float((M ** 2).mean() / M.mean() ** 2) if M.mean() > 0 else np.nan
    dk = float(np.percentile(vi, 5))
    out["dark_frac"] = float((vi <= 0.5 * (ref + dk)).mean()) if ref > dk else np.nan
    if ref > dk:                                          # inner halo
        lab, nl = ndi.label((e <= 0.5 * (ref + dk)) & inside & ok & (sd <= -8))
        if nl:
            big = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
            ca = float(ndi.binary_fill_holes(big).sum()); ia = float(inside.sum())
            out["core_fill"] = ca / ia
            out["core_gap_nm"] = float((np.sqrt(ia) - np.sqrt(ca)) / np.sqrt(np.pi) * nm_px)
        else:
            out["core_fill"] = 0.0
    if np.isfinite(out["edge_depth"]) and out["edge_depth"] > 0:   # membrane continuity
        band = ok & (sd >= -8) & (sd <= 4)
        yy, xx = np.nonzero(inside); oy, ox = yy.mean(), xx.mean()
        by, bx = np.nonzero(band)
        ns = 16 if nm_px <= 4 else 8
        sec = ((np.arctan2(by - oy, bx - ox) + np.pi) / (2 * np.pi) * ns).astype(int) % ns
        cnt = np.bincount(sec, minlength=ns); sm = np.bincount(sec, weights=e[by, bx], minlength=ns)
        have = cnt > 0
        if have.sum() >= ns // 2:
            need = ref * (1 - max(0.5 * out["edge_depth"], refsd / ref))
            out["membrane_frac"] = float(((sm[have] / cnt[have]) <= need).mean())
    wgt = np.clip(ref - e, 0, None) * (inside & ok)
    if wgt.sum() > 0:
        yy, xx = np.nonzero(inside)
        cy, cx = (np.argwhere(inside & ok) * wgt[inside & ok][:, None]).sum(0) / wgt.sum()
        oy, ox = yy.mean(), xx.mean()
        out["core_offset"] = float(np.hypot(cy - oy, cx - ox) / np.sqrt(inside.sum() / np.pi))
    return out


def merge_row(row, binary_shape, continuous):
    """Write the continuous shape under the canonical names and keep the binary-mask values as
    crop_<name>, so a reader that wants the old numbers still finds them."""
    for k in SHAPE_COLUMNS:
        if k in binary_shape:
            row[f"crop_{k}"] = binary_shape[k]
        row[k] = continuous[k]
    row["subpixel_ok"] = continuous["subpixel_ok"]
    return row
