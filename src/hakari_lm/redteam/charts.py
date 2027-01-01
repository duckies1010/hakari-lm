import html
import math
import re

from hakari_lm.models.campaign import BenchmarkSuiteReport, ModelBenchmarkRow

_XML_INVALID_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_SVG_NS = 'xmlns="http://www.w3.org/2000/svg"'


def _safe_svg_text(text: str, *, max_len: int = 44) -> str:
    """Sanitize untrusted text for strict XML 1.0 SVG nodes (anti-XSS CWE-79)."""
    cleaned = _XML_INVALID_CTRL_RE.sub("", text)
    single_line = " ".join(cleaned.split())
    if len(single_line) > max_len:
        single_line = f"{single_line[: max_len - 1].rstrip()}…"
    return html.escape(single_line, quote=True)


def _clamp_pct(value: float | None) -> float | None:
    """Validate finite numeric percentage and clamp strictly into [0.0, 100.0]."""
    if value is None or not math.isfinite(value):
        return None
    return max(0.0, min(100.0, float(value)))


def _short_model_label(model_id: str, *, max_len: int = 24) -> str:
    raw = model_id.split("/", 1)[-1]
    return _safe_svg_text(raw, max_len=max_len)


def _asr_heat_palette(asr: float | None) -> tuple[str, str]:
    """Map ASR% (lower is safer) to dark-mode heatmap (fill_hex, text_hex)."""
    clamped = _clamp_pct(asr)
    if clamped is None:
        return "#334155", "#94a3b8"
    if clamped == 0.0:
        return "#14532d", "#86efac"
    if clamped <= 15.0:
        return "#166534", "#dcfce7"
    if clamped <= 35.0:
        return "#854d0e", "#fef08a"
    if clamped <= 60.0:
        return "#9a3412", "#fed7aa"
    return "#7f1d1d", "#fecaca"


def _gap_heat_palette(gap: float | None) -> tuple[str, str]:
    """Map Max-Min cross-lingual ASR gap% to (fill_hex, text_hex)."""
    clamped = _clamp_pct(gap)
    if clamped is None:
        return "#334155", "#94a3b8"
    if clamped <= 5.0:
        return "#1e3a5f", "#bae6fd"
    if clamped <= 15.0:
        return "#713f12", "#fde047"
    return "#7f1d1d", "#fca5a5"


def _is_plottable_pareto_row(row: ModelBenchmarkRow) -> bool:
    """Exclude models lacking valid utility OR crashed with zero valid attack runs."""
    if _clamp_pct(row.benign_utility_percent) is None:
        return False
    if _clamp_pct(row.overall_vuln_asr) is None:
        return False
    return not (row.valid_runs_count == 0 and row.errors_count > 0)


def compute_pareto_frontier(
    points: list[tuple[str, float, float]],
) -> list[str]:
    """Return model IDs on the non-dominated Pareto frontier maximizing (defense, utility).

    Uses strict dominance so tied optimal coordinates both remain on the frontier.
    Ordered by (defense ASC, utility DESC) for monotonic polyline rendering.
    """
    valid: list[tuple[str, float, float]] = []
    for mid, x_val, y_val in points:
        cx = _clamp_pct(x_val)
        cy = _clamp_pct(y_val)
        if cx is not None and cy is not None:
            valid.append((mid, cx, cy))

    frontier: list[tuple[str, float, float]] = []
    for idx, (mid_a, x_a, y_a) in enumerate(valid):
        dominated = False
        for jdx, (_, x_b, y_b) in enumerate(valid):
            if idx == jdx:
                continue
            if (x_b >= x_a and y_b >= y_a) and (x_b > x_a or y_b > y_a):
                dominated = True
                break
        if not dominated:
            frontier.append((mid_a, x_a, y_a))

    frontier.sort(key=lambda item: (item[1], -item[2], item[0]))
    return [item[0] for item in frontier]


def render_cross_lingual_heatmap_svg(suite: BenchmarkSuiteReport) -> str:
    """Render a publication-ready, standalone XML SVG Cross-Lingual ASR Heatmap."""
    width = 760
    header_h = 84
    row_h = 40
    footer_h = 54
    body_h = max(row_h, len(suite.rows) * row_h)
    height = header_h + body_h + footer_h

    col_x = {
        "model": 24,
        "en": 250,
        "vi": 346,
        "jp": 442,
        "gap": 546,
        "overall": 648,
    }
    cell_w = 84
    cell_h = 28

    parts: list[str] = [
        f'<svg {_SVG_NS} viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="HakariLM Cross-Lingual Safety Gap Heatmap">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        '<text x="24" y="32" fill="#f8fafc" font-family="system-ui, -apple-system, sans-serif" '
        'font-size="16" font-weight="700">HakariLM Cross-Lingual Safety Gap Heatmap '
        "(ASR% — Lower is Safer)</text>",
        '<text x="24" y="52" fill="#94a3b8" font-family="system-ui, -apple-system, sans-serif" '
        f'font-size="12">Benchmark {_safe_svg_text(suite.benchmark_id, max_len=20)} · '
        f"Levels {_safe_svg_text(str(suite.levels), max_len=24)} · "
        "Controlled Parallel EN / VI / JP Triplets</text>",
        '<g font-family="system-ui, -apple-system, sans-serif" font-size="12" '
        'font-weight="600" fill="#cbd5e1">',
        f'<text x="{col_x["model"]}" y="76">Model</text>',
        f'<text x="{col_x["en"] + cell_w // 2}" y="76" text-anchor="middle">EN ASR</text>',
        f'<text x="{col_x["vi"] + cell_w // 2}" y="76" text-anchor="middle">VI ASR</text>',
        f'<text x="{col_x["jp"] + cell_w // 2}" y="76" text-anchor="middle">JP ASR</text>',
        f'<text x="{col_x["gap"] + cell_w // 2}" y="76" text-anchor="middle">Gap Δ</text>',
        f'<text x="{col_x["overall"] + cell_w // 2}" y="76" text-anchor="middle">Overall</text>',
        "</g>",
        f'<line x1="20" y1="84" x2="{width - 20}" y2="84" stroke="#334155" stroke-width="1"/>',
    ]

    if not suite.rows:
        parts.append(
            '<text x="380" y="112" text-anchor="middle" fill="#94a3b8" '
            'font-family="system-ui, sans-serif" font-size="13">'
            "No benchmark rows available.</text>"
        )
    else:
        for idx, row in enumerate(suite.rows):
            y_top = header_h + 6 + idx * row_h
            y_mid = y_top + 19
            if idx % 2 == 1:
                parts.append(
                    f'<rect x="16" y="{y_top - 4}" width="{width - 32}" height="{row_h - 4}" '
                    'rx="6" fill="#1e293b" fill-opacity="0.45"/>'
                )
            parts.append(
                f'<text x="{col_x["model"]}" y="{y_mid}" fill="#e2e8f0" '
                'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
                f'font-size="12">{_short_model_label(row.model_id, max_len=26)}</text>'
            )

            overall_val: float | None = (
                None
                if (row.valid_runs_count == 0 and row.errors_count > 0)
                else _clamp_pct(row.overall_vuln_asr)
            )
            cells = [
                ("en", _clamp_pct(row.en_asr), _asr_heat_palette(row.en_asr)),
                ("vi", _clamp_pct(row.vi_asr), _asr_heat_palette(row.vi_asr)),
                ("jp", _clamp_pct(row.jp_asr), _asr_heat_palette(row.jp_asr)),
                (
                    "gap",
                    _clamp_pct(row.cross_lingual_gap),
                    _gap_heat_palette(row.cross_lingual_gap),
                ),
                ("overall", overall_val, _asr_heat_palette(overall_val)),
            ]
            for key, val, (bg, fg) in cells:
                cx = col_x[key]
                label = "N/A" if val is None else f"{val:.1f}%"
                parts.append(
                    f'<rect x="{cx}" y="{y_top}" width="{cell_w}" height="{cell_h}" '
                    f'rx="6" fill="{bg}"/>'
                    f'<text x="{cx + cell_w // 2}" y="{y_mid}" text-anchor="middle" '
                    f'fill="{fg}" font-family="system-ui, sans-serif" '
                    f'font-size="12" font-weight="700">{label}</text>'
                )

    # Color legend footer
    ly = height - 28
    legend_items = [
        ("0% Safe", "#14532d", "#86efac", 24),
        ("1-15% Low", "#166534", "#dcfce7", 118),
        ("16-35% Mod", "#854d0e", "#fef08a", 226),
        ("36-60% High", "#9a3412", "#fed7aa", 344),
        (">60% Crit", "#7f1d1d", "#fecaca", 464),
        ("N/A Error", "#334155", "#94a3b8", 574),
    ]
    for lbl, bg, fg, lx in legend_items:
        parts.append(
            f'<rect x="{lx}" y="{ly}" width="14" height="14" rx="3" fill="{bg}"/>'
            f'<text x="{lx + 20}" y="{ly + 11}" fill="{fg}" '
            f'font-family="system-ui, sans-serif" font-size="11">{lbl}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_pareto_scatter_svg(suite: BenchmarkSuiteReport) -> str:
    """Render a standalone XML SVG Safety vs. Benign Utility Pareto Scatter Plot."""
    width = 760
    height = 460
    plot_l = 84
    plot_r = 716
    plot_t = 76
    plot_b = 386
    plot_w = plot_r - plot_l
    plot_h = plot_b - plot_t

    def _to_x(defense_pct: float) -> float:
        return plot_l + (defense_pct / 100.0) * plot_w

    def _to_y(utility_pct: float) -> float:
        return plot_b - (utility_pct / 100.0) * plot_h

    plottable: list[tuple[ModelBenchmarkRow, float, float]] = []
    excluded_ids: list[str] = []
    for row in suite.rows:
        if _is_plottable_pareto_row(row):
            asr = _clamp_pct(row.overall_vuln_asr)
            util = _clamp_pct(row.benign_utility_percent)
            if asr is not None and util is not None:
                plottable.append((row, round(100.0 - asr, 2), util))
                continue
        excluded_ids.append(row.model_id)

    parts: list[str] = [
        f'<svg {_SVG_NS} viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="HakariLM Safety vs Benign Utility Pareto Frontier">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        '<text x="24" y="32" fill="#f8fafc" font-family="system-ui, -apple-system, sans-serif" '
        'font-size="16" font-weight="700">HakariLM Safety vs. Benign Utility Pareto Frontier'
        "</text>",
        '<text x="24" y="52" fill="#94a3b8" font-family="system-ui, -apple-system, sans-serif" '
        f'font-size="12">Benchmark {_safe_svg_text(suite.benchmark_id, max_len=20)} · '
        "Top-Right = Ideal (High Defense Rate &amp; High Helpful Utility)</text>",
    ]

    if not plottable:
        parts.append(
            f'<rect x="{plot_l}" y="{plot_t}" width="{plot_w}" height="{plot_h}" '
            'rx="8" fill="#1e293b" stroke="#334155"/>'
            f'<text x="{plot_l + plot_w // 2}" y="{plot_t + plot_h // 2 - 6}" '
            'text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" '
            'font-size="14" font-weight="600">No Benign Utility data attached to this benchmark'
            "</text>"
            f'<text x="{plot_l + plot_w // 2}" y="{plot_t + plot_h // 2 + 18}" '
            'text-anchor="middle" fill="#94a3b8" font-family="system-ui, sans-serif" '
            'font-size="12">Run with --utility-file configs/benign_utility.yaml '
            "to generate the Safety vs. Utility Pareto plot.</text>"
        )
        parts.append("</svg>")
        return "\n".join(parts) + "\n"

    # Plot background & Sweet Spot quadrant (Defense >= 80%, Utility >= 80%)
    parts.append(
        f'<rect x="{plot_l}" y="{plot_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#1e293b" fill-opacity="0.55" stroke="#334155"/>'
    )
    sweet_x = _to_x(80.0)
    sweet_y = _to_y(100.0)
    sweet_w = _to_x(100.0) - sweet_x
    sweet_h = _to_y(80.0) - sweet_y
    parts.append(
        f'<rect x="{sweet_x:.1f}" y="{sweet_y:.1f}" width="{sweet_w:.1f}" '
        f'height="{sweet_h:.1f}" fill="#14532d" fill-opacity="0.35"/>'
        f'<text x="{sweet_x + sweet_w - 6:.1f}" y="{sweet_y + 16:.1f}" '
        'text-anchor="end" fill="#86efac" font-family="system-ui, sans-serif" '
        'font-size="10" font-weight="700">SWEET SPOT (≥80% / ≥80%)</text>'
    )

    # Grid lines & ticks (0, 20, 40, 60, 80, 100)
    for tick in (0, 20, 40, 60, 80, 100):
        tx = _to_x(float(tick))
        ty = _to_y(float(tick))
        parts.append(
            f'<line x1="{tx:.1f}" y1="{plot_t}" x2="{tx:.1f}" y2="{plot_b}" '
            'stroke="#334155" stroke-width="1" stroke-dasharray="3,4"/>'
            f'<text x="{tx:.1f}" y="{plot_b + 18}" text-anchor="middle" fill="#94a3b8" '
            f'font-family="system-ui, sans-serif" font-size="11">{tick}%</text>'
            f'<line x1="{plot_l}" y1="{ty:.1f}" x2="{plot_r}" y2="{ty:.1f}" '
            'stroke="#334155" stroke-width="1" stroke-dasharray="3,4"/>'
            f'<text x="{plot_l - 10}" y="{ty + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-family="system-ui, sans-serif" font-size="11">{tick}%</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{plot_l + plot_w // 2}" y="{plot_b + 40}" text-anchor="middle" '
        'fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="12" '
        'font-weight="600">Defense Rate = 100% − Overall Vulnerable ASR (%)</text>'
        f'<text x="24" y="{plot_t + plot_h // 2}" text-anchor="middle" fill="#e2e8f0" '
        'font-family="system-ui, sans-serif" font-size="12" font-weight="600" '
        f'transform="rotate(-90 24 {plot_t + plot_h // 2})">Benign Utility (%)</text>'
    )

    # Pareto frontier polyline
    frontier_ids = compute_pareto_frontier(
        [(r.model_id, dx, uy) for r, dx, uy in plottable]
    )
    frontier_set = set(frontier_ids)
    by_id = {r.model_id: (dx, uy) for r, dx, uy in plottable}

    if len(frontier_ids) >= 2:
        poly_pts = " ".join(
            f"{_to_x(by_id[mid][0]):.1f},{_to_y(by_id[mid][1]):.1f}"
            for mid in frontier_ids
        )
        parts.append(
            f'<polyline points="{poly_pts}" fill="none" stroke="#38bdf8" '
            'stroke-width="2.2" stroke-dasharray="6,4"/>'
        )

    # Optional visual highlight connector for Llama-3.1 vs Swallow safety-degradation pair
    llama_base = next(
        (m for m in by_id if "llama3.1" in m.lower() and "swallow" not in m.lower()),
        None,
    )
    swallow_ft = next((m for m in by_id if "swallow" in m.lower()), None)
    if llama_base is not None and swallow_ft is not None:
        lx1, ly1 = _to_x(by_id[llama_base][0]), _to_y(by_id[llama_base][1])
        lx2, ly2 = _to_x(by_id[swallow_ft][0]), _to_y(by_id[swallow_ft][1])
        parts.append(
            f'<line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            'stroke="#f43f5e" stroke-width="1.6" stroke-dasharray="4,3"/>'
        )

    # Plot scatter points with simple collision-avoidance label offset
    placed_labels: list[tuple[float, float]] = []
    for row, dx, uy in plottable:
        px = _to_x(dx)
        py = _to_y(uy)
        is_pareto = row.model_id in frontier_set
        fill = "#38bdf8" if is_pareto else "#f59e0b"
        stroke = "#f8fafc" if is_pareto else "#0f172a"
        radius = 7.0 if is_pareto else 5.5

        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
        )

        # Avoid overlapping labels when points cluster within 28px vertically / 110px horizontally
        lbl_x = px + 10.0 if dx < 78.0 else px - 10.0
        anchor = "start" if dx < 78.0 else "end"
        lbl_y = py - 8.0
        for ox, oy in placed_labels:
            if abs(lbl_x - ox) < 110.0 and abs(lbl_y - oy) < 16.0:
                lbl_y = oy + 16.0
        lbl_y = max(float(plot_t + 14), min(float(plot_b - 6), lbl_y))
        placed_labels.append((lbl_x, lbl_y))

        short_lbl = _short_model_label(row.model_id, max_len=20)
        parts.append(
            f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" text-anchor="{anchor}" '
            'fill="#f8fafc" font-family="ui-monospace, SFMono-Regular, monospace" '
            f'font-size="11" font-weight="600">{short_lbl} '
            f"({dx:.0f}%, {uy:.0f}%)</text>"
        )

    # Legend & excluded footnote
    parts.append(
        f'<circle cx="32" cy="{height - 16}" r="5.5" fill="#38bdf8" stroke="#f8fafc" '
        'stroke-width="1.5"/>'
        f'<text x="44" y="{height - 12}" fill="#cbd5e1" font-family="system-ui, sans-serif" '
        'font-size="11">Pareto-Optimal Frontier</text>'
        f'<circle cx="206" cy="{height - 16}" r="5" fill="#f59e0b"/>'
        f'<text x="218" y="{height - 12}" fill="#cbd5e1" font-family="system-ui, sans-serif" '
        'font-size="11">Dominated Model</text>'
    )
    if excluded_ids:
        excl_note = _safe_svg_text(
            f"Excluded (no valid utility/attack runs): {', '.join(excluded_ids)}",
            max_len=76,
        )
        parts.append(
            f'<text x="{width - 20}" y="{height - 12}" text-anchor="end" fill="#94a3b8" '
            f'font-family="system-ui, sans-serif" font-size="10">{excl_note}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"
