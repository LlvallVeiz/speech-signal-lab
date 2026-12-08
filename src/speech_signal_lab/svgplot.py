"""Hand-written SVG charts: line plots, mel heatmaps, confusion matrices.

No plotting library is used; every chart is a string of SVG elements so the
project stays dependency-light (numpy only) and outputs are diff-friendly.
"""

import numpy as np

_FONT = "font-family='sans-serif' font-size='11'"


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _frame(width, height, title):
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}'>",
        f"<rect width='{width}' height='{height}' fill='white'/>",
        f"<text x='{width / 2}' y='18' text-anchor='middle' {_FONT} font-weight='bold'>{_escape(title)}</text>",
    ]


def line_chart(series, title="", x_label="", y_label="", width=640, height=360):
    """Draw a multi-series line chart as SVG.

    Args:
        series: List of ``(label, values, colour)``; values are plotted
            against their index.
        title: Chart title.
        x_label: X-axis label.
        y_label: Y-axis label.
        width: SVG width in pixels.
        height: SVG height in pixels.

    Returns:
        SVG document as a string.
    """
    left, right, top, bottom = 56, 16, 34, 44
    plot_w, plot_h = width - left - right, height - top - bottom
    all_values = np.concatenate([np.asarray(v, dtype=float) for _, v, _ in series])
    finite = all_values[np.isfinite(all_values)]
    ymin, ymax = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 1.0)
    if ymax <= ymin:
        ymax = ymin + 1.0
    pad = 0.05 * (ymax - ymin)
    ymin, ymax = ymin - pad, ymax + pad
    n_max = max(len(v) for _, v, _ in series)

    parts = _frame(width, height, title)
    for frac in (0.0, 0.5, 1.0):
        y = top + plot_h * (1.0 - frac)
        value = ymin + frac * (ymax - ymin)
        parts.append(f"<line x1='{left}' y1='{y:.1f}' x2='{left + plot_w}' y2='{y:.1f}' stroke='#dddddd'/>")
        parts.append(f"<text x='{left - 6}' y='{y + 4:.1f}' text-anchor='end' {_FONT}>{value:.2f}</text>")
    parts.append(f"<rect x='{left}' y='{top}' width='{plot_w}' height='{plot_h}' fill='none' stroke='#888888'/>")
    for label, values, colour in series:
        values = np.asarray(values, dtype=float)
        points = []
        for i, value in enumerate(values):
            x = left + (plot_w * i / max(n_max - 1, 1))
            y = top + plot_h * (1.0 - (value - ymin) / (ymax - ymin))
            points.append(f"{x:.1f},{y:.1f}")
        parts.append(f"<polyline points='{' '.join(points)}' fill='none' stroke='{colour}' stroke-width='1.6'/>")
    legend_y = top + 14
    for label, _, colour in series:
        parts.append(f"<line x1='{left + plot_w - 130}' y1='{legend_y - 4}' x2='{left + plot_w - 112}' y2='{legend_y - 4}' stroke='{colour}' stroke-width='2'/>")
        parts.append(f"<text x='{left + plot_w - 106}' y='{legend_y}' {_FONT}>{_escape(label)}</text>")
        legend_y += 16
    parts.append(f"<text x='{left + plot_w / 2}' y='{height - 8}' text-anchor='middle' {_FONT}>{_escape(x_label)}</text>")
    parts.append(f"<text x='14' y='{top + plot_h / 2}' text-anchor='middle' {_FONT} transform='rotate(-90 14 {top + plot_h / 2})'>{_escape(y_label)}</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def _colour_scale(value, vmin, vmax):
    """Map a value to a white->teal->navy colour (simple 2-stop lerp)."""
    if vmax <= vmin:
        frac = 0.0
    else:
        frac = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    stops = [(247, 251, 255), (65, 182, 196), (8, 48, 107)]
    if frac < 0.5:
        a, b, t = stops[0], stops[1], frac * 2.0
    else:
        a, b, t = stops[1], stops[2], (frac - 0.5) * 2.0
    rgb = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def heatmap(matrix, title="", x_label="", y_label="", width=640, height=360,
            row_labels=None, col_labels=None, annotate=False):
    """Draw a matrix heatmap as SVG (rows top-to-bottom as given).

    Args:
        matrix: 2-D array-like.
        title: Chart title.
        x_label: X-axis label.
        y_label: Y-axis label.
        width: SVG width in pixels.
        height: SVG height in pixels.
        row_labels: Optional label per row (drawn on the left).
        col_labels: Optional label per column (drawn below).
        annotate: Write each cell's value inside the cell.

    Returns:
        SVG document as a string.
    """
    matrix = np.asarray(matrix, dtype=float)
    rows, cols = matrix.shape
    left = 84 if row_labels else 56
    right, top, bottom = 16, 34, 56 if col_labels else 44
    plot_w, plot_h = width - left - right, height - top - bottom
    cell_w, cell_h = plot_w / cols, plot_h / rows
    vmin, vmax = float(np.min(matrix)), float(np.max(matrix))

    parts = _frame(width, height, title)
    for r in range(rows):
        for c in range(cols):
            x = left + c * cell_w
            y = top + r * cell_h
            parts.append(
                f"<rect x='{x:.1f}' y='{y:.1f}' width='{cell_w + 0.6:.1f}' height='{cell_h + 0.6:.1f}' "
                f"fill='{_colour_scale(matrix[r, c], vmin, vmax)}'/>"
            )
            if annotate:
                frac = (matrix[r, c] - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                colour = "white" if frac > 0.55 else "#222222"
                text = f"{matrix[r, c]:.0f}" if float(matrix[r, c]).is_integer() else f"{matrix[r, c]:.2f}"
                parts.append(
                    f"<text x='{x + cell_w / 2:.1f}' y='{y + cell_h / 2 + 4:.1f}' text-anchor='middle' "
                    f"{_FONT} fill='{colour}'>{text}</text>"
                )
    parts.append(f"<rect x='{left}' y='{top}' width='{plot_w}' height='{plot_h}' fill='none' stroke='#888888'/>")
    if row_labels:
        for r, label in enumerate(row_labels):
            parts.append(f"<text x='{left - 6}' y='{top + (r + 0.5) * cell_h + 4:.1f}' text-anchor='end' {_FONT}>{_escape(label)}</text>")
    if col_labels:
        for c, label in enumerate(col_labels):
            parts.append(f"<text x='{left + (c + 0.5) * cell_w:.1f}' y='{top + plot_h + 16}' text-anchor='middle' {_FONT}>{_escape(label)}</text>")
    parts.append(f"<text x='{left + plot_w / 2}' y='{height - 8}' text-anchor='middle' {_FONT}>{_escape(x_label)}</text>")
    parts.append(f"<text x='14' y='{top + plot_h / 2}' text-anchor='middle' {_FONT} transform='rotate(-90 14 {top + plot_h / 2})'>{_escape(y_label)}</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def mel_spectrogram_svg(log_mel, title="Log mel spectrogram", width=640, height=360):
    """Render a log mel spectrogram (frames x mels) as a heatmap SVG.

    The matrix is transposed so time runs left-to-right and mel bands
    bottom-to-top (low frequencies at the bottom).
    """
    matrix = np.asarray(log_mel, dtype=float)
    display = matrix.T[::-1]  # rows: high mel at top
    return heatmap(display, title=title, x_label="frame", y_label="mel band",
                   width=width, height=height)


def confusion_matrix_svg(matrix, labels, title="Confusion matrix", width=520, height=420):
    """Render an annotated confusion-matrix heatmap as SVG."""
    return heatmap(matrix, title=title, x_label="predicted", y_label="true",
                   width=width, height=height, row_labels=list(labels),
                   col_labels=list(labels), annotate=True)


def bar_chart(labels, values, title="", y_label="", colour="#2e7d32", width=640, height=360):
    """Draw a simple bar chart as SVG.

    Args:
        labels: Category labels.
        values: Bar heights (non-negative).
        title: Chart title.
        y_label: Y-axis label.
        colour: Bar fill colour.
        width: SVG width in pixels.
        height: SVG height in pixels.

    Returns:
        SVG document as a string.
    """
    values = np.asarray(values, dtype=float)
    left, right, top, bottom = 56, 16, 34, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = float(np.max(values)) if values.size else 1.0
    ymax = ymax * 1.15 if ymax > 0 else 1.0
    slot = plot_w / max(len(values), 1)
    bar_w = slot * 0.62

    parts = _frame(width, height, title)
    for frac in (0.0, 0.5, 1.0):
        y = top + plot_h * (1.0 - frac)
        parts.append(f"<line x1='{left}' y1='{y:.1f}' x2='{left + plot_w}' y2='{y:.1f}' stroke='#dddddd'/>")
        parts.append(f"<text x='{left - 6}' y='{y + 4:.1f}' text-anchor='end' {_FONT}>{ymax * frac:.2f}</text>")
    for i, (label, value) in enumerate(zip(labels, values)):
        x = left + i * slot + (slot - bar_w) / 2.0
        h = plot_h * value / ymax
        y = top + plot_h - h
        parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w:.1f}' height='{h:.1f}' fill='{colour}'/>")
        parts.append(f"<text x='{x + bar_w / 2:.1f}' y='{y - 4:.1f}' text-anchor='middle' {_FONT}>{value:.2f}</text>")
        parts.append(f"<text x='{x + bar_w / 2:.1f}' y='{top + plot_h + 16}' text-anchor='middle' {_FONT}>{_escape(label)}</text>")
    parts.append(f"<rect x='{left}' y='{top}' width='{plot_w}' height='{plot_h}' fill='none' stroke='#888888'/>")
    parts.append(f"<text x='14' y='{top + plot_h / 2}' text-anchor='middle' {_FONT} transform='rotate(-90 14 {top + plot_h / 2})'>{_escape(y_label)}</text>")
    parts.append("</svg>")
    return "\n".join(parts)
