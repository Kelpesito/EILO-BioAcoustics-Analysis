"""
explainability_figures.py

Figures of the explainability of the classifiers (src/explainability/), with the same style as
cv_figures.py. The images are shown with time (s) on the x axis and frequency (Hz) on the y axis (see
src/explainability/data.image_axes).
"""


import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.explainability.data import image_axes
from src.utils.cv_figures import COLORS, MUTED, _style


# Grad-CAM overlay: transparent (0) to opaque orange (maximum of the map)
CAM_COLORSCALE = [[0.0, "rgba(255, 110, 0, 0)"], [0.15, "rgba(255, 110, 0, 0)"], [1.0, "rgba(255, 110, 0, 0.9)"]]
SIGN_COLORS = {"positive": COLORS[1], "negative": COLORS[0]}  # Evidence of Adventitious / of Normal
DISPLAY_SIZE = 112  # Pixels per side of the images shown (smaller figures and notebooks)


def downsample(image: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    """
    Mean of blocks of pixels of a square image, to `size` pixels per side (float32). Unchanged if
    its size is not a multiple of `size`
    """
    n = image.shape[-1]
    if n % size or n == size:
        return image.astype(np.float32)
    k = n // size
    return image.reshape(size, k, size, k).mean(axis=(1, 3)).astype(np.float32)


def plot_cam_grid(
        images: list[list[np.ndarray]],
        cams: list[list[np.ndarray | None]],
        row_titles: list[str],
        col_titles: list[str],
        title: str,
        display_size: int = DISPLAY_SIZE,
    ) -> go.Figure:
    """
    Grid of spectrograms (grey) with their Grad-CAM maps (orange, each one divided by its maximum).

    Parameters
    ----------
    images: list[list[np.ndarray]]
        Spectrograms (H, W) of each row and column (as stored: first row = highest frequency)
    cams: list[list[np.ndarray | None]]
        Grad-CAM map (H, W) of each panel, or None (only the spectrogram)
    row_titles: list[str]
        Title of each row (shown over its first panel, aligned to the left)
    col_titles: list[str]
        Title of each column (shown over the first row)
    title: str
        Title of the figure
    display_size: int, optional
        Pixels per side of the images shown (default = DISPLAY_SIZE; see `downsample`)

    Returns
    -------
    go.Figure
        The figure
    """
    n_rows, n_cols = len(images), len(images[0])
    images = [[downsample(image, display_size) for image in row] for row in images]
    cams = [[None if cam is None else downsample(cam, display_size) for cam in row] for row in cams]
    time, frequency = image_axes(images[0][0].shape[-1])
    subplot_titles = [  # Column titles over the first row; row titles over the first column
        (f"<b>{col_titles[c]}</b><br>" if r == 0 else "") + (row_titles[r] if c == 0 else "")
        for r in range(n_rows) for c in range(n_cols)
    ]
    fig = make_subplots(
        rows=n_rows, cols=n_cols, shared_xaxes=True, shared_yaxes=True,
        horizontal_spacing=0.02, vertical_spacing=0.25 / n_rows, subplot_titles=subplot_titles,
    )
    for r in range(n_rows):
        for c in range(n_cols):
            fig.add_trace(go.Heatmap(
                z=images[r][c], x=time, y=frequency, colorscale="gray", showscale=False,
                hovertemplate="%{x:.2f} s, %{y:.0f} Hz<br>Value: %{z:.3f}<extra></extra>",
            ), row=r + 1, col=c + 1)
            cam = cams[r][c]
            if cam is not None:
                maximum = cam.max()
                fig.add_trace(go.Heatmap(
                    z=cam / maximum if maximum > 0 else cam, x=time, y=frequency, zmin=0, zmax=1,
                    colorscale=CAM_COLORSCALE, showscale=False,
                    hovertemplate="%{x:.2f} s, %{y:.0f} Hz<br>Grad-CAM: %{z:.2f}<extra></extra>",
                ), row=r + 1, col=c + 1)
        fig.update_yaxes(title_text="Frequency (Hz)", row=r + 1, col=1)
    for c in range(n_cols):
        fig.update_xaxes(title_text="Time (s)", row=n_rows, col=c + 1)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.update_annotations(font_size=11)
    fig = _style(fig, title, 250 * n_cols + 120, 230 * n_rows + 130)
    fig.update_layout(margin={"t": 110})
    return fig


def plot_occlusion(
        drops_frequency: np.ndarray,
        drops_time: np.ndarray,
        frequency: np.ndarray,
        time: np.ndarray,
        row_titles: list[str],
        title: str,
    ) -> go.Figure:
    """
    Drop of the score when each band of frequencies (left) or of times (right) is occluded, for each
    fragment. Orange: evidence of Adventitious (the score drops without the band); blue: evidence of
    Normal.

    Parameters
    ----------
    drops_frequency, drops_time: np.ndarray
        Drops (see src/explainability/attribution.occlusion), of shape (B, n_bands)
    frequency, time: np.ndarray
        Centre of each band (see src/explainability/data.band_centers)
    row_titles: list[str]
        Title of each fragment
    title: str
        Title of the figure

    Returns
    -------
    go.Figure
        The figure
    """
    n_rows = len(row_titles)
    subplot_titles = [text for row_title in row_titles for text in (row_title, "")]
    fig = make_subplots(
        rows=n_rows, cols=2, horizontal_spacing=0.1, vertical_spacing=0.3 / n_rows,
        subplot_titles=subplot_titles, column_widths=[0.4, 0.6],
    )
    height_f = 0.9 * np.abs(np.diff(frequency)).mean()
    width_t = 0.9 * np.abs(np.diff(time)).mean()
    for r in range(n_rows):
        for c, (drops, centers) in enumerate([(drops_frequency[r], frequency), (drops_time[r], time)], start=1):
            colors = [SIGN_COLORS["positive" if drop >= 0 else "negative"] for drop in drops]
            bar = {"marker": {"color": colors, "line": {"width": 0}}, "showlegend": False}
            if c == 1:
                fig.add_trace(go.Bar(
                    x=drops, y=centers, orientation="h", width=height_f,
                    hovertemplate="%{y:.0f} Hz: %{x:+.3f}<extra></extra>", **bar,
                ), row=r + 1, col=c)
                fig.add_vline(x=0, line={"color": MUTED, "width": 1}, row=r + 1, col=c)
            else:
                fig.add_trace(go.Bar(
                    x=centers, y=drops, width=width_t,
                    hovertemplate="%{x:.2f} s: %{y:+.3f}<extra></extra>", **bar,
                ), row=r + 1, col=c)
                fig.add_hline(y=0, line={"color": MUTED, "width": 1}, row=r + 1, col=c)
        fig.update_yaxes(title_text="Frequency (Hz)", row=r + 1, col=1)
        fig.update_yaxes(title_text="Score drop", row=r + 1, col=2)
    fig.update_xaxes(title_text="Score drop", row=n_rows, col=1)
    fig.update_xaxes(title_text="Time (s)", row=n_rows, col=2)
    fig.update_annotations(font_size=11)
    subtitle = "<sup>Score drop when the band is occluded · orange: evidence of Adventitious · blue: evidence of Normal</sup>"
    return _style(fig, f"{title}<br>{subtitle}", 900, 200 * n_rows + 130)


def plot_profiles(
        profiles: dict[str, np.ndarray],
        centers: np.ndarray,
        axis: str,
        title: str,
        y_title: str,
        colors: dict[str, str] | None = None,
    ) -> go.Figure:
    """
    Mean profile of each group of fragments, with its 95 % confidence interval (normal approximation
    of the mean).

    Parameters
    ----------
    profiles: dict[str, np.ndarray]
        Profiles of each group (name: array of shape (n, L))
    centers: np.ndarray
        Frequency (Hz) or time (s) of each of the L values
    axis: str
        "frequency" or "time" (title of the x axis)
    title, y_title: str
        Titles of the figure and of the y axis
    colors: dict[str, str] | None, optional
        Color of each group (default = None: COLORS in the order of `profiles`)

    Returns
    -------
    go.Figure
        The figure
    """
    fig = go.Figure()
    order = np.argsort(centers)
    x = np.asarray(centers)[order]
    for i, (name, values) in enumerate(profiles.items()):
        values = np.asarray(values)[:, order]
        color = (colors or {}).get(name, COLORS[i % len(COLORS)])
        mean = values.mean(axis=0)
        half = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros_like(mean)
        label = f"{name} (n = {len(values)})"
        fig.add_trace(go.Scatter(
            x=np.r_[x, x[::-1]], y=np.r_[mean + half, (mean - half)[::-1]], fill="toself",
            fillcolor=color, opacity=0.18, line={"width": 0}, hoverinfo="skip", showlegend=False,
            legendgroup=name,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=mean, mode="lines", name=label, legendgroup=name, line={"color": color, "width": 2},
            hovertemplate=f"{name}<br>%{{x:.{0 if axis == 'frequency' else 2}f}}: %{{y:.4f}}<extra></extra>",
        ))
    fig.add_hline(y=0, line={"color": MUTED, "width": 1})
    fig.update_xaxes(title_text="Frequency (Hz)" if axis == "frequency" else "Time (s)")
    fig.update_yaxes(title_text=y_title)
    return _style(fig, title, 860, 460)
