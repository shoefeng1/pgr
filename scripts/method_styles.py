"""One color, line style, and label per method, shared by plot_midpoint.py and diagnose_samples.py.

Colors follow the method, never its rank, so a method looks the same in every figure. Hues are
the dataviz reference categorical palette in fixed slot order (blue, orange, aqua, yellow,
magenta, green, violet, red); the plotted sets were checked with its validate_palette.js
(adjacent pairs pass CVD and normal-vision separation). A variant of a method (e.g. x-y only)
keeps the hue and changes the line style. Aqua, yellow, and magenta are below 3:1 contrast on
white, so every figure keeps a legend and the summary/diagnostics tables.

Order here is the plotting and legend order.
"""

TEXT = "#3b3b38"

METHODS = {
    # Real-data baselines. sac_utd10 (maze) and sac_utd20 (DMC) are the UTD-matched controls
    # for their suite and never share a figure, so they share a hue.
    "sac_utd1":           dict(label="SAC (UTD 1)",              color="#2a78d6", ls="-"),
    "sac_utd10":          dict(label="SAC (UTD 10, real only)",  color="#eb6834", ls="--"),
    "sac_utd20":          dict(label="SAC (UTD 20, real only)",  color="#eb6834", ls="--"),
    # Synthetic replay.
    "synther":            dict(label="SynthER (unguided)",       color="#1baf7a", ls="-."),
    "synther_oraclefilter": dict(label="SynthER + oracle filter", color="#1baf7a", ls="-"),
    "pgr_curiosity":      dict(label="PGR (curiosity)",          color="#eda100", ls=":"),
    "pgr_curiosity_oraclefilter": dict(label="PGR (curiosity) + oracle filter", color="#eda100", ls="-"),
    "pgr_q_disagreement": dict(label="PGR (Q disagreement)",     color="#e87ba4", ls="-"),
    "pgr_knn":            dict(label="PGR (kNN novelty)",        color="#008300", ls="-"),
    "pgr_knn_xy":         dict(label="PGR (kNN novelty, x-y)",   color="#008300", ls="--"),
    "pgr_rnd":            dict(label="PGR (RND)",                color="#6250d6", ls="-"),
    "pgr_rnd_xy":         dict(label="PGR (RND, x-y)",           color="#6250d6", ls="--"),
    "pgr_rnd_xy_oraclefilter": dict(label="PGR (RND, x-y) + oracle filter", color="#6250d6", ls="-."),
    # Rarely plotted; share the last slot, told apart by line style.
    "pgr_return":         dict(label="PGR (return)",             color="#e34948", ls="-"),
    "pgr_td_error":       dict(label="PGR (TD error)",           color="#e34948", ls=":"),
}


def style(method):
    """Style for a method; unknown methods get neutral ink and their raw name."""
    return METHODS.get(method, dict(label=method, color=TEXT, ls="-"))


def ordered(methods):
    """Methods in the fixed order above, then any unknown ones alphabetically."""
    methods = set(methods)
    return [m for m in METHODS if m in methods] + sorted(methods - set(METHODS))
