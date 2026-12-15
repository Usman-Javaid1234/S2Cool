import live_plot

WINDOW = 300   # points shown on screen (smaller = livelier; ~2000 = whole run stays on screen)

live_plot.run(
    port=9999,
    title="Heat Exchanger (Dry Channel) — Model vs Ground Truth",
    label="HX graph",
    window=WINDOW,
    plots=[
        dict(title="Outside air", height=1.0, unit="°C", fmt=".2f", min_span=0.3,
             series=[("T_SA_in", "T_SA_in (Outdoor Air Inlet)", "#DDFF00", "-", 1.6)]),
        dict(title="Model prediction", height=1.8, unit="°C", fmt=".2f", min_span=0.3,
             stats=[("Supply air out", "T_SA_out_pred", "T_SA_out_true")],
             series=[("T_SA_out_pred", "T_SA_out Pred (Model)", "#00FF99", "-", 2.0),
                     ("T_SA_out_true", "T_SA_out True (Ground Truth)", "#FF6600", ":", 2.2)]),
        dict(title="Derived quantities", height=1.2, unit="W", fmt=".1f", min_span=1.0,
             series=[("Q", "Q1 (Cooling capacity, W)", "#00CCFF", "-", 1.8)],
             right=dict(unit="ε (–)", fmt=".3f", min_span=0.02,
                        series=[("eff", "ε (Dry channel effectiveness)", "#FFAA00", "-", 1.6)])),
    ],
)
live_plot.show()