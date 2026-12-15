import live_plot

WINDOW = 300   # points shown on screen (smaller = livelier; ~2000 = whole run stays on screen)

live_plot.run(
    port=9996,
    title="Wet Channel — Model vs Ground Truth",
    label="Wet channel graph",
    window=WINDOW,
    plots=[
        dict(title="Outside air", height=1.0, unit="°C", fmt=".2f", min_span=0.3,
             series=[("T_SA_in", "T_SA_in (Outdoor Air Inlet)", "#DDFF00", "-", 1.6)]),
        dict(title="Model predictions", height=1.8, unit="Working air out (°C)", unit_color="#00FF99", fmt=".2f", min_span=0.3,
             stats=[("Working air out", "TWA_out_pred", "TWA_out_true"),
                    ("Working air in ", "TWA_in_pred", "TWA_in_true")],
             series=[("TWA_out_pred", "TWA_out Pred (Model)", "#00FF99", "-", 2.0),
                     ("TWA_out_true", "TWA_out True (Ground Truth)", "#FF6600", ":", 2.2)],
             right=dict(unit="Working air in (°C)", fmt=".2f", min_span=0.3,
                        series=[("TWA_in_pred", "TWA_in Pred (From humidifier)", "#BB88FF", "-", 1.6),
                                ("TWA_in_true", "TWA_in True (Ground Truth)", "#FF66CC", ":", 2.0)])),
        dict(title="Derived quantities", height=1.2, unit="W", fmt=".1f", min_span=1.0,
             extras=[("evap_gph", "Evaporation", " g/h", ".0f")],
             series=[("Q1", "Q1 (Heat removed from product air, W)", "#00CCFF", "-", 1.8),
                     ("Q2_lat", "Q2 latent (m_evap·h_fg, W)", "#FF55AA", "-", 1.6)],
             right=dict(unit="Q2 sensible (W)", fmt=".1f", min_span=0.5,
                        series=[("Q2_sens", "Q2 sensible (m·cp·ΔT, W)", "#FFAA00", "-", 1.6)])),
    ],
)
live_plot.show()