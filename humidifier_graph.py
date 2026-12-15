import live_plot

WINDOW = 300   # points shown on screen (smaller = livelier; ~2000 = whole run stays on screen)

live_plot.run(
    port=9998,
    title="Humidifier — Model vs Ground Truth",
    label="Humidifier graph",
    window=WINDOW,
    plots=[
        dict(title="Inlet air", height=1.0, unit="°C", fmt=".2f", min_span=0.3,
             series=[("T_WA_in", "T_WA_in (Inlet dry-bulb)", "#DDFF00", "-", 1.6)],
             extras=[("T_wb", "T_wb", " °C", ".2f"), ("RH_in", "RH", " %", ".1f")]),
        dict(title="Model prediction", height=1.8, unit="°C", fmt=".2f", min_span=0.3,
             stats=[("Outlet", "T_WA_out", "T_WA_out_true")],
             series=[("T_WA_out", "T_WA_out Pred (Model)", "#BB88FF", "-", 2.0),
                     ("T_WA_out_true", "T_WA_out True (Ground Truth)", "#FF6600", ":", 2.2)]),
        dict(title="Derived quantities", height=1.2, unit="kg/kg", fmt=".5f", min_span=0.0002,
             series=[("omega_out", "ω_out (Humidity ratio)", "#00CCFF", "-", 1.6)],
             right=dict(unit="ΔT (°C)", fmt=".2f", min_span=0.3,
                        series=[("dT", "ΔT (Inlet − outlet, cooling across humidifier)", "#FFAA00", "-", 1.6)])),
    ],
)
live_plot.show()