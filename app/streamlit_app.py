"""SL blue-bus delay forecasts: live forecasts per stop and model monitoring."""
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from sl_delay import config  # noqa: E402

st.set_page_config(page_title="SL blue-bus delay forecasts", layout="wide")


@st.cache_data(ttl=300, show_spinner="Loading forecasts…")
def load_predictions() -> pd.DataFrame:
    from sl_delay.store import live
    return live.read("predictions_latest.parquet")


@st.cache_data(ttl=3600, show_spinner="Loading monitoring…")
def load_monitoring() -> pd.DataFrame:
    from sl_delay.store import fs
    try:
        return fs.monitoring_fg().read()
    except Exception:
        return pd.DataFrame()


def colour(delay_s: float) -> list[int]:
    if delay_s < 60:
        return [46, 139, 87, 200]      # green: on time
    if delay_s < 180:
        return [240, 173, 78, 200]     # amber: 1-3 min
    return [217, 83, 79, 220]          # red: over 3 min


st.title("SL blue buses: delay forecast")
st.caption("Average arrival delay per stop in 15-minute windows, forecast 15 and 30 minutes ahead. "
           "Blue buses: inner-city lines 1, 2, 3, 4, 6 and suburban trunk lines 172–179. ID2223 project: Chi Heng Liu, Luanjie Dong, Siew Yu Peh.")

preds = load_predictions()
tab_live, tab_monitor, tab_about = st.tabs(["Live forecast", "Model monitoring", "About"])

with tab_live:
    if preds.empty:
        st.info("No forecasts yet. The inference pipeline runs every 15 minutes.")
    else:
        origin = pd.Timestamp(preds.origin_ts.iloc[0], unit="s", tz="UTC").tz_convert(config.TZ)
        age_min = (pd.Timestamp.now(tz="UTC") - origin.tz_convert("UTC")).total_seconds() / 60
        st.write(f"Forecast made at **{origin:%H:%M}** ({age_min:.0f} min ago) with model `{preds.model.iloc[0]}`.")
        if age_min > 45:
            st.warning("These forecasts are more than 45 minutes old; the scheduled pipeline may be delayed.")

        c1, c2, c3 = st.columns([1, 1, 2])
        lead = c1.radio("Lead time", config.HORIZONS_MIN, format_func=lambda m: f"{m} min ahead", horizontal=True)
        line = c2.selectbox("Line", ["All"] + sorted(preds.line.dropna().unique(), key=int))
        d = preds[preds.lead_min == lead]
        if line != "All":
            d = d[d.line == line]
        window = pd.Timestamp(d.window_ts.iloc[0], unit="s", tz="UTC").tz_convert(config.TZ) if len(d) else None
        if window is not None:
            c3.metric(f"Buses arriving {window:%H:%M}–{window + pd.Timedelta(minutes=15):%H:%M}",
                      f"{d.q50.mean() / 60:.1f} min late on average",
                      help="Median forecast averaged over the selected stops")

        d = d.assign(delay_min=(d.q50 / 60).round(1), range=lambda x: [
            f"{a / 60:.1f}–{b / 60:.1f} min" for a, b in zip(x.q10, x.q90)],
            p_late=(d.p_delay_gt_3min * 100).round(0), color=d.q50.map(colour))
        st.pydeck_chart(pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(latitude=59.33, longitude=18.0, zoom=10.3),
            layers=[pdk.Layer("ScatterplotLayer", d, get_position="[stop_lon, stop_lat]", get_fill_color="color",
                              get_radius=60, pickable=True)],
            tooltip={"text": "{stop_name} (line {line})\nForecast delay: {delay_min} min\n"
                             "Likely range: {range}\nChance of >3 min: {p_late}%"}))
        st.caption("Green under 1 min late, amber 1–3 min, red over 3 min.")

        stop = st.selectbox("Stop", sorted(d.stop_name.dropna().unique()))
        s = d[d.stop_name == stop][["line", "direction_id", "delay_min", "range", "p_late", "sl_pred_delay"]]
        s = s.rename(columns={"direction_id": "direction", "delay_min": "forecast (min)", "range": "likely range (80%)",
                              "p_late": "chance >3 min (%)", "sl_pred_delay": "SL's own estimate (s)"})
        st.dataframe(s, hide_index=True, use_container_width=True)

with tab_monitor:
    mon = load_monitoring()
    if mon.empty:
        st.info("Monitoring starts the day after the first live forecasts: each morning, yesterday's forecasts "
                "are compared with the observed delays.")
    else:
        mon = mon.sort_values("service_date")
        for lead in config.HORIZONS_MIN:
            m = mon[mon.lead_min == lead].set_index("service_date")
            st.subheader(f"{lead} minutes ahead")
            a, b = st.columns(2)
            a.line_chart(m[["mae", "mae_sl_where_available", "mae_model_where_sl_available"]]
                         .rename(columns={"mae": "model MAE (s)", "mae_sl_where_available": "SL MAE where SL has a forecast (s)",
                                          "mae_model_where_sl_available": "model MAE on the same windows (s)"}))
            b.line_chart(m[["coverage_80"]].rename(columns={"coverage_80": "share inside 80% range (target 0.80)"}))
            st.line_chart(m[["mean_observed_delay", "mean_predicted_delay"]]
                          .rename(columns={"mean_observed_delay": "observed mean delay (s)",
                                           "mean_predicted_delay": "forecast mean delay (s)"}))

with tab_about:
    st.markdown("""
**How it works.** A GitHub Actions job polls SL's live feed (Trafiklab GTFS-Realtime) every few minutes.
Every 15 minutes the inference pipeline builds features for each stop (recent delays at the stop and
upstream stops, line-wide delay, time of day, timetable, SMHI weather) and forecasts the next windows
with the best model in the Hopsworks Model Registry. History comes from Trafiklab's KoDa archive.

**Delay** is the actual arrival time minus the scheduled time, averaged over the buses arriving at a
stop in a 15-minute window. **Likely range** is the 10th–90th percentile forecast.
""")
