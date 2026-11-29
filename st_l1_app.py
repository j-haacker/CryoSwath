"""CryoSat L1b to L2 processing tutorial."""

from cryoswath.l1b import (
    append_ambiguous_reference_elevation,
    append_best_fit_phase_index,
    from_id,
    to_l2,
)
from cryoswath.gis import buffer_4326_shp
from cryoswath.l2 import limit_filter
from cryoswath.misc import download_dem
from cryoswath.test_plots.waveform import dem_transect
import geopandas as gpd
import matplotlib.pyplot as plt
import mpld3
import shapely
import streamlit as st
import streamlit.components.v1 as components


@st.cache_resource(max_entries=20)
def _provision_dem(lat, lon):
    """Download DEM tiles around the waveform once; return the store name."""
    # Upstream re-reprojects all intersecting tiles on every call, so cache per location.
    if -60 < lat < 50:
        st.warning("This waveform lies outside ArcticDEM/REMA coverage; the DEM lookup will likely fail.")
    return download_dem(gpd.GeoSeries([buffer_4326_shp(shapely.Point(lon, lat), 30_000)], crs=4326)).name


@st.cache_resource(max_entries=20)
def _process(track_id, waveform, coh, pwr, poca_upper, swath_start_window, smooth):
    ds = from_id(  # downloads the track via ESA MAAP (ESA_MAAP_OFFLINE_TOKEN) if missing
        track_id,
        drop_outside=False,
        waveform_selection=waveform,
        coherence_threshold=coh,
        power_threshold=("snr", pwr),
        smooth_phase_difference=smooth,
        swath_start_kwargs={"poca_upper": poca_upper, "swath_start_window": swath_start_window}
    )
    dem = _provision_dem(ds.lat_20_ku.item(), ds.lon_20_ku.item())
    ds = ds.pipe(append_ambiguous_reference_elevation, dem).pipe(append_best_fit_phase_index)
    result = to_l2(ds, retain_vars={"xph_dists": "off_nadir", "ph_diff_waveform_20_ku": "ph_diff"})
    return ds, result, dem


st.markdown("""
<style>
iframe {
    background-color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("CryoSat L1b to L2 processing tutorial")
st.write("""This tutorial aims to show the impacts of processing choices. More
advanced choices, e.g., concerning how the phase difference ambiguity is
solved, cannot be made here. Please file GitHub issues to request
features.
""")
with st.form(key="input"):
    left, right = st.columns(2)
    left.text_input("Track ID", "2019-12-06T00:36:39", key="track_id",
                    help="Start time of the CryoSat-2 SARIn L1b file, e.g. 2019-12-06T00:36:39 for CS_..._20191206T003639_...")
    right.number_input("Waveform index", min_value=0, value=585, step=1, key="waveform",
                       help="Index of the 20 Hz waveform within the track")
    st.slider("Coherence threshold", 0.0, 1.0, 0.6, 0.01, key="coh")
    st.slider("Power threshold (signal to noise ratio)", 0, 100, 10, 1, key="pwr")
    left, mid, right = st.columns(3)
    left.slider("POCA latest after suff. coh. (m)", 0, 50, 10, 1, key="poca_upper")
    mid.slider("Swath start earliest after POCA (m)", 0, 15, 5, 1, key="start_lower")
    right.slider("Swath start range (m)", -1, 100, 50, 1, help="Set -1 to process entire waveform", key="start_range")
    left, right = st.columns(2)
    left.slider("Smoothing window extent", 0, 50, 21, 1, key="window")
    right.slider("Smoothing standard deviation", 0.0, 10.0, 5.0, 0.1, key="std")
    st.slider("Max. elevation difference to DEM (m)", 0, 500, 150, 10, key="max_elev_diff",
              help="Samples deviating more are excluded, as in regular processing (150 m). Set 0 to disable.")
    st.form_submit_button("Process")
# print(list(ds.data_vars.keys()))
px = 1/plt.rcParams['figure.dpi']  # pixel in inches
fig, ax = plt.subplots(figsize=(720*px, 540*px))
st.toggle("Show all possible solutions", help="Activate and zoom out to see ambiguous solutions", key="show_other")
try:
    ds, result, dem = _process(
        st.session_state.track_id,
        st.session_state.waveform,
        st.session_state.coh,
        st.session_state.pwr,
        st.session_state.poca_upper,
        (0, -1) if st.session_state.start_range < 0
        else (st.session_state.start_lower, st.session_state.start_range),
        False
        if st.session_state.window == 0 or st.session_state.std == 0
        else {"window_extent": st.session_state.window, "std": st.session_state.std},
    )
except Exception as err:
    st.error(f"Processing failed: {err}")
    st.stop()
# post-processing outside the cache: don't mutate the cached objects
result = limit_filter(result, "h_diff", st.session_state.max_elev_diff)
if st.session_state.max_elev_diff > 0:
    selected_diff = ds.xph_elev_diffs.where(ds.phase_wrap_factor == ds.ph_idx)
    ds = ds.assign(exclude_mask=ds.exclude_mask | (
        abs(selected_diff) >= st.session_state.max_elev_diff).any("phase_wrap_factor"))
dem_transect(
    ds,
    ax=ax,
    selected_phase_only=not st.session_state.show_other,
    dem_file_name_or_path=dem,
)
# result = to_l2(ds, out_vars={"xph_elevs": "height", "xph_dists": "off_nadir"})
plt.xlim(result.off_nadir.min() - 2_000, result.off_nadir.max() + 2_000)
plt.ylim(result.height.min() - 25, result.height.max() + 25)
fig_html = mpld3.fig_to_html(fig)
components.html(fig_html, height=600)
