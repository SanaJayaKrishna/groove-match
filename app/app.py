"""
Streamlit UI of the avatar POC: entry point with the page navigation.

    streamlit run app/app.py          (port and address come from .streamlit/config.toml: 0.0.0.0:8520)

Pages: Cameras (live pose from the Basler cameras, phase 1), Pose engines (compare and choose the pose network), Avatar (a 3D avatar driven by the pose, phase 2) and
3D setup (several cameras: lens and room calibration, live triangulated 3D pose) and Dance game (Groove
Match: follow the guide, scored on one camera's pose).
"""
import streamlit as st

st.set_page_config(page_title="Groove Match", layout="wide")
page = st.navigation([
    st.Page("cameras.py", title="Cameras", icon=":material/videocam:", url_path="cameras", default=True),
    st.Page("engines.py", title="Pose engines", icon=":material/compare:", url_path="engines"),
    st.Page("avatar.py", title="Avatar", icon=":material/accessibility_new:", url_path="avatar"),
    st.Page("rig3d.py", title="3D setup", icon=":material/3d_rotation:", url_path="rig3d"),
    st.Page("game.py", title="Dance game", icon=":material/sports_gymnastics:", url_path="game"),
])
page.run()
