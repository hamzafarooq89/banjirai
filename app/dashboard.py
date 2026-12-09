"""Responder dashboard.  Run:  streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from banjirai import db, risk  # noqa: E402

st.set_page_config(page_title="BanjirAI", page_icon="🌊", layout="wide")
con = db.connect()

SEV_COLOR = {"no_flood": "#9e9e9e", "ankle": "#4fc3f7", "knee": "#1e88e5", "waist": "#fb8c00",
             "above_waist": "#d32f2f"}
RISK_COLOR = {"Low": "#66bb6a", "Medium": "#fdd835", "High": "#fb8c00", "Severe": "#c62828"}

st.title("🌊 BanjirAI: Verified Flood Reports and Risk")
st.caption("AI-verified citizen flood reports for responders. Supports SDG 11.5.")

with st.sidebar:
    hours = st.slider("Show reports from last (hours)", 1, 168, 48)
    statuses = st.multiselect("Status", ["verified", "needs_review", "rejected"],
                              default=["verified", "needs_review"])
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
    use_weather = st.checkbox("Add rainfall forecast to risk (Open-Meteo)", value=True)

rows = [r for r in db.fetch(con, since_hours=hours)
        if r["status"] in statuses and (r["confidence"] or 0) >= min_conf]
if any(r["is_demo"] for r in rows):
    st.warning("DEMO DATA: some reports on this map are sample records from scripts/seed_demo.py, "
               "not real floods.")

all_recent = db.fetch(con, since_hours=hours)
areas = risk.area_risk(all_recent, use_weather=use_weather)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reports shown", len(rows))
c2.metric("Verified", sum(r["status"] == "verified" for r in all_recent))
c3.metric("Waiting for review", sum(r["status"] == "needs_review" for r in all_recent))
c4.metric("High / Severe areas", sum(a["risk_level"] in ("High", "Severe") for a in areas))

tab_map, tab_review, tab_risk, tab_test = st.tabs(["Map", "Review queue", "Risk areas", "Test a photo"])

with tab_map:
    center = [rows[0]["lat"], rows[0]["lon"]] if rows else [4.2, 102.0]
    m = folium.Map(location=center, zoom_start=12 if rows else 6, tiles="OpenStreetMap")
    for a in areas:
        folium.Circle([a["lat"], a["lon"]], radius=600, color=RISK_COLOR[a["risk_level"]], fill=True,
                      fill_opacity=0.15, tooltip=f"Risk {a['risk_level']} (score {a['risk_score']})").add_to(m)
    for r in rows:
        if r["lat"] is None:
            continue
        folium.CircleMarker(
            [r["lat"], r["lon"]], radius=7 + 3 * (r["urgency"] == "high"),
            color="black" if r["status"] == "needs_review" else SEV_COLOR[r["severity"]],
            weight=2, fill=True, fill_color=SEV_COLOR[r["severity"]],
            fill_opacity=0.25 + 0.7 * (r["confidence"] or 0),
            popup=folium.Popup(f"<b>#{r['id']}</b> {r['severity']} ({r['confidence']:.0%})<br>"
                               f"{r['status']} | urgency {r['urgency']}<br>{r['text'] or ''}", max_width=260),
        ).add_to(m)
    st_folium(m, height=560, use_container_width=True)
    st.caption("Pin colour = water level. Fill strength = AI confidence. Black ring = waiting for review. "
               "Large circles = risk areas.")

with tab_review:
    queue = db.fetch(con, status="needs_review", since_hours=hours)
    if not queue:
        st.success("No reports waiting for review.")
    for r in queue[:30]:
        with st.container(border=True):
            a, b, c = st.columns([1, 1, 2])
            p = Path(r["image_path"]) if r["image_path"] else None
            if p is not None and p.is_file():
                a.image(str(p), caption="Photo", width="stretch")
                cam = p.with_name(p.stem + "_cam.jpg")
                if cam.exists():
                    b.image(str(cam), caption="Grad-CAM: where the AI looked", width="stretch")
            c.markdown(f"**#{r['id']}**  {r['severity']}  |  confidence {r['confidence']:.0%}  |  "
                       f"urgency {r['urgency']}\n\n_{r['text'] or 'no text'}_")
            c.markdown("**Why flagged:** " + "; ".join(r["reasons"]))
            if c.button("✅ Verify", key=f"v{r['id']}"):
                db.set_status(con, r["id"], "verified")
                st.rerun()
            if c.button("❌ Reject", key=f"x{r['id']}"):
                db.set_status(con, r["id"], "rejected")
                st.rerun()

with tab_risk:
    if not areas:
        st.info("Not enough verified reports close together to form a risk area yet.")
    else:
        df = pd.DataFrame([{**{k: v for k, v in a.items() if k != "rain_forecast"},
                            "rain_24h_mm": (a["rain_forecast"] or {}).get("rain_total_mm")} for a in areas])
        st.dataframe(df, width="stretch", hide_index=True)
        for a in areas:
            if a["risk_level"] in ("High", "Severe"):
                st.error(risk.alert_message(a))

with tab_test:
    st.write("Upload a photo to see what the AI decides. Needs a trained model in models/floodnet.pt.")
    up = st.file_uploader("Flood photo", type=["jpg", "jpeg", "png"])
    txt = st.text_input("Message (Malay or English)", "Banjir paras lutut, tolong")
    if up is not None:
        try:
            from banjirai.verifier import ReportVerifier
            if "verifier" not in st.session_state:
                st.session_state.verifier = ReportVerifier()
            img = Image.open(up)
            res = st.session_state.verifier.verify(img, txt, known_hashes=db.all_hashes(con))
            x, y = st.columns(2)
            x.image(img, caption="Photo", width="stretch")
            y.image(res.pop("gradcam_image"), caption="Grad-CAM", width="stretch")
            st.json({k: v for k, v in res.items() if k != "text"})
        except FileNotFoundError as e:
            st.error(str(e))
