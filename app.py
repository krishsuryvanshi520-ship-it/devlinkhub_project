import io
import uuid
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from ai_engine import (
    build_root_cause_hypothesis,
    calculate_risk_score,
    classify_complaint,
    cluster_complaints,
    find_similar_complaints,
)
from database import DB_PATH, fetch_all, initialize_database, insert_complaint
from sample_data import build_synthetic_submission, reset_demo


st.set_page_config(
    page_title="GrievanceIQ",
    page_icon="G",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
:root { --navy:#10233f; --blue:#3b73df; --ink:#1c2940; --muted:#718096; --line:#e8edf5; }
.stApp { background:#f7f9fc; color:var(--ink); }
[data-testid="stHeader"] { background:transparent; height:0; }
[data-testid="stToolbar"] { visibility:hidden; }
footer { visibility:hidden; }
#MainMenu { visibility:hidden; }
[data-testid="stSidebar"] {
    background:#ffffff;
    border-right:1px solid var(--line);
    width:248px;
}
[data-testid="stSidebar"] * { color:var(--ink); }
[data-testid="stSidebarContent"] { padding:1.35rem 1rem; }
.block-container { max-width:1320px; padding:1.75rem 2rem 3rem; }
.brand { font-size:1.45rem; font-weight:800; letter-spacing:-.035em; color:var(--navy); margin:.15rem .4rem 0; }
.tagline { color:var(--muted); font-size:.76rem; line-height:1.45; margin:.25rem .4rem 1.35rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.18rem; }
[data-testid="stSidebar"] [role="radio"] {
    width:100%;
    min-height:42px;
    padding:.55rem .7rem;
    border-radius:8px;
    border:1px solid transparent;
}
[data-testid="stSidebar"] [role="radio"]:has(input:checked) {
    background:#edf3ff;
    border-color:#dce7fb;
}
[data-testid="stSidebar"] [role="radio"]:has(input:checked) label { color:#315eaf; font-weight:700; }
[data-testid="stSidebar"] [role="radio"] > div:first-child { display:none; }
.hero {
    background:white;
    border:1px solid var(--line);
    border-left:4px solid var(--blue);
    border-radius:10px;
    padding:1.15rem 1.25rem;
    margin-bottom:1.25rem;
    box-shadow:0 2px 8px rgba(24,44,82,.025);
}
.hero h2 { margin:0 0 .25rem; color:var(--navy); font-size:1.45rem; }
.hero p { margin:0; color:var(--muted); font-size:.9rem; }
.kpi { background:white; border:1px solid var(--line); border-radius:10px; padding:1rem;
       min-height:108px; box-shadow:0 2px 8px rgba(24,44,82,.025); }
.kpi-label { color:var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.06em; }
.kpi-value { color:var(--navy); font-size:1.65rem; font-weight:800; margin:.18rem 0; }
.kpi-note { color:#96a1b1; font-size:.76rem; }
.section-card { background:white; border:1px solid var(--line); border-radius:10px; padding:1rem; }
div[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:10px; padding:12px;
                              box-shadow:0 2px 8px rgba(24,44,82,.025); }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
.stButton>button { border-radius:7px; min-height:38px; font-weight:650; border:1px solid #d9e1ed; }
.stButton>button[kind="primary"] { background:var(--blue); border-color:var(--blue); color:white; }
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div { border-radius:7px; }
.stTabs [data-baseweb="tab-list"] { gap:.35rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border-radius:7px 7px 0 0; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:9px; background:white; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def initialize_app():
    initialize_database()
    count = fetch_all("SELECT COUNT(*) AS count FROM complaints")[0]["count"]
    if count == 0:
        reset_demo()


initialize_app()


def complaints_df():
    rows = fetch_all("SELECT * FROM complaints ORDER BY complaint_date DESC, created_at DESC")
    return pd.DataFrame(rows)


def filtered_complaints(df):
    if df.empty:
        return df
    if "filter_departments" in st.session_state:
        pass
    return df


def kpi_card(label, value, note, color="#1768e5"):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{color}">{value}</div>'
        f'<div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def apply_filters(df, prefix="global"):
    if df.empty:
        return df
    c1, c2, c3, c4 = st.columns(4)
    departments = ["All"] + sorted(df["department"].dropna().unique().tolist())
    locations = ["All"] + sorted(df["location"].dropna().unique().tolist())
    statuses = ["All"] + sorted(df["status"].dropna().unique().tolist())
    department = c1.selectbox("Department", departments, key=f"{prefix}_department")
    location = c2.selectbox("Location", locations, key=f"{prefix}_location")
    status = c3.selectbox("Status", statuses, key=f"{prefix}_status")
    min_date = pd.to_datetime(df["complaint_date"]).min().date()
    max_date = pd.to_datetime(df["complaint_date"]).max().date()
    date_range = c4.date_input("Date range", (min_date, max_date), key=f"{prefix}_dates")
    result = df.copy()
    if department != "All":
        result = result[result["department"] == department]
    if location != "All":
        result = result[result["location"] == location]
    if status != "All":
        result = result[result["status"] == status]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        dates = pd.to_datetime(result["complaint_date"])
        result = result[(dates >= start) & (dates <= end)]
    return result


with st.sidebar:
    st.markdown('<div class="brand">GrievanceIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="tagline">From Complaints to Causes. From Causes to Prevention.</div>', unsafe_allow_html=True)
    st.warning("Public demo: use fictional details only. Submissions are visible to visitors.")
    page = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Submit Complaint",
            "All Complaints",
            "AI Intelligence Center",
            "Root Cause Explorer",
            "Risk Prediction",
            "Preventive Actions",
            "Reports and Analytics",
            "About GrievanceIQ",
        ],
        label_visibility="collapsed",
    )


if page == "Overview Dashboard":
    st.markdown('<div class="hero"><h2>Operations overview</h2><p>Monitor complaint demand, unresolved risk, and prevention progress.</p></div>', unsafe_allow_html=True)
    df = complaints_df()
    total = len(df)
    pending = int(df["status"].isin(["Open", "In Progress"]).sum()) if not df.empty else 0
    resolved = int(df["status"].eq("Resolved").sum()) if not df.empty else 0
    repeated = int(df.duplicated(subset=["department", "location"], keep=False).sum()) if not df.empty else 0
    root_count = fetch_all("SELECT COUNT(*) AS count FROM root_causes")[0]["count"]
    action_count = fetch_all("SELECT COUNT(*) AS count FROM corrective_actions WHERE status != 'Completed'")[0]["count"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: kpi_card("Total complaints", total, "All registered records")
    with c2: kpi_card("Pending", pending, "Open or in progress")
    with c3: kpi_card("Resolved", resolved, "Completed resolutions")
    with c4: kpi_card("Repeated", repeated, "Similar department/location records")
    with c5: kpi_card("Active root causes", root_count, "Hypotheses and verified causes")
    with c6: kpi_card("Active actions", action_count, "Prevention work in progress")

    st.write("")
    left, right = st.columns(2)
    if not df.empty:
        dept = df.groupby("department").size().reset_index(name="Complaints")
        fig = px.bar(dept, x="department", y="Complaints", color="Complaints",
                     color_continuous_scale=["#a9c9f5", "#1768e5"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", margin=dict(l=20,r=20,t=20,b=20))
        left.plotly_chart(fig, use_container_width=True)
        trend = df.copy()
        trend["date"] = pd.to_datetime(trend["complaint_date"]).dt.date
        daily = trend.groupby("date").size().reset_index(name="Complaints")
        fig2 = px.area(daily, x="date", y="Complaints", color_discrete_sequence=["#1768e5"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", margin=dict(l=20,r=20,t=20,b=20))
        right.plotly_chart(fig2, use_container_width=True)
    st.subheader("Recent complaints")
    st.dataframe(df[["id", "title", "department", "location", "status", "priority", "complaint_date"]].head(12),
                 use_container_width=True, hide_index=True)


elif page == "Submit Complaint":
    st.markdown('<div class="hero"><h2>Submit a demo complaint</h2><p>Use fictional details only. Do not enter real names, contact information, or confidential material.</p></div>', unsafe_allow_html=True)
    with st.form("complaint_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        title = c1.text_input("Complaint title")
        department = c2.selectbox("Department", [r["name"] for r in fetch_all("SELECT name FROM departments ORDER BY name")])
        description = st.text_area("Detailed description", height=130)
        c3, c4 = st.columns(2)
        location = c3.text_input("Location / Branch / Building")
        complaint_date = c4.date_input("Complaint date", date.today())
        synthetic_confirmation = st.checkbox(
            "I confirm this is fictional demo data and contains no personal or confidential information."
        )
        submitted = st.form_submit_button("Submit complaint", type="primary")

    if submitted:
        if not title.strip() or not description.strip() or not location.strip():
            st.error("Please complete the title, description, and location fields.")
        elif not synthetic_confirmation:
            st.error("Confirm that this is fictional demo data before submitting.")
        else:
            analysis = classify_complaint(title, description)
            complaint_id = f"GQI-{uuid.uuid4().hex[:8].upper()}"
            record = build_synthetic_submission(
                complaint_id,
                title.strip(),
                description.strip(),
                department,
                location.strip(),
                complaint_date.isoformat(),
                analysis,
                synthetic_confirmation,
            )
            try:
                insert_complaint(record)
                from database import get_connection
                with get_connection() as conn:
                    conn.execute(
                        "INSERT INTO complaint_analysis "
                        "(complaint_id, category, keywords, priority, main_issue, risk_score, risk_level, risk_reasons) "
                        "VALUES (?, ?, ?, ?, ?, 0, 'Low', '')",
                        (complaint_id, analysis["category"], analysis["keywords"], analysis["priority"], analysis["main_issue"]),
                    )
                    conn.commit()
                st.success(f"Complaint submitted successfully. Reference: **{complaint_id}**")
                st.info(f"Initial classification: **{analysis['category']}** | Priority: **{analysis['priority']}**")
                st.caption(analysis["reason"])
                df = complaints_df()
                matches = find_similar_complaints(f"{title} {description}", df.to_dict("records"), threshold=0.12, exclude_id=complaint_id)
                if matches:
                    st.warning("Possible related historical complaints — administrator verification is required.")
                    st.dataframe(pd.DataFrame(matches), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"The complaint could not be saved: {exc}")


elif page == "All Complaints":
    st.markdown('<div class="hero"><h2>Complaint registry</h2><p>Review, filter, and update registered complaints.</p></div>', unsafe_allow_html=True)
    df = complaints_df()
    df = apply_filters(df, "all")
    st.caption(f"{len(df)} complaint(s) displayed")
    if df.empty:
        st.info("No complaints match the selected filters.")
    else:
        display = df[["id", "title", "department", "location", "status", "priority", "complaint_date", "is_synthetic"]]
        st.dataframe(display, use_container_width=True, hide_index=True)
        selected = st.selectbox("Select complaint to update", df["id"].tolist())
        c1, c2 = st.columns(2)
        new_status = c1.selectbox("Status", ["Open", "In Progress", "Resolved", "Closed"])
        new_priority = c2.selectbox("Priority", ["Low", "Medium", "High", "Critical"])
        resolution = st.text_area("Resolution or update note")
        if st.button("Save complaint update", type="primary"):
            from database import get_connection
            now = datetime.now().isoformat(timespec="seconds")
            resolution_date = now if new_status == "Resolved" else None
            with get_connection() as conn:
                conn.execute(
                    "UPDATE complaints SET status=?, priority=?, resolution=?, resolution_date=?, updated_at=? WHERE id=?",
                    (new_status, new_priority, resolution or None, resolution_date, now, selected),
                )
                conn.execute(
                    "UPDATE complaint_analysis SET priority=? WHERE complaint_id=?",
                    (new_priority, selected),
                )
                conn.commit()
            st.success("Complaint updated.")
            st.rerun()


elif page == "AI Intelligence Center":
    st.markdown('<div class="hero"><h2>AI Intelligence Center</h2><p>Find semantic matches and classify complaints using explainable rules and TF-IDF.</p></div>', unsafe_allow_html=True)
    df = complaints_df()
    if df.empty:
        st.info("Add complaints to begin AI analysis.")
    else:
        selected = st.selectbox("Choose a complaint", df["id"].tolist(),
                                format_func=lambda cid: f"{cid} — {df.loc[df['id']==cid, 'title'].iloc[0]}")
        threshold = st.slider("Possible-duplicate similarity threshold", 0.05, 0.80, 0.18, 0.01)
        row = df[df["id"] == selected].iloc[0].to_dict()
        c1, c2 = st.columns([1, 2])
        analysis = classify_complaint(row["title"], row["description"])
        c1.metric("AI category", analysis["category"])
        c1.metric("AI priority", analysis["priority"])
        c1.caption(analysis["reason"])
        c2.write("**Keywords:** " + (analysis["keywords"] or "None"))
        c2.write("**Description:** " + row["description"])
        matches = find_similar_complaints(
            f"{row['title']} {row['description']}",
            df.to_dict("records"),
            threshold=threshold,
            exclude_id=selected,
        )
        st.subheader("Possible duplicate and related complaints")
        if matches:
            st.dataframe(pd.DataFrame(matches), use_container_width=True, hide_index=True)
        else:
            st.success("No historical complaint passed the configured similarity threshold.")


elif page == "Root Cause Explorer":
    st.markdown('<div class="hero"><h2>Root Cause Explorer</h2><p>AI hypotheses require administrator verification; they are never presented as confirmed facts.</p></div>', unsafe_allow_html=True)
    df = complaints_df()
    if df.empty:
        st.info("No complaint data is available.")
    else:
        c1, c2 = st.columns([1, 3])
        cluster_count = c1.slider("Number of clusters", 2, min(8, max(2, len(df))), min(6, max(2, len(df))))
        clustered = cluster_complaints(df.to_dict("records"), k=cluster_count)
        cluster_ids = sorted(set(row["cluster"] for row in clustered))
        chosen = c2.selectbox("Root-cause cluster", cluster_ids,
                              format_func=lambda cid: f"Cluster {cid + 1}")
        members = [row for row in clustered if row["cluster"] == chosen]
        hypothesis = build_root_cause_hypothesis(members)
        st.subheader(hypothesis["title"])
        st.warning("Status: AI-generated hypothesis — verification is required.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Supporting complaints", len(members))
        m2.metric("Confidence", f"{hypothesis['confidence']}%")
        m3.metric("Primary department", hypothesis["department"])
        st.write("**Evidence:**", hypothesis["evidence"])
        st.write("**Alternative explanations:**", hypothesis["alternatives"])
        st.write("**Recommended investigation:**", hypothesis["investigation"])
        st.dataframe(pd.DataFrame(members)[["id", "title", "department", "location", "status", "complaint_date"]],
                     use_container_width=True, hide_index=True)
        c3, c4 = st.columns(2)
        status = c3.selectbox("Hypothesis status", ["Hypothesis", "Verified", "Rejected"])
        title_override = c4.text_input("Potential root cause title", hypothesis["title"])
        if st.button("Save root-cause assessment", type="primary"):
            now = datetime.now().isoformat(timespec="seconds")
            from database import get_connection
            with get_connection() as conn:
                cur = conn.execute(
                    "INSERT INTO root_causes "
                    "(title,status,description,evidence,confidence,alternative_causes,investigation,cluster_key,created_at,updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (title_override, status, hypothesis["description"], hypothesis["evidence"],
                     hypothesis["confidence"], hypothesis["alternatives"], hypothesis["investigation"],
                     f"cluster-{chosen}", now, now),
                )
                root_id = cur.lastrowid
                conn.executemany(
                    "INSERT OR REPLACE INTO complaint_clusters "
                    "(complaint_id, root_cause_id, cluster_label, similarity_score) VALUES (?,?,?,?)",
                    [(row["id"], root_id, f"Cluster {chosen + 1}", 1.0) for row in members],
                )
                conn.commit()
            st.success("Root-cause assessment saved.")


elif page == "Risk Prediction":
    st.markdown('<div class="hero"><h2>Repeat-complaint risk</h2><p>Transparent rule-based risk scoring using historical complaint patterns.</p></div>', unsafe_allow_html=True)
    df = complaints_df()
    if df.empty:
        st.info("No complaints are available for risk analysis.")
    else:
        df = apply_filters(df, "risk")
        output = []
        for row in df.to_dict("records"):
            count = int(((df["department"] == row["department"]) & (df["location"] == row["location"])).sum())
            score, level, reasons = calculate_risk_score(row, recent_count=count)
            output.append({
                "Complaint ID": row["id"],
                "Title": row["title"],
                "Department": row["department"],
                "Location": row["location"],
                "Risk score": score,
                "Risk level": level,
                "Reasons": "; ".join(reasons),
            })
        risk_df = pd.DataFrame(output).sort_values("Risk score", ascending=False)
        st.dataframe(risk_df, use_container_width=True, hide_index=True)
        fig = px.histogram(risk_df, x="Risk level", color="Risk level",
                           color_discrete_map={"Low":"#64b5f6","Medium":"#ffb74d","High":"#ef6c00","Critical":"#d32f2f"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)


elif page == "Preventive Actions":
    st.markdown('<div class="hero"><h2>Preventive action workflow</h2><p>Assign work, verify outcomes, and monitor whether complaints decrease after intervention.</p></div>', unsafe_allow_html=True)
    root_causes = fetch_all("SELECT * FROM root_causes ORDER BY created_at DESC")
    tab1, tab2, tab3 = st.tabs(["Create action", "Track actions", "Post-action verification"])
    with tab1:
        if not root_causes:
            st.info("Save a root-cause assessment before creating a corrective action.")
        else:
            root_labels = {f"{r['id']} — {r['title']}": r["id"] for r in root_causes}
            selected_root = st.selectbox("Potential root cause", list(root_labels))
            c1, c2 = st.columns(2)
            title = c1.text_input("Action title")
            department = c2.selectbox("Responsible department", [r["name"] for r in fetch_all("SELECT name FROM departments ORDER BY name")])
            c3, c4 = st.columns(2)
            owner = c3.text_input("Action owner")
            deadline = c4.date_input("Deadline", date.today() + timedelta(days=14))
            if st.button("Create preventive action", type="primary"):
                if not title.strip() or not owner.strip():
                    st.error("Action title and owner are required.")
                else:
                    now = datetime.now().isoformat(timespec="seconds")
                    from database import get_connection
                    with get_connection() as conn:
                        conn.execute(
                            "INSERT INTO corrective_actions "
                            "(root_cause_id,title,responsible_department,owner,deadline,status,action_start_date,created_at,updated_at)"
                            " VALUES (?,?,?,?,?,?,?,?,?)",
                            (root_labels[selected_root], title.strip(), department, owner.strip(),
                             deadline.isoformat(), "Planned", date.today().isoformat(), now, now),
                        )
                        conn.commit()
                    st.success("Preventive action created.")
    with tab2:
        actions = fetch_all(
            "SELECT a.*, r.title AS root_cause_title FROM corrective_actions a "
            "LEFT JOIN root_causes r ON r.id=a.root_cause_id ORDER BY a.created_at DESC"
        )
        if not actions:
            st.info("No corrective actions have been created.")
        else:
            for action in actions:
                with st.expander(f"{action['title']} — {action['status']}"):
                    st.write(f"**Root cause:** {action['root_cause_title'] or 'Not linked'}")
                    c1, c2, c3 = st.columns(3)
                    status = c1.selectbox("Status", ["Planned", "In Progress", "Completed", "Blocked"],
                                           index=["Planned", "In Progress", "Completed", "Blocked"].index(action["status"]),
                                           key=f"status_{action['id']}")
                    owner = c2.text_input("Owner", action["owner"] or "", key=f"owner_{action['id']}")
                    deadline = c3.date_input("Deadline",
                                              pd.to_datetime(action["deadline"]).date() if action["deadline"] else date.today(),
                                              key=f"deadline_{action['id']}")
                    if st.button("Update action", key=f"update_{action['id']}"):
                        now = datetime.now().isoformat(timespec="seconds")
                        from database import get_connection
                        with get_connection() as conn:
                            conn.execute(
                                "UPDATE corrective_actions SET status=?,owner=?,deadline=?,updated_at=? WHERE id=?",
                                (status, owner, deadline.isoformat(), now, action["id"]),
                            )
                            conn.commit()
                        st.success("Action updated.")
                        st.rerun()
    with tab3:
        actions = fetch_all("SELECT id,title,status,action_start_date FROM corrective_actions ORDER BY created_at DESC")
        if not actions:
            st.info("Create an action before recording post-action monitoring.")
        else:
            action_labels = {f"{a['id']} — {a['title']}": a["id"] for a in actions}
            selected_action = st.selectbox("Action", list(action_labels), key="verify_action")
            action_id = action_labels[selected_action]
            action = next(a for a in actions if a["id"] == action_id)
            c1, c2 = st.columns(2)
            before_count = c1.number_input("Complaints before intervention", min_value=0, value=10)
            after_count = c2.number_input("Complaints after intervention", min_value=0, value=4)
            c3, c4 = st.columns(2)
            start = c3.date_input("Observation start", date.today() - timedelta(days=30))
            end = c4.date_input("Observation end", date.today())
            outcome = st.selectbox("Outcome", ["Improved", "No clear change", "Worsened", "Needs further investigation"])
            notes = st.text_area("Verification notes")
            if st.button("Record verification", type="primary"):
                reduction = before_count - after_count
                conclusion = ("The observed complaint count decreased."
                              if reduction > 0 else "No complaint-count reduction was observed."
                              if reduction == 0 else "The observed complaint count increased.")
                now = datetime.now().isoformat(timespec="seconds")
                from database import get_connection
                with get_connection() as conn:
                    conn.execute(
                        "INSERT INTO action_verifications "
                        "(action_id,outcome,before_count,after_count,observation_start,observation_end,conclusion,notes,created_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?)",
                        (action_id, outcome, before_count, after_count, start.isoformat(), end.isoformat(),
                         conclusion, notes, now),
                    )
                    conn.execute(
                        "UPDATE corrective_actions SET verification_notes=?,updated_at=? WHERE id=?",
                        (f"{outcome}: {notes}", now, action_id),
                    )
                    conn.commit()
                st.success("Verification recorded.")
                st.caption(conclusion + " This observation does not prove causation.")


elif page == "Reports and Analytics":
    st.markdown('<div class="hero"><h2>Reports and Analytics</h2><p>Export and analyze operational complaint trends.</p></div>', unsafe_allow_html=True)
    df = complaints_df()
    df = apply_filters(df, "reports")
    if df.empty:
        st.info("No records match the report filters.")
    else:
        c1, c2 = st.columns(2)
        status_counts = df.groupby("status").size().reset_index(name="Count")
        c1.plotly_chart(px.pie(status_counts, names="status", values="Count", hole=.55),
                        use_container_width=True)
        resolution = df[df["resolution_date"].notna()].copy()
        if not resolution.empty:
            resolution["days"] = (
                pd.to_datetime(resolution["resolution_date"]) -
                pd.to_datetime(resolution["complaint_date"])
            ).dt.days
            c2.plotly_chart(px.histogram(resolution, x="days", nbins=12,
                                         color_discrete_sequence=["#1768e5"]),
                            use_container_width=True)
        else:
            c2.info("No resolved complaints are available for resolution-time analysis.")
        st.subheader("Filtered complaint report")
        st.dataframe(df, use_container_width=True, hide_index=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV report", csv, "grievanceiq_report.csv", "text/csv")


elif page == "About GrievanceIQ":
    st.markdown('<div class="hero"><h2>About GrievanceIQ</h2><p>Intelligent prevention for recurring organizational problems.</p></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown("""
### Core approach
- TF-IDF and cosine similarity identify possible duplicate or related complaints.
- Rule-based classification provides explainable category and priority assignments.
- K-Means clusters related records by text patterns.
- Department, location, status, and frequency evidence support root-cause hypotheses.
- Repeat risk is calculated with a transparent weighted rule score.
""")
    c2.markdown("""
### Responsible use
- Similarity does not prove duplication.
- Root causes are hypotheses until an authorized administrator verifies them.
- Complaint-count changes describe observations and do not prove causation.
- Synthetic records are clearly labeled and were designed for demonstration.
""")
    st.subheader("Demo data")
    st.write("The database contains controlled synthetic complaints for a fictional college environment.")
    if st.button("Reset demo data"):
        reset_demo()
        st.success("The demo database was reset to 160 synthetic complaints.")
        st.rerun()
