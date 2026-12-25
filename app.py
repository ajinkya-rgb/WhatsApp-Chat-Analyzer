
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from pathlib import Path

# PAGE SETTINGS
st.set_page_config(
    page_title="WhatsApp Chat Analyzer",
    page_icon="💬",
    layout="wide"
)

# PROFESSIONAL DASHBOARD DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17243a);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
}

h1 {
    color: #25D366 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #e2e8f0 !important;
}

[data-testid="stMetric"] {
    background: #1e2d42;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #30445f;
}

[data-testid="stMetricValue"] {
    color: #25D366;
}

.stButton button, .stDownloadButton button {
    background-color: #25D366;
    color: #101827;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stCaption {
    color: #94a3b8;
}

hr {
    border-color: #30445f;
}
</style>
""", unsafe_allow_html=True)


st.title("💬 WhatsApp Group Chat Analyzer")
st.caption("Analyze group conversations and discover communication patterns.")

# STOP WORDS
stop_words = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or",
    "to", "of", "in", "on", "for", "it", "this", "that", "i",
    "you", "he", "she", "we", "they", "me", "my", "your",
    "hai", "he", "ka", "ki", "ko", "ke", "me", "mein",
    "kya", "nahi", "na", "hu", "ho", "ha", "haan", "the",
    "bhai", "yes", "no", "ok", "okay"
}

# CHAT FILE READER
def read_chat(file):
    lines = file.read().decode("utf-8", errors="ignore").splitlines()

    messages = []
    current_message = None

    pattern = r"^(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2}\s?(?:[apAP][mM])?)\s+-\s+([^:]+):\s?(.*)$"

    for line in lines:
        match = re.match(pattern, line)

        if match:
            if current_message:
                messages.append(current_message)

            date, time, user, message = match.groups()

            try:
                timestamp = pd.to_datetime(
                    date + " " + time,
                    dayfirst=True
                )
            except:
                current_message = None
                continue

            current_message = {
                "Date": timestamp,
                "User": user.strip(),
                "Message": message.strip()
            }

        elif current_message:
            current_message["Message"] += " " + line.strip()

    if current_message:
        messages.append(current_message)

    return pd.DataFrame(messages)


# FILE UPLOAD
uploaded_file = st.file_uploader(
    "Upload WhatsApp exported TXT file",
    type=["txt"]
)

if uploaded_file is None:
    sample_path = Path("data/WhatsApp_chat.txt")

    if sample_path.exists():
        uploaded_file = sample_path.open("rb")
        st.info("Using the included sample chat file.")
    else:
        st.warning("Please upload a WhatsApp TXT file.")
        st.stop()

df = read_chat(uploaded_file)

if df.empty:
    st.error("No messages found. Please check your TXT file format.")
    st.stop()

# DATA CLEANING
df["Date"] = pd.to_datetime(df["Date"])
df["Hour"] = df["Date"].dt.hour
df["Day"] = df["Date"].dt.day_name()
df["Word_Count"] = df["Message"].apply(
    lambda x: len(x.split())
)

df["Message"] = df["Message"].fillna("")

# SIDEBAR
st.sidebar.title("Analysis Filters")

users = sorted(df["User"].unique())

selected_users = st.sidebar.multiselect(
    "Select group members",
    users,
    default=users
)

df = df[df["User"].isin(selected_users)].copy()

if df.empty:
    st.warning("Select at least one group member.")
    st.stop()

# MAIN METRICS
st.subheader("📊 Group Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Messages", len(df))
col2.metric("Total Members", df["User"].nunique())
col3.metric("Total Words", int(df["Word_Count"].sum()))
col4.metric("Average Words", round(df["Word_Count"].mean(), 1))

st.divider()

# INDIVIDUAL ACTIVITY
st.subheader("👥 Individual Messaging Activity")

user_counts = df["User"].value_counts()

st.bar_chart(user_counts)

# POPULAR WORDS
st.subheader("🔥 Most Popular Words")

all_words = re.findall(
    r"\b[a-zA-Z]{3,}\b",
    " ".join(df["Message"].astype(str)).lower()
)

filtered_words = [
    word for word in all_words
    if word not in stop_words
]

word_counts = Counter(filtered_words)

top_words = pd.DataFrame(
    word_counts.most_common(10),
    columns=["Word", "Count"]
)

if not top_words.empty:
    st.bar_chart(top_words.set_index("Word"))
else:
    st.info("Not enough words to display.")

# ACTIVE HOURS
st.subheader("⏰ Active Hours")

hour_counts = df["Hour"].value_counts().sort_index()

st.line_chart(hour_counts)

# RESPONSE PATTERNS
st.subheader("💬 Response Patterns")

response_data = df.sort_values("Date").copy()

response_data["Next_User"] = response_data["User"].shift(-1)
response_data["Time_Gap"] = (
    response_data["Date"].shift(-1) - response_data["Date"]
).dt.total_seconds() / 60

responses = response_data[
    (response_data["User"] != response_data["Next_User"]) &
    (response_data["Time_Gap"] >= 0) &
    (response_data["Time_Gap"] <= 60)
]

if not responses.empty:
    st.metric(
        "Quick reply transitions",
        len(responses)
    )
    st.caption(
        "Counts consecutive messages from different people within 60 minutes; "
        "this is an approximate conversation measure, not proof of a direct reply."
    )
else:
    st.info("No quick reply transitions found.")

# NUMPY ACTIVITY HEATMAP
st.subheader("🌡️ Group Activity Heatmap")

days = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

heatmap_data = np.zeros((7, 24), dtype=int)

for _, row in df.iterrows():
    day_index = row["Date"].dayofweek
    hour_index = row["Hour"]
    heatmap_data[day_index, hour_index] += 1

fig, ax = plt.subplots(figsize=(14, 5))

sns.heatmap(
    heatmap_data,
    cmap="YlOrRd",
    xticklabels=range(24),
    yticklabels=days,
    annot=True,
    fmt="d",
    ax=ax
)

ax.set_xlabel("Hour of Day")
ax.set_ylabel("Day of Week")
ax.set_title("Messages by Day and Hour")

st.pyplot(fig)
plt.close(fig)

# PERSONALITY ARCHETYPES
st.subheader("🎭 Member Personality Archetypes")

for user in users:
    user_df = df[df["User"] == user]

    total = len(user_df)
    avg_words = user_df["Word_Count"].mean()
    question_count = user_df["Message"].str.contains(
        r"\?", regex=True
    ).sum()

    question_ratio = question_count / max(total, 1)

    if total == user_counts.max():
        archetype = "The Active Leader 👑"
    elif avg_words > 10:
        archetype = "The Storyteller 📖"
    elif question_ratio > 0.25:
        archetype = "The Curious One 🔍"
    elif avg_words < 4:
        archetype = "The Short Replier ⚡"
    else:
        archetype = "The Balanced Member 🤝"

    st.write(f"**{user}:** {archetype}")

st.divider()

# FINAL REPORT
st.subheader("📄 Analysis Summary")

st.write(
    f"""
    - Total messages analyzed: **{len(df)}**
    - Group members analyzed: **{df['User'].nunique()}**
    - Most active member: **{user_counts.idxmax()}**
    - Most active hour: **{hour_counts.idxmax()}:00**
    - Total words analyzed: **{int(df['Word_Count'].sum())}**
    """
)

st.success("WhatsApp Chat Analysis Completed Successfully! 🎉")

# DOWNLOAD REPORT DATA
csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Analysis Data (CSV)",
    data=csv_data,
    file_name="whatsapp_analysis.csv",
    mime="text/csv"
)

import io
import csv
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, LongTable, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import inch

# Create PDF report
pdf_buffer = io.BytesIO()

pdf = SimpleDocTemplate(
    pdf_buffer,
    pagesize=landscape(A4),
    rightMargin=30,
    leftMargin=30,
    topMargin=30,
    bottomMargin=30
)

styles = getSampleStyleSheet()
story = []

story.append(Paragraph("WhatsApp Group Chat Analysis Report", styles["Title"]))
story.append(Spacer(1, 15))
story.append(Paragraph("Analysis of WhatsApp chat data", styles["Normal"]))
story.append(Spacer(1, 20))

# Add CSV analysis data to PDF
csv_text = csv_data.decode("utf-8") if isinstance(csv_data, bytes) else str(csv_data)
rows = list(csv.reader(io.StringIO(csv_text)))

if rows:
    table = LongTable(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(table)

pdf.build(story)
pdf_buffer.seek(0)

st.download_button(
    label="Download Analysis Report (PDF)",
    data=pdf_buffer.getvalue(),
    file_name="WhatsApp_Analysis_Report.pdf",
    mime="application/pdf"
)

