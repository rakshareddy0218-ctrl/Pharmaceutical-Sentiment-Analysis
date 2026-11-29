
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="PharmaSentiment AI",
    page_icon="💊",
    layout="wide"
)

df = pd.read_csv("pharma_analysis.csv")

st.title("💊 PharmaSentiment AI")
st.subheader("Pharmaceutical Industry Sentiment Analysis")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Analysis",
    [
        "Overview",
        "Pharmaceutical Topics",
        "Medicine Sentiment",
        "K-Means Clustering",
        "Temporal Analysis",
        "Model Evaluation"
    ]
)

if page == "Overview":

    st.header("Project Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Reviews", len(df))

    c2.metric(
        "Positive Reviews",
        (df["Sentiment"] == "Positive").sum()
    )

    c3.metric(
        "Negative Reviews",
        (df["Sentiment"] == "Negative").sum()
    )

    c4.metric(
        "Neutral Reviews",
        (df["Sentiment"] == "Neutral").sum()
    )

    sentiment_count = df["Sentiment"].value_counts()

    fig = px.pie(
        names=sentiment_count.index,
        values=sentiment_count.values,
        title="Overall Sentiment Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "Pharmaceutical Topics":

    st.header("Pharmaceutical Topic Analysis")

    topic_data = df["Pharma_Topics"].dropna()

    topics = topic_data.astype(str).str.strip("[]").str.split(", ")

    topic_counts = topics.explode().value_counts()

    fig = px.bar(
        x=topic_counts.index,
        y=topic_counts.values,
        title="Patient Feedback Topics"
    )

    st.plotly_chart(fig, use_container_width=True)
    
elif page == "Medicine Sentiment":

    st.header("Company-Wise Sentiment Analysis")

    if "company" in df.columns and "Sentiment" in df.columns:

        company_sentiment = pd.crosstab(
            df["company"],
            df["Sentiment"]
        )

        st.subheader("Company-Wise Sentiment Distribution")

        st.dataframe(company_sentiment)

        fig = px.bar(
            company_sentiment,
            barmode="group",
            title="Sentiment Analysis by Company"
        )

        st.plotly_chart(fig, use_container_width=True)

elif page == "K-Means Clustering":

    st.header("K-Means Clustering")

    if "Cluster" in df.columns:

        st.subheader("Cluster Distribution")

        st.write(df["Cluster"].value_counts())

        for cluster in sorted(df["Cluster"].dropna().unique()):

            st.subheader(f"Cluster {cluster}")

            st.dataframe(
                df[df["Cluster"] == cluster].head(5)
            )

    else:
        st.warning("Cluster column not found.")
    else:
        st.warning("Cluster column not found.")


elif page == "Temporal Analysis":

    st.header("Temporal Analysis")

    date_columns = [
        col for col in df.columns
        if "date" in col.lower() or "time" in col.lower()
    ]

    if date_columns:

        date_col = date_columns[0]

        df[date_col] = pd.to_datetime(
            df[date_col], errors="coerce"
        )

        temporal_data = df.dropna(subset=[date_col])

    if not temporal_data.empty:

            temporal_data = temporal_data.sort_values(date_col)

            st.subheader("Reviews Over Time")

            daily_reviews = (
                temporal_data
                .set_index(date_col)
                .resample("ME")
                .size()
            )

            st.line_chart(daily_reviews)

    else:
            st.warning("No valid date information found.")

    else:
        st.warning("Date column not found in dataset.")



elif page == "Model Evaluation":

    st.header("Model Performance")

    st.write("Display your Silhouette Score and processing time here.")

    if "Cluster" in df.columns:
        st.write("Cluster distribution:")
        st.write(df["Cluster"].value_counts())

st.sidebar.success("Analysis Dashboard")
