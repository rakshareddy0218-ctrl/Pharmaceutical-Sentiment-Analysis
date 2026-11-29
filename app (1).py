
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

    else:
        st.warning("Company or Sentiment column not found.")
        st.header("K-Means Clustering")

    if "Cluster" in df.columns:

        st.write(df["Cluster"].value_counts())

        for cluster in sorted(df["Cluster"].dropna().unique()):

            st.subheader(f"Cluster {cluster}")

            st.dataframe(
                df[df["Cluster"] == cluster].head(5)
            )

    else:
        st.warning("Cluster column not found.")


elif page == "Review & Rating Analysis":

    st.header("Review & Rating Analysis")

    st.subheader("Rating Distribution")

    rating_counts = df["rating"].value_counts().sort_index()

    fig = px.bar(
        x=rating_counts.index,
        y=rating_counts.values,
        labels={
            "x": "Rating",
            "y": "Number of Reviews"
        },
        title="Distribution of Patient Ratings"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sentiment Distribution")

    sentiment_counts = df["Sentiment"].value_counts()

    fig2 = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Overall Sentiment Distribution",
        hole=0.4
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Rating and Sentiment Comparison")

    comparison = pd.crosstab(
        df["rating"],
        df["Sentiment"]
    )

    st.dataframe(comparison)


    else:
        st.warning("Date information is unavailable.")

elif page == "Model Evaluation":

    st.header("Model Performance")

    st.write("Display your Silhouette Score and processing time here.")

    if "Cluster" in df.columns:
        st.write("Cluster distribution:")
        st.write(df["Cluster"].value_counts())

st.sidebar.success("Analysis Dashboard")
