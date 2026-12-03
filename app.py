
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from preprocessing import ROOT, DATA, FEATURES, clean

# Page configuration
st.set_page_config(
    page_title="Netflix Content Segmentation",
    page_icon="🎬",
    layout="wide"
)

st.title("NETFLIX | Content Segmentation")
st.caption(
    "Auspify Technologies • Machine Learning Internship • Task 4"
)


# Load dataset and reports
@st.cache_data
def load():
    return (
        pd.read_csv(ROOT / "reports/clustered_titles.csv"),
        pd.read_csv(ROOT / "reports/cluster_profiles.csv"),
        json.loads(
            (ROOT / "reports/metrics.json").read_text()
        )
    )


# Load trained model
@st.cache_resource
def model():
    return joblib.load(
        ROOT / "models/segmentation.joblib"
    )


try:
    d, p, m = load()

except FileNotFoundError:
    st.error("Run python train_model.py first.")
    st.stop()


# Sidebar navigation
page = st.sidebar.radio(
    "Explore",
    [
        "Overview",
        "Cluster Explorer",
        "Model Evaluation",
        "Assign New Content",
        "About"
    ]
)


# Overview
if page == "Overview":

    a, b, c = st.columns(3)

    a.metric("Titles", m["records"])
    b.metric("Clusters", m["best_k"])
    c.metric("Silhouette", f"{m['silhouette']:.3f}")

    st.plotly_chart(
        px.bar(
            p,
            x="cluster",
            y="titles",
            color="cluster",
            title="Cluster sizes"
        ),
        width="stretch"
    )

    st.dataframe(
        p,
        width="stretch",
        hide_index=True
    )


# Cluster Explorer
elif page == "Cluster Explorer":

    chosen = st.multiselect(
        "Clusters",
        sorted(d.cluster.unique()),
        default=sorted(d.cluster.unique())
    )

    g = d[d.cluster.isin(chosen)].copy()
    g["group"] = g.cluster.astype(str)

    st.plotly_chart(
        px.scatter(
            g,
            x="x",
            y="y",
            color="group",
            hover_name="title",
            hover_data=["type", "rating", "listed_in"],
            title="2D SVD projection of clusters"
        ),
        width="stretch"
    )

    st.caption(
        "Projection is approximate; clustering uses "
        "the full transformed feature space."
    )

    q = st.text_input("Search title")

    filtered = g[
        g.title.str.contains(
            q,
            case=False,
            regex=False,
            na=False
        )
    ]

    st.dataframe(
        filtered[
            [
                "title",
                "type",
                "rating",
                "release_year",
                "listed_in",
                "cluster"
            ]
        ],
        hide_index=True,
        width="stretch"
    )


# Model Evaluation
elif page == "Model Evaluation":

    r = pd.DataFrame(m["candidates"])

    st.plotly_chart(
        px.line(
            r,
            x="k",
            y="inertia",
            markers=True,
            title="Elbow curve"
        ),
        width="stretch"
    )

    st.plotly_chart(
        px.line(
            r,
            x="k",
            y="silhouette",
            markers=True,
            title="Sampled silhouette score"
        ),
        width="stretch"
    )

    st.dataframe(
        r,
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Higher silhouette is better. No ground-truth "
        "labels or classification accuracy are used."
    )


# Assign New Content
elif page == "Assign New Content":

    with st.form("assign"):

        title = st.text_input("Title")

        typ = st.selectbox(
            "Type",
            ["Movie", "TV Show"]
        )

        rating = st.selectbox(
            "Rating",
            sorted(d.rating.dropna().unique())
        )

        country = st.text_input(
            "Country",
            "United States"
        )

        year = st.number_input(
            "Release year",
            1900,
            2100,
            2025
        )

        duration = st.number_input(
            "Duration (minutes for movie, seasons for TV)",
            1,
            1000,
            90
        )

        genres = st.text_input(
            "Genres (comma separated)",
            "Dramas"
        )

        go = st.form_submit_button("Find cluster")

    if go:

        if not title.strip():

            st.error("Enter a title.")

        else:

            row = clean(
                pd.DataFrame([
                    dict(
                        title=title,
                        type=typ,
                        rating=rating,
                        country=country,
                        release_year=year,
                        duration=f"{duration} " + (
                            "min" if typ == "Movie"
                            else "Season"
                        ),
                        listed_in=genres
                    )
                ])
            )

            bundle = model()

            x = bundle["preprocessor"].transform(
                row[FEATURES]
            )

            label = int(
                bundle["model"].predict(x)[0]
            )

            st.success(f"Assigned to cluster {label}")

            st.dataframe(
                p[p.cluster == label],
                hide_index=True,
                width="stretch"
            )

            st.dataframe(
                d[d.cluster == label][
                    ["title", "listed_in"]
                ].head(10),
                hide_index=True,
                width="stretch"
            )


# About Project
else:

    st.markdown("""
    ### Methodology

    Clean metadata → scale numeric features →
    encode categories and genres → compare K-Means
    models → interpret cluster profiles.

    Clusters reflect catalog metadata, not audience
    behavior. Results depend on feature weights and
    the historical dataset.

    The model is not affiliated with Netflix.
    """)
