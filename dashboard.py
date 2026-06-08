import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re

import plotly.express as px
import plotly.graph_objects as go

from collections import defaultdict

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Clothing Review Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color:#0f172a;
}

.block-container{
    padding-top:1rem;
    padding-bottom:1rem;
}

.dashboard-title{
    background:linear-gradient(
    90deg,
    #4f46e5,
    #7c3aed
    );

    padding:25px;

    border-radius:15px;

    text-align:center;

    margin-bottom:20px;
}

.dashboard-title h1{
    color:white;
    margin:0;
}

.dashboard-title p{
    color:white;
    font-size:18px;
}

.metric-card{
    background:#111827;

    padding:15px;

    border-radius:12px;

    text-align:center;

    border:1px solid #374151;
}

.insight-box{
    background:#111827;

    padding:20px;

    border-radius:15px;

    border-left:6px solid #4f46e5;
}

.download-box{
    background:#111827;

    padding:15px;

    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource
def load_models():

    fake_model = pickle.load(
        open("fake_model.pkl","rb")
    )

    fake_vectorizer = pickle.load(
        open("fake_vectorizer.pkl","rb")
    )

    sentiment_model = pickle.load(
        open("sentiment_model.pkl","rb")
    )

    sentiment_vectorizer = pickle.load(
        open("sentiment_vectorizer.pkl","rb")
    )

    return (
        fake_model,
        fake_vectorizer,
        sentiment_model,
        sentiment_vectorizer
    )

(
fake_model,
fake_vectorizer,
sentiment_model,
sentiment_vectorizer
) = load_models()

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title(
    "⚙️ Dashboard Controls"
)

st.sidebar.markdown(
"""
Upload a CSV file containing
customer clothing reviews.


"""
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Reviews CSV",
    type=["csv"]
)

# =====================================================
# ASPECTS
# =====================================================

ASPECTS = {

    "Size":[
        "size",
        "fit",
        "small",
        "large",
        "tight",
        "loose"
    ],

    "Fabric":[
        "fabric",
        "material",
        "cloth",
        "cotton",
        "polyester"
    ],

    "Comfort":[
        "comfort",
        "comfortable",
        "soft"
    ],

    "Color":[
        "color",
        "colour",
        "shade"
    ],

    "Design":[
        "design",
        "style",
        "look"
    ],

    "Quality":[
        "quality",
        "stitching",
        "durable"
    ]
}

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="dashboard-title">

<h1>
🛍 AI Clothing Review Analytics System
</h1>

<p>
Fake Review Detection • Sentiment Analysis •
Aspect Mining • Business Intelligence
</p>

</div>
""", unsafe_allow_html=True)

# =====================================================
# FUNCTIONS
# =====================================================

def detect_fake(review):

    vec = fake_vectorizer.transform(
        [review]
    )

    pred = fake_model.predict(
        vec
    )[0]

    if pred == "deceptive":
        return "Fake"

    return "Real"


def predict_sentiment(review):

    vec = sentiment_vectorizer.transform(
        [review]
    )

    pred = sentiment_model.predict(
        vec
    )[0]

    return pred


def extract_aspects(review):

    review = str(review).lower()

    aspects_found = []

    for aspect, words in ASPECTS.items():

        if any(
            word in review
            for word in words
        ):
            aspects_found.append(
                aspect
            )

    return aspects_found


def aspect_sentiment(review):

    review = str(review).lower()

    parts = re.split(
        r'\bbut\b|\bhowever\b|\balthough\b',
        review
    )

    result = {}

    for part in parts:

        vec = sentiment_vectorizer.transform(
            [part]
        )

        sentiment = sentiment_model.predict(
            vec
        )[0]

        for aspect, keywords in ASPECTS.items():

            if any(
                word in part
                for word in keywords
            ):

                result[aspect] = sentiment

    return result
# =====================================================
# PROCESS FILE
# =====================================================

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    # ==============================================
    # FIND REVIEW COLUMN
    # ==============================================

    review_column = None

    possible_columns = [
        "Review",
        "Review Text",
        "review",
        "review_text"
    ]

    for col in possible_columns:

        if col in df.columns:
            review_column = col
            break

    if review_column is None:

        st.error(
            "Review column not found."
        )

        st.stop()

    reviews = (
        df[review_column]
        .fillna("")
        .astype(str)
    )

    # ==============================================
    # STORAGE
    # ==============================================

    fake_results = []

    sentiment_results = []

    aspect_frequency = {
        aspect:0
        for aspect in ASPECTS
    }

    aspect_positive = defaultdict(int)

    aspect_negative = defaultdict(int)

    aspect_neutral = defaultdict(int)

    review_aspects = []

    # ==============================================
    # MAIN LOOP
    # ==============================================

    with st.spinner(
        "Analyzing reviews..."
    ):

        for review in reviews:

            # --------------------------------------
            # Fake Detection
            # --------------------------------------

            fake_status = detect_fake(
                review
            )

            fake_results.append(
                fake_status
            )

            if fake_status == "Real":

                # --------------------------------------
                # Overall Sentiment
                # --------------------------------------

                sentiment = predict_sentiment(
                    review
                )

                sentiment_results.append(
                    sentiment
                )

                # --------------------------------------
                # Aspect Extraction
                # --------------------------------------

                aspects_found = (
                    extract_aspects(
                        review
                    )
                )

                review_aspects.append(
                    ", ".join(
                        aspects_found
                    )
                )

                for aspect in aspects_found:

                    aspect_frequency[
                        aspect
                    ] += 1

                # --------------------------------------
                # Aspect Sentiment
                # --------------------------------------

                aspect_results = (
                    aspect_sentiment(
                        review
                    )
                )

                for aspect, sent in (
                    aspect_results.items()
                ):

                    if sent == "Positive":

                        aspect_positive[
                            aspect
                        ] += 1

                    elif sent == "Negative":

                        aspect_negative[
                            aspect
                        ] += 1

                    else:

                        aspect_neutral[
                            aspect
                        ] += 1
            else:
                sentiment_results.append(
                    "N/A"
                )

                review_aspects.append(
                    ""
                )

    # ==============================================
    # APPEND RESULTS
    # ==============================================

    df["Fake Status"] = (
        fake_results
    )

    df["Sentiment"] = (
        sentiment_results
    )

    df["Detected Aspects"] = (
        review_aspects
    )

    # ==============================================
    # KPI CALCULATIONS
    # ==============================================

    total_reviews = len(df)

    fake_reviews = len(

        df[
            df[
                "Fake Status"
            ] == "Fake"
        ]
    )

    real_reviews = len(

        df[
            df[
                "Fake Status"
            ] == "Real"
        ]
    )

    real_df = df[
        df[
            "Fake Status"
        ] == "Real"
    ]

    positive_reviews = len(

        real_df[
            real_df[
                "Sentiment"
            ] == "Positive"
        ]
    )

    negative_reviews = len(

        real_df[
            real_df[
                "Sentiment"
            ] == "Negative"
        ]
    )

    neutral_reviews = len(

        real_df[
            real_df[
                "Sentiment"
            ] == "Neutral"
        ]
    )

    positive_rate = round(
        (
            positive_reviews
            /
            real_reviews
        ) * 100,
        2
    ) if real_reviews else 0

    negative_rate = round(
        (
            negative_reviews
            /
            real_reviews
        ) * 100,
        2
    ) if real_reviews else 0

    neutral_rate = round(
        (
            neutral_reviews
            /
            real_reviews
        ) * 100,
        2
    ) if real_reviews else 0

    fake_percentage = round(
        (
            fake_reviews
            /
            total_reviews
        ) * 100,
        2
    ) if total_reviews else 0

    

    # ==============================================
    # TOP ASPECT
    # ==============================================

    if sum(
        aspect_frequency.values()
    ) > 0:

        top_aspect = max(
            aspect_frequency,
            key=
            aspect_frequency.get
        )

    else:

        top_aspect = (
            "No Aspect Found"
        )

    # ==============================================
    # EXECUTIVE SUMMARY
    # ==============================================

    st.subheader(
        "📋 Executive Summary"
    )

    st.success(f"""

    Total Reviews Analysed :
    {total_reviews}

    Genuine Reviews :
    {real_reviews}

    Fake Reviews :
    {fake_reviews}

    Positive Reviews :
    {positive_rate}%

    Neutral Reviews :
    {neutral_rate}%

    Negative Reviews :
    {negative_rate}%

    Most Discussed Aspect :
    {top_aspect}

    

    """)

    # =====================================================
    # KPI SECTION
    # =====================================================

    st.markdown("---")

    st.subheader(
        "📊 Performance Overview"
    )

    k1,k2,k3,k4,k5,k6 = st.columns(6)

    k1.metric(
        "Total Reviews",
        total_reviews
    )

    k2.metric(
        "Real Reviews",
        real_reviews
    )

    k3.metric(
        "Fake Reviews",
        fake_reviews
    )

    k4.metric(
        "Positive %",
        f"{positive_rate}%"
    )

    k5.metric(
        "Neutral %",
        f"{neutral_rate}%"
    )

    k6.metric(
        "Negative %",
        f"{negative_rate}%"
    )

    st.markdown("---")

    
    # =====================================================
    # AUTHENTICITY CHART
    # =====================================================

    st.subheader(
        "🔍 Review Authenticity Analysis"
    )

    auth_df = pd.DataFrame({

        "Type":[
            "Real",
            "Fake"
        ],

        "Count":[
            real_reviews,
            fake_reviews
        ]
    })

    fig_auth = px.bar(

        auth_df,

        x="Type",

        y="Count",

        text="Count",

        title=
        "Real vs Fake Reviews"
    )

    fig_auth.update_layout(

        xaxis_title=
        "Review Type",

        yaxis_title=
        "Number of Reviews"
    )

    st.plotly_chart(
        fig_auth,
        use_container_width=True
    )

    # =====================================================
    # SENTIMENT ANALYSIS
    # =====================================================

    st.subheader(
        "😊 Overall Sentiment Analysis"
    )

    sentiment_counts = (
        real_df["Sentiment"]
        .value_counts()
    )

    sentiment_df = pd.DataFrame({

        "Sentiment":
        sentiment_counts.index,

        "Count":
        sentiment_counts.values
    })

    c1,c2 = st.columns(2)

    with c1:

        fig_sent_bar = px.bar(

            sentiment_df,

            x="Sentiment",

            y="Count",

            text="Count",

            title=
            "Sentiment Distribution"
        )

        fig_sent_bar.update_layout(

            xaxis_title=
            "Sentiment Category",

            yaxis_title=
            "Number of Reviews"
        )

        st.plotly_chart(
            fig_sent_bar,
            use_container_width=True
        )

    with c2:

        fig_sent_pie = px.pie(

            sentiment_df,

            names=
            "Sentiment",

            values=
            "Count",

            title=
            "Sentiment Share"
        )

        st.plotly_chart(
            fig_sent_pie,
            use_container_width=True
        )

    st.markdown("---")

    # =====================================================
    # ASPECT FREQUENCY ANALYSIS
    # =====================================================

    st.subheader(
        "🏷️ Product Aspect Analysis"
    )

    aspect_df = pd.DataFrame({

        "Aspect":
        list(
            aspect_frequency.keys()
        ),

        "Mentions":
        list(
            aspect_frequency.values()
        )
    })

    aspect_df = aspect_df.sort_values(
        by="Mentions",
        ascending=False
    )

    fig_aspect = px.bar(

        aspect_df,

        x="Aspect",

        y="Mentions",

        text="Mentions",

        title=
        "Most Discussed Product Aspects"
    )

    fig_aspect.update_layout(

        xaxis_title=
        "Product Aspect",

        yaxis_title=
        "Number of Mentions"
    )

    st.plotly_chart(
        fig_aspect,
        use_container_width=True
    )

    st.markdown("---")

    # =====================================================
    # ASPECT SENTIMENT DATAFRAME
    # =====================================================

    aspect_sentiment_df = pd.DataFrame({

        "Aspect":
        list(
            ASPECTS.keys()
        ),

        "Positive":
        [
            aspect_positive[a]
            for a in ASPECTS
        ],

        "Neutral":
        [
            aspect_neutral[a]
            for a in ASPECTS
        ],

        "Negative":
        [
            aspect_negative[a]
            for a in ASPECTS
        ]
    })

    # =====================================================
    # ASPECT SENTIMENT CHART
    # =====================================================

    st.subheader(
        "📊 Aspect-wise Sentiment Analysis"
    )

    fig_aspect_sent = go.Figure()

    fig_aspect_sent.add_bar(

        x=
        aspect_sentiment_df[
            "Aspect"
        ],

        y=
        aspect_sentiment_df[
            "Positive"
        ],

        name=
        "Positive"
    )

    fig_aspect_sent.add_bar(

        x=
        aspect_sentiment_df[
            "Aspect"
        ],

        y=
        aspect_sentiment_df[
            "Neutral"
        ],

        name=
        "Neutral"
    )

    fig_aspect_sent.add_bar(

        x=
        aspect_sentiment_df[
            "Aspect"
        ],

        y=
        aspect_sentiment_df[
            "Negative"
        ],

        name=
        "Negative"
    )

    fig_aspect_sent.update_layout(

        title=
        "Aspect-wise Sentiment Comparison",

        xaxis_title=
        "Aspect",

        yaxis_title=
        "Review Count",

        barmode=
        "group",

        height=550
    )

    st.plotly_chart(
        fig_aspect_sent,
        use_container_width=True
    )

    st.markdown("---")

    # =====================================================
    # ASPECT PIE CHARTS
    # =====================================================

    st.subheader(
        " Individual Aspect Insights"
    )

    selected_aspect = st.selectbox(

        "Select Aspect",

        list(
            ASPECTS.keys()
        )
    )

    pie_df = pd.DataFrame({

        "Sentiment":[
            "Positive",
            "Neutral",
            "Negative"
        ],

        "Count":[

            aspect_positive[
                selected_aspect
            ],

            aspect_neutral[
                selected_aspect
            ],

            aspect_negative[
                selected_aspect
            ]
        ]
    })

    fig_pie = px.pie(

        pie_df,

        names=
        "Sentiment",

        values=
        "Count",

        title=
        f"{selected_aspect} Sentiment Distribution"
    )

    st.plotly_chart(
        fig_pie,
        use_container_width=True
    )

    st.markdown("---")

    # =====================================================
    # ASPECT SENTIMENT TABLE
    # =====================================================

    st.subheader(
        "📋 Aspect Sentiment Summary"
    )

    st.dataframe(

        aspect_sentiment_df,

        use_container_width=True
    )

    st.markdown("---")

    # =====================================================
    # TOP POSITIVE & NEGATIVE ASPECTS
    # =====================================================

    positive_leader = (
        aspect_sentiment_df
        .sort_values(
            by="Positive",
            ascending=False
        )
        .iloc[0]["Aspect"]
    )

    negative_leader = (
        aspect_sentiment_df
        .sort_values(
            by="Negative",
            ascending=False
        )
        .iloc[0]["Aspect"]
    )

    c1,c2 = st.columns(2)

    with c1:

        st.success(f"""

        🏆 Most Appreciated Aspect

        {positive_leader}

        Positive Mentions:
        {
        aspect_sentiment_df[
        aspect_sentiment_df[
        "Aspect"
        ]==positive_leader
        ]["Positive"].values[0]
        }

        """)

    with c2:

        st.error(f"""

        ⚠️ Most Criticized Aspect

        {negative_leader}

        Negative Mentions:
        {
        aspect_sentiment_df[
        aspect_sentiment_df[
        "Aspect"
        ]==negative_leader
        ]["Negative"].values[0]
        }

        """)
    
    
    # =====================================================
    # REVIEW FILTERS
    # =====================================================

    st.subheader(
        "🔍 Review Explorer"
    )

    filter_option = st.selectbox(

        "Select Review Category",

        [
            "All Reviews",
            "Positive Reviews",
            "Neutral Reviews",
            "Negative Reviews",
            "Fake Reviews",
            "Real Reviews"
        ]
    )

    filtered_df = df.copy()

    if filter_option == "Positive Reviews":

        filtered_df = df[
            df["Sentiment"] ==
            "Positive"
        ]

    elif filter_option == "Neutral Reviews":

        filtered_df = df[
            df["Sentiment"] ==
            "Neutral"
        ]

    elif filter_option == "Negative Reviews":

        filtered_df = df[
            df["Sentiment"] ==
            "Negative"
        ]

    elif filter_option == "Fake Reviews":

        filtered_df = df[
            df["Fake Status"] ==
            "Fake"
        ]

    elif filter_option == "Real Reviews":

        filtered_df = df[
            df["Fake Status"] ==
            "Real"
        ]

    # =====================================================
    # DOWNLOAD REPORT
    # =====================================================

    st.subheader(
        "📥 Download Analysis Report"
    )

    csv = filtered_df.to_csv(
        index=False
    )

    st.download_button(

        label=
        "Download CSV Report",

        data=
        csv,

        file_name=
        "clothing_review_analysis.csv",

        mime=
        "text/csv"
    )

    st.markdown("---")

    # =====================================================
    # REVIEW TABLE
    # =====================================================

    st.subheader(
        "📄 Detailed Review Analysis"
    )

    st.dataframe(

        filtered_df,

        use_container_width=True,

        height=500
    )

    st.markdown("---")

    # =====================================================
    # FINAL DASHBOARD SUMMARY
    # =====================================================

    st.subheader(
        "📊 Final Dashboard Summary"
    )

    summary_df = pd.DataFrame({

        "Metric":[

            "Total Reviews",

            "Real Reviews",

            "Fake Reviews",

            "Positive Reviews",

            "Neutral Reviews",

            "Negative Reviews",

            

            "Most Discussed Aspect"
        ],

        "Value":[

            total_reviews,

            real_reviews,

            fake_reviews,

            positive_reviews,

            neutral_reviews,

            negative_reviews,

           

            top_aspect
        ]
    })

    st.dataframe(

        summary_df,

        use_container_width=True
    )

    st.markdown("---")

    st.markdown(
    """
    <center>

    <h4>
    🛍 AI Clothing Review Analytics System
    </h4>

    <p>
    Fake Review Detection • Sentiment Analysis •
    Aspect Mining • Business Intelligence
    </p>

    </center>
    """,
    unsafe_allow_html=True
    )

else:

    st.info(
        "Upload a CSV file to begin analysis."
    )
