# ==========================
# Import Libraries
# ==========================

import streamlit as st

from modules.dashboard import show_dashboard
from modules.prediction import show_prediction
from modules.performance import show_performance


# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="GRU Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)


# ==========================
# Custom Styling
# ==========================

st.markdown(
    """
    <style>

    .main {
        background-color: #f8f9fa;
    }

    .title {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        color: #ff4b4b;
    }

    .subtitle {
        text-align: center;
        color: gray;
        font-size: 18px;
    }

    section[data-testid="stSidebar"] {
        background-color: #1e293b;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================
# Header
# ==========================

st.markdown(
    """
    <div class="title">
        🎬 GRU Movie Sentiment Analysis
    </div>

    <div class="subtitle">
        Deep Learning Based Movie Review Classification System
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================
# Navigation Sidebar
# ==========================

st.sidebar.title(
    "🧭 Navigation"
)

page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Dashboard",
        "🧠 Prediction",
        "📈 Performance"
    ]
)


# ==========================
# Page Routing
# ==========================

if page == "🏠 Dashboard":

    show_dashboard()


elif page == "🧠 Prediction":

    show_prediction()


elif page == "📈 Performance":

    show_performance()


# ==========================
# Footer
# ==========================

st.divider()

st.caption(
    """
    GRU Sentiment Analyzer | Deep Learning using TensorFlow, 
    Keras, and Streamlit
    """
)