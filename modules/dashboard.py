# ==========================
# Import Libraries
# ==========================

import streamlit as st
import pandas as pd
import plotly.express as px


# ==========================
# Dashboard Function
# ==========================

def show_dashboard():

    # Title
    st.title(
        "🎬 GRU Movie Sentiment Analysis System"
    )


    st.markdown(
        """
        A Deep Learning application that uses 
        Gated Recurrent Unit (GRU) networks 
        to analyze movie reviews and classify 
        them as Positive or Negative.
        """
    )


    # ==========================
    # Dataset Statistics
    # ==========================

    st.subheader(
        "📊 IMDB Dataset Overview"
    )


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Total Reviews",
        "50,000"
    )


    col2.metric(
        "Positive Reviews",
        "25,000"
    )


    col3.metric(
        "Negative Reviews",
        "25,000"
    )


    st.divider()


    # ==========================
    # Sentiment Distribution
    # ==========================

    st.subheader(
        "📈 Sentiment Distribution"
    )


    data = pd.DataFrame({

        "Sentiment": [
            "Positive",
            "Negative"
        ],

        "Count": [
            25000,
            25000
        ]
    })


    fig = px.pie(
        data,
        names="Sentiment",
        values="Count",
        hole=0.5,
        title="IMDB Review Sentiment Ratio"
    )


    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.divider()


    # ==========================
    # GRU Architecture
    # ==========================

    st.subheader(
        "🧠 GRU Neural Network Architecture"
    )


    st.code(
        """
Input Review Text
        |
        ↓
Text Tokenization
        |
        ↓
Embedding Layer
        |
        ↓
GRU Layer (64 Units)
        |
        ↓
Dropout Layer
        |
        ↓
Dense Layer (32 Neurons)
        |
        ↓
Sigmoid Output Layer
        |
        ↓
Positive / Negative Prediction
        """
    )


    st.divider()


    # ==========================
    # Sample Reviews
    # ==========================

    st.subheader(
        "📝 Example Reviews"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.success(
            """
⭐ Positive Review

This movie was absolutely amazing.
The story was engaging, the acting
was brilliant and I enjoyed every
moment of it.
            """
        )


    with col2:

        st.error(
            """
❌ Negative Review

The movie was boring and disappointing.
The story was weak and the acting was poor.
I would not recommend it.
            """
        )


    st.divider()


    # ==========================
    # Prediction Workflow
    # ==========================


    st.subheader(
        "⚙️ GRU Prediction Workflow"
    )


    st.info(
        """
User Review
      ↓
Text Cleaning
      ↓
Word Encoding
      ↓
Sequence Padding
      ↓
Embedding Layer
      ↓
GRU Network
      ↓
Sigmoid Classification
      ↓
Positive / Negative Output
        """
    )


    st.success(
        """
🚀 GRU is an advanced Recurrent Neural Network 
architecture that captures sequential information 
efficiently while requiring fewer parameters than 
traditional LSTM networks.
        """
    )