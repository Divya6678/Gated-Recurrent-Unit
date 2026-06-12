# ==========================
# Import Libraries
# ==========================

import streamlit as st
import pickle
import pandas as pd
import plotly.express as px


# ==========================
# Performance Function
# ==========================

def show_performance():

    st.title(
        "📈 GRU Model Performance"
    )

    st.markdown(
        """
        Evaluation of the GRU Deep Learning model
        trained on the IMDB movie review dataset.
        """
    )


    # ==========================
    # Load Training History
    # ==========================

    try:

        with open(
            "history.pkl",
            "rb"
        ) as file:

            history = pickle.load(file)


        with open(
            "metrics.pkl",
            "rb"
        ) as file:

            metrics = pickle.load(file)


    except Exception:

        st.error(
            "Training files not found. Please run train_model.py first."
        )

        return


    # ==========================
    # Metrics Cards
    # ==========================

    st.subheader(
        "🎯 Final Model Metrics"
    )


    col1, col2 = st.columns(2)


    col1.metric(
        "Test Accuracy",
        f"{metrics['accuracy']:.2f}%"
    )


    col2.metric(
        "Test Loss",
        f"{metrics['loss']:.4f}"
    )


    st.divider()


    # ==========================
    # Accuracy Graph
    # ==========================

    st.subheader(
        "📈 Training Accuracy"
    )


    accuracy_df = pd.DataFrame({
        "Epoch": range(
            1,
            len(history["accuracy"]) + 1
        ),

        "Accuracy": history["accuracy"]
    })


    fig1 = px.line(
        accuracy_df,
        x="Epoch",
        y="Accuracy",
        markers=True,
        title="GRU Training Accuracy Across Epochs"
    )


    st.plotly_chart(
        fig1,
        use_container_width=True
    )


    # ==========================
    # Loss Graph
    # ==========================

    st.subheader(
        "📉 Training Loss"
    )


    loss_df = pd.DataFrame({
        "Epoch": range(
            1,
            len(history["loss"]) + 1
        ),

        "Loss": history["loss"]
    })


    fig2 = px.line(
        loss_df,
        x="Epoch",
        y="Loss",
        markers=True,
        title="GRU Training Loss Across Epochs"
    )


    st.plotly_chart(
        fig2,
        use_container_width=True
    )


    st.divider()


    # ==========================
    # Model Architecture
    # ==========================

    st.subheader(
        "🧠 GRU Architecture"
    )


    st.code(
        """
Input Text Sequence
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
Positive / Negative Sentiment
        """
    )


    # ==========================
    # Performance Analysis
    # ==========================

    st.subheader(
        "🚀 Model Analysis"
    )


    accuracy = metrics["accuracy"]


    if accuracy >= 90:

        st.success(
            """
Excellent performance.

The GRU model learned sentiment patterns very effectively and provides highly reliable predictions.
            """
        )


    elif accuracy >= 80:

        st.info(
            """
Good performance.

The model predicts sentiment accurately with minor chances of error.
            """
        )


    else:

        st.warning(
            """
Average performance.

Consider increasing epochs, improving preprocessing, or tuning the GRU architecture.
            """
        )