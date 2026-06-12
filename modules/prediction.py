# ==========================
# Import Libraries
# ==========================

import streamlit as st
import plotly.graph_objects as go

from utils import predict_sentiment


# ==========================
# Prediction Function
# ==========================

def show_prediction():

    st.title(
        "🎬 GRU Movie Review Analyzer"
    )


    st.markdown(
        """
        Enter a movie review and let the GRU Deep Learning
        model determine whether the sentiment is Positive
        or Negative.
        """
    )


    # ==========================
    # Example Reviews
    # ==========================

    st.subheader(
        "💡 Try Example Reviews"
    )


    col1, col2 = st.columns(2)


    with col1:

        if st.button(
            "⭐ Positive Example",
            use_container_width=True
        ):

            st.session_state.review = (
                "This movie was absolutely amazing. "
                "The acting was outstanding and the "
                "story was beautiful."
            )


    with col2:

        if st.button(
            "❌ Negative Example",
            use_container_width=True
        ):

            st.session_state.review = (
                "This movie was terrible. The plot was boring "
                "and the acting was very poor."
            )


    # Initialize session state

    if "review" not in st.session_state:

        st.session_state.review = ""


    # ==========================
    # Text Input
    # ==========================


    review = st.text_area(
        "✍️ Enter Movie Review",
        value=st.session_state.review,
        height=180
    )


    # ==========================
    # Prediction Button
    # ==========================


    if st.button(
        "🧠 Analyze Sentiment",
        use_container_width=True
    ):


        if review.strip() == "":

            st.warning(
                "Please enter a review first."
            )


        else:


            with st.spinner(
                "Analyzing review..."
            ):


                sentiment, confidence, probability = (
                    predict_sentiment(review)
                )


            st.divider()


            # ==========================
            # Result Card
            # ==========================


            if "Positive" in sentiment:


                st.success(
                    f"""
### 😊 Positive Sentiment

The GRU model predicts that this review expresses a positive opinion.
                    """
                )


            else:


                st.error(
                    f"""
### 😞 Negative Sentiment

The GRU model predicts that this review expresses a negative opinion.
                    """
                )


            # ==========================
            # Confidence Score
            # ==========================


            st.subheader(
                "🎯 Prediction Confidence"
            )


            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )


            st.progress(
                float(confidence / 100)
            )


            # ==========================
            # Gauge Chart
            # ==========================


            st.subheader(
                "📊 Confidence Gauge"
            )


            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    title={
                        "text": "Confidence %"
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100]
                        },
                        "bar": {
                            "color": "green"
                        }
                    }
                )
            )


            fig.update_layout(
                height=350
            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


            st.info(
                f"""
Final Prediction:

**{sentiment}**
                """
            )


    st.divider()


    st.caption(
        """
        GRU networks process text sequences and capture
        important contextual information efficiently for
        Natural Language Processing tasks.
        """
    )