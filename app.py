import altair as alt
import streamlit as st

from match_analysis import DEFAULT_FEATURES, TARGETS, feature_correlations, feature_names, load_matches
from match_models import MODELS, compare_models


def show_analysis(data, features, target):
    data = data.assign(Result=data["Win"].map({1: "Win", 0: "Draw or loss"}))
    st.subheader("Wins versus draws or losses")
    st.dataframe(data.groupby("Result")[features].mean().T.style.format("{:.2f}"))
    stat = st.selectbox("Statistic to plot", features)
    base = alt.Chart(data)
    left, right = st.columns(2)
    left.altair_chart(base.mark_boxplot().encode(x="Result:N", y=alt.Y(stat, type="quantitative")), width="stretch")
    right.altair_chart(base.mark_circle(size=80).encode(
        x=alt.X(stat, type="quantitative"), y=alt.Y(target, type="quantitative"),
        tooltip=["Date", "Opponent", stat, target],
    ), width="stretch")
    st.subheader(f"Correlation with {target.lower()}")
    corr = feature_correlations(data, features, target)
    if not corr.empty:
        values = corr.rename_axis("Statistic").reset_index(name="Correlation")
        st.altair_chart(alt.Chart(values).mark_bar().encode(
            x=alt.X("Correlation:Q", scale=alt.Scale(domain=[-1, 1])),
            y=alt.Y("Statistic:N", sort="-x"), tooltip=["Statistic", "Correlation"],
        ), width="stretch")
    if len(corr) < len(features):
        st.caption("Correlation is undefined when a statistic or the target does not vary.")


def show_evaluation(data, features, target, models):
    st.subheader("Model evaluation")
    if not models:
        st.info("Select one or two models to evaluate.")
        return
    try:
        scores, predictions = compare_models(data, features, target, models)
    except ValueError as error:
        st.warning(str(error))
        return
    st.caption(f"Target: {target} · {len(data) - len(predictions)} training matches · "
               f"{len(predictions)} held-out matches. All models use the same split and same-match statistics.")
    st.dataframe(scores.style.format("{:.2f}"))
    st.subheader("Held-out predictions")
    st.dataframe(predictions, hide_index=True)


def main():
    st.set_page_config(page_title="Real Madrid match analysis", layout="wide")
    st.sidebar.selectbox("Team", ["Real Madrid"], disabled=True)
    st.title("Real Madrid match analysis")
    st.caption("La Liga · 2025–26 · Source: FBref")
    matches = load_matches()
    target = st.sidebar.selectbox("Target variable", list(TARGETS))
    st.sidebar.caption(TARGETS[target])
    features = st.sidebar.multiselect("Match statistics", feature_names(matches), default=DEFAULT_FEATURES)
    options = list(MODELS[target])
    models = st.sidebar.multiselect("Models to compare", options, default=options,
                                    max_selections=2, key=f"models_{target}")
    if not features:
        st.info("Select at least one match statistic to analyze.")
        return
    data = matches.dropna(subset=[*features, target])
    st.caption(f"{len(data)} of {len(matches)} matches have complete data for these statistics.")
    if len(data) < 4:
        st.info("Not enough complete matches. Try a different selection.")
        return
    show_analysis(data, features, target)
    show_evaluation(data, features, target, models)


if __name__ == "__main__":
    main()
