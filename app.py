import altair as alt
import streamlit as st

from match_analysis import DEFAULT_FEATURES, TARGETS, feature_correlations, feature_names, load_matches
from match_models import MODELS, compare_models


def show_analysis(data, features, target):
    data = data.assign(Result=data["Win"].map({1: "Win", 0: "Draw or loss"}))
    st.subheader("Wins versus draws or losses")
    group_means = data.groupby("Result")[features].mean()
    st.dataframe(group_means.T.style.format("{:.2f}"))
    st.caption(
        "Each value is the average for that statistic across matches in the "
        "outcome group. Compare the two columns to see what differed; this "
        "describes association, not proof that a statistic caused the result."
    )
    if {"Win", "Draw or loss"}.issubset(group_means.index):
        differences = group_means.loc["Win"] - group_means.loc["Draw or loss"]
        largest_differences = differences[differences.ne(0)].abs().nlargest(2).index
        if len(largest_differences):
            comparison = "; ".join(
                f"{feature} was {abs(differences[feature]):.2f} "
                f"{'higher' if differences[feature] > 0 else 'lower'} in wins"
                for feature in largest_differences
            )
            st.write(
                f"In this selection, {comparison} than in draws or losses. "
                "These differences help identify match behaviors worth studying "
                "and can inform which areas a team might monitor or train. "
                "They are averages from this sample, though, so they can hide "
                "match-to-match variation and do not show that the statistic "
                "caused the result."
            )
        else:
            st.write(
                "The selected statistics have the same averages in wins and "
                "draws or losses. That means these group averages do not separate "
                "the outcomes here; match-level patterns or other statistics "
                "may still differ."
            )
    else:
        st.write(
            "There are not enough matches in both result groups to compare their "
            "averages. This comparison is useful for spotting potential tactical "
            "signals, but it needs examples of each outcome to be informative."
        )

    scatter_pairs = [
        ("xG", "Opponent xG", "xG created", "xG allowed"),
        ("Expected goals", "Opponent expected goals", "xG created", "xG allowed"),
        (
            "Shots on target",
            "Opponent shots on target",
            "Shots on target",
            "Opponent shots on target",
        ),
    ]
    scatter_pair = next(
        (
            (x_feature, y_feature, x_label, y_label)
            for x_feature, y_feature, x_label, y_label in scatter_pairs
            if x_feature in data.columns and y_feature in data.columns
        ),
        None,
    )
    if scatter_pair is not None:
        x_feature, y_feature, x_label, y_label = scatter_pair
        scatter_data = data.copy()
        scatter_data["Match result"] = "Draw"
        scatter_data.loc[
            scatter_data["Goals for"] > scatter_data["Goals against"],
            "Match result",
        ] = "Win"
        scatter_data.loc[
            scatter_data["Goals for"] < scatter_data["Goals against"],
            "Match result",
        ] = "Loss"

        upper_bound = max(
            float(scatter_data[x_feature].max()),
            float(scatter_data[y_feature].max()),
            1.0,
        )
        diagonal = alt.Chart(
            alt.Data(values=[{"value": 0}, {"value": upper_bound}])
        ).mark_line(strokeDash=[7, 5], color="#666666").encode(
            x=alt.X("value:Q", scale=alt.Scale(domain=[0, upper_bound], nice=False)),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, upper_bound], nice=False)),
        )
        points = alt.Chart(scatter_data).mark_circle(size=90, opacity=0.85).encode(
            x=alt.X(f"{x_feature}:Q", title=x_label,
                    scale=alt.Scale(domain=[0, upper_bound], nice=False)),
            y=alt.Y(f"{y_feature}:Q", title=y_label,
                    scale=alt.Scale(domain=[0, upper_bound], nice=False)),
            color=alt.Color(
                "Match result:N",
                scale=alt.Scale(
                    domain=["Win", "Draw", "Loss"],
                    range=["#2e8b57", "#808080", "#c0392b"],
                ),
                legend=alt.Legend(title="Match result"),
            ),
            tooltip=["Date", "Opponent", "Match result", x_feature, y_feature],
        )
        st.subheader(f"{x_label.title()} vs. {y_label.title()}")
        st.altair_chart(
            (diagonal + points).properties(width=450, height=450),
            width="content",
        )
        st.caption(
            "The dashed diagonal is the break-even line. Matches below it had "
            "more of the team's attacking measure than the opponent's; matches "
            "above it had more allowed than created."
        )
        team_advantage = scatter_data[x_feature] > scatter_data[y_feature]
        opponent_advantage = scatter_data[x_feature] < scatter_data[y_feature]
        tied = ~(team_advantage | opponent_advantage)
        team_advantage_count = int(team_advantage.sum())
        opponent_advantage_count = int(opponent_advantage.sum())
        tie_count = int(tied.sum())
        if team_advantage_count:
            team_advantage_wins = int(
                (team_advantage & scatter_data["Match result"].eq("Win")).sum()
            )
            team_advantage_win_rate = team_advantage_wins / team_advantage_count
            advantage_result = (
                f"Real Madrid won {team_advantage_wins} of those "
                f"{team_advantage_count} matches ({team_advantage_win_rate:.0%})"
            )
        else:
            advantage_result = "there were no matches with a team advantage"
        st.write(
            f"Real Madrid had more {x_label.lower()} than the opponent in "
            f"{team_advantage_count} matches, while the opponent had more in "
            f"{opponent_advantage_count}; the values were equal in {tie_count}. "
            f"When Real Madrid had the advantage, {advantage_result}. This "
            "helps show whether an attacking edge tended to coincide with wins, "
            "but it is not a guarantee of success: the measure does not capture "
            "every part of chance quality, defending, or finishing."
        )

    stat = st.selectbox("Match statistic to compare", features)
    base = alt.Chart(data)
    left, right = st.columns(2)
    left.altair_chart(base.mark_boxplot().encode(x="Result:N", y=alt.Y(stat, type="quantitative")), width="stretch")
    right.altair_chart(base.mark_circle(size=80).encode(
        x=alt.X(stat, type="quantitative"), y=alt.Y(target, type="quantitative"),
        tooltip=["Date", "Opponent", stat, target],
    ), width="stretch")
    stat_corr = feature_correlations(data, [stat], target)
    if not stat_corr.empty:
        value = stat_corr.iloc[0]
        direction = "positive" if value > 0 else "negative" if value < 0 else "near zero"
        st.write(
            f"The boxplot compares the typical {stat.lower()} level and its "
            f"spread in wins versus draws/losses; each point in the scatter plot "
            f"is one match. For this statistic, the linear correlation with "
            f"{target.lower()} is {value:+.2f} ({direction}). Looking at both "
            "views matters because a group average can hide variation, while "
            "the match-level view can reveal whether the relationship is "
            "consistent or driven by a few games."
        )
    st.subheader(f"Correlation with {target.lower()}")
    corr = feature_correlations(data, features, target)
    if not corr.empty:
        values = corr.rename_axis("Statistic").reset_index(name="Correlation")
        st.altair_chart(alt.Chart(values).mark_bar().encode(
            x=alt.X("Correlation:Q", scale=alt.Scale(domain=[-1, 1])),
            y=alt.Y("Statistic:N", sort="-x"), tooltip=["Statistic", "Correlation"],
        ), width="stretch")
        st.caption(
            "Correlation ranges from −1 to +1. Positive values mean the "
            "statistic tends to rise with the selected outcome; negative values "
            "mean it tends to fall. Values near 0 indicate a weak linear "
            "relationship. Correlation does not establish cause and effect."
        )
        strongest = corr.abs().idxmax()
        value = corr[strongest]
        st.write(
            f"Of the selected statistics, {strongest.lower()} has the strongest "
            f"observed linear relationship with {target.lower()} (r = "
            f"{value:+.2f}). This is useful for prioritizing patterns to "
            "investigate further, but a correlation alone cannot tell whether "
            "a tactic caused the result or whether another factor influenced both."
        )
    if len(corr) < len(features):
        st.caption("Correlation is undefined when a statistic or the target does not vary.")


def show_evaluation(data, features, target, models):
    st.subheader("Model evaluation")
    if not models:
        st.info("Select one or two models to evaluate.")
        return
    try:
        scores, predictions, contributions = compare_models(data, features, target, models)
    except ValueError as error:
        st.warning(str(error))
        return
    st.caption(f"Target: {target} · {len(data) - len(predictions)} training matches · "
               f"{len(predictions)} held-out matches. All models use the same split and same-match statistics.")
    st.dataframe(scores.style.format("{:.2f}"))
    if target == "Win":
        st.caption(
            "Accuracy is the share of held-out matches classified correctly; "
            "higher is better. F1 (win) balances how many predicted wins were "
            "right with how many actual wins were found; 1 is best and 0 is "
            "worst."
        )
        best_model = scores.loc["F1 (win)"].idxmax()
        f1 = scores.loc["F1 (win)", best_model]
        accuracy = scores.loc["Accuracy", best_model]
        comparison = (
            f"{best_model} had the highest F1 score among the selected models"
            if len(scores.columns) > 1
            else f"{best_model} had an F1 score"
        )
        st.write(
            f"On these held-out matches, {comparison} of {f1:.2f} and an "
            f"accuracy of {accuracy:.0%}. This is useful because accuracy alone "
            "can miss a model that rarely identifies wins; F1 also reflects "
            "whether predicted wins are correct and whether actual wins are "
            "being found. The held-out sample is small, so treat the comparison "
            "as an initial signal rather than a reliable forecast."
        )
    else:
        st.caption(
            f"MAE is the average absolute error when predicting {target.lower()}, "
            "measured in goals. MSE is the average squared error, so large "
            "misses count more. For both, lower is better."
        )
        best_model = scores.loc["MAE (goals)"].idxmin()
        mae = scores.loc["MAE (goals)", best_model]
        comparison = (
            f"{best_model} had the lowest MAE among the selected models"
            if len(scores.columns) > 1
            else f"{best_model} had"
        )
        st.write(
            f"On these held-out matches, {comparison}: its estimates were off "
            f"by {mae:.2f} goals on average. Lower error matters when using a "
            f"model to estimate {target.lower()}, and evaluating matches kept "
            "out of training gives a better check than measuring the training "
            "fit. With only a small sample from one team and season, this is "
            "still an exploratory comparison."
        )
    st.subheader("Held-out predictions")
    st.dataframe(predictions, hide_index=True)
    if target == "Win":
        st.caption(
            "Actual and predicted values use 1 = win and 0 = draw or loss. "
            "Each row is a match held out from model training. Comparing the "
            "columns reveals which individual matches each model got right or "
            "missed, which can expose weaknesses hidden by an overall score."
        )
    elif target == "Goal difference":
        st.caption(
            "Values are goal difference (goals scored minus goals conceded). "
            "Actual is the match result; each model column is its estimate. "
            "Positive means a win, 0 a draw, and negative a loss. The distance "
            "between actual and predicted values shows the error for each match; "
            "this helps reveal over- or under-estimation that an average metric "
            "can hide."
        )
    else:
        measure = "goals scored" if target == "Goals for" else "goals conceded"
        st.caption(
            f"Values are {measure} in each match. Actual is the match statistic; "
            "each model column is its estimate. The gap between actual and "
            "predicted values shows the error for each match and can reveal "
            "over- or under-estimation that an average metric can hide."
        )
    if not contributions.empty:
        st.subheader("Feature importance and model coefficients")
        st.dataframe(contributions.style.format("{:.3f}"))
        st.bar_chart(contributions, height=300)
        if target == "Win":
            st.caption(
                "Random-forest importance is relative and has no positive or "
                "negative direction; larger values mean the model relied more "
                "on that feature. Logistic-regression coefficients show "
                "direction: positive values favor a predicted win and negative "
                "values favor draw/loss. Neither establishes causation."
            )
        else:
            st.caption(
                "Random-forest importance is relative and has no positive or "
                "negative direction; larger values mean the model relied more "
                "on that feature. Linear-regression coefficients estimate how "
                f"the predicted {target.lower()} changes for a one-unit "
                "increase in a feature, holding the others fixed. Neither establishes "
                "causation."
            )
        forest_name = next(
            (name for name in contributions.columns if "forest" in name.lower()),
            None,
        )
        if forest_name is not None:
            top_feature = contributions[forest_name].idxmax()
            top_value = contributions.loc[top_feature, forest_name]
            st.write(
                f"For the random forest, {top_feature.lower()} has the largest "
                f"relative importance ({top_value:.3f}) among the selected "
                "features. This helps show which inputs the model used most, "
                "but it does not tell whether increasing that statistic would "
                "improve results."
            )


def show_home(matches):
    st.markdown(
        '<div class="app-title">Real Madrid match analysis</div>',
        unsafe_allow_html=True,
    )
    st.caption("La Liga · 2025–26 · Source: FBref")
    st.write(
        "Explore which match tactics are associated with winning, then compare "
        "models that predict results from Real Madrid's match statistics."
    )

    completed = matches.dropna(subset=["Goal difference"])
    wins = completed["Goal difference"].gt(0)
    xg_pair = next(
        (
            (created, allowed)
            for created, allowed in (
                ("xG", "Opponent xG"),
                ("Expected goals", "Opponent expected goals"),
            )
            if created in completed.columns and allowed in completed.columns
        ),
        None,
    )
    if xg_pair:
        metric_label = "Avg xG created"
        metric_value = f"{completed[xg_pair[0]].mean():.2f}"
        metric_description = "average expected goals created per match"
    elif "Shots on target" in completed.columns:
        metric_label = "Avg shots on target"
        metric_value = f"{completed['Shots on target'].mean():.1f}"
        metric_description = (
            "average shots on target per match; xG is not available in this dataset"
        )
    else:
        metric_label = "Avg goal difference"
        metric_value = f"{completed['Goal difference'].mean():+.2f}"
        metric_description = "average goals scored minus goals conceded per match"

    metrics = st.columns(4)
    metrics[0].metric("Matches analyzed", len(completed))
    metrics[1].metric(
        "Win rate",
        f"{wins.mean():.1%}" if not completed.empty else "—",
    )
    metrics[2].metric(
        "Avg goal difference",
        f"{completed['Goal difference'].mean():+.2f}"
        if not completed.empty else "—",
    )
    metrics[3].metric(metric_label, metric_value)
    st.caption(
        "Matches analyzed counts matches with a known score. Win rate is the "
        "share of those matches won (draws are not wins). Average goal "
        "difference is goals scored minus goals conceded per match; positive "
        f"is favorable. The final card is {metric_description}."
    )

    st.subheader("Explore the app")
    tactical, prediction = st.columns(2)
    with tactical:
        st.markdown("**Tactical Breakdown**")
        st.write(
            "Compare match statistics in wins against draws and losses, inspect "
            "the shots-on-target break-even plot, and see which statistics "
            "correlate with the selected outcome."
        )
    with prediction:
        st.markdown("**Prediction Lab**")
        st.write(
            "Compare regression and random-forest models on held-out matches, "
            "review their metrics and predictions, and inspect feature weights."
        )


def show_tactical_page():
    matches = load_matches()
    st.header("Tactical Breakdown")
    st.caption(
        "Choose an outcome or match statistic to plot, then compare it with "
        "the selected match statistics."
    )
    available_features = feature_names(matches)
    selected_target = st.selectbox(
        "Statistic to plot",
        [*TARGETS, *available_features],
        key="tactical_plot_statistic",
    )
    st.caption(
        TARGETS.get(
            selected_target,
            "Match statistic selected as the value to plot and correlate.",
        )
    )
    selected_features = st.multiselect(
        "Match statistics to compare",
        available_features,
        default=[
            feature
            for feature in DEFAULT_FEATURES
            if feature in available_features
        ],
        key="tactical_features",
    )

    if not selected_features:
        st.info("Select at least one match statistic to analyze.")
        return
    comparison_features = [
        feature for feature in selected_features if feature != selected_target
    ]
    if not comparison_features:
        st.info("Select at least one different match statistic to compare.")
        return
    data = matches.dropna(subset=[*selected_features, selected_target])
    st.caption(f"{len(data)} of {len(matches)} matches have complete data.")
    if len(data) < 4:
        st.info("Not enough complete matches. Try a different selection.")
        return
    show_analysis(data, comparison_features, selected_target)


def show_prediction_page():
    matches = load_matches()
    st.header("Prediction Lab")
    st.caption("Compare models predicting match outcomes from selected statistics.")
    target, features, model_column = st.columns([1, 2, 1])
    with target:
        selected_target = st.selectbox(
            "Prediction target",
            list(TARGETS),
            key="prediction_target",
        )
        st.caption(TARGETS[selected_target])
    available_features = feature_names(matches)
    with features:
        selected_features = st.multiselect(
            "Model features",
            available_features,
            default=[
                feature
                for feature in DEFAULT_FEATURES
                if feature in available_features
            ],
            key="prediction_features",
        )
    with model_column:
        options = list(MODELS[selected_target])
        selected_models = st.multiselect(
            "Models to compare",
            options,
            default=options,
            max_selections=2,
            key=f"prediction_models_{selected_target}",
        )

    if not selected_features:
        st.info("Select at least one model feature.")
        return
    data = matches.dropna(subset=[*selected_features, selected_target])
    st.caption(f"{len(data)} of {len(matches)} matches have complete data.")
    if len(data) < 4:
        st.info("Not enough complete matches. Try a different selection.")
        return
    show_evaluation(data, selected_features, selected_target, selected_models)


def main():
    st.set_page_config(page_title="Real Madrid match analysis", layout="wide")
    st.markdown(
        """
        <style>
        .app-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 3.25rem;
            font-weight: 700;
            line-height: 1.1;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
        }
        [data-testid="stTopNav"] {
            width: 100%;
        }
        [data-testid="stTopNav"] > div:not(.rc-overflow-item-rest) {
            flex: 1 1 0 !important;
            min-width: 0;
        }
        [data-testid="stTopNavLinkContainer"] {
            width: 100%;
        }
        [data-testid="stTopNavLink"] {
            box-sizing: border-box;
            justify-content: center;
            min-height: 3.25rem;
            padding: 0.6rem 1rem;
            width: 100%;
        }
        [data-testid="stTopNavLink"] p {
            font-size: 1.15rem !important;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    page = st.navigation(
        [
            st.Page(show_home_page, title="Home", default=True),
            st.Page(show_tactical_page, title="Tactical Breakdown"),
            st.Page(show_prediction_page, title="Prediction Lab"),
        ],
        position="top",
    )
    page.run()


def show_home_page():
    show_home(load_matches())


if __name__ == "__main__":
    main()
