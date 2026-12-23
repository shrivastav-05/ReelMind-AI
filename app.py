
import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from strategy_engine import (
    run_marketpulse_intelligence,
    generate_marketing_report
)

from customer_intelligence import (
    analyze_customer_review
)

st.set_page_config(
    page_title="MarketPulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""


<style>

/* MAIN WORKSPACE */

.stApp,
[data-testid="stAppViewContainer"] {
    background: #F1F5F9 !important;
    color: #14243B !important;
}

[data-testid="stHeader"] {
    background: #F1F5F9 !important;
}

.block-container {
    max-width: 1400px;
    padding-top: 2.2rem;
    padding-bottom: 1.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

html, body {
    font-family: Arial, sans-serif;
    font-size: 14px;
}

/* HEADINGS */

.stMain h1 {
    font-size: 27px !important;
    font-weight: 700;
    color: #14243B !important;
}

.stMain h2 {
    font-size: 21px !important;
    color: #14243B !important;
}

.stMain h3 {
    font-size: 17px !important;
    color: #14243B !important;
}

.stMain p,
.stMain label {
    color: #334155 !important;
    font-size: 13px !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #14243B !important;
    border-right: 1px solid #243B53;
}

[data-testid="stSidebar"] h1 {
    font-size: 22px !important;
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #F1F5F9 !important;
    font-size: 13px;
}

[data-testid="stSidebar"]
[role="radiogroup"] label {
    padding: 6px 10px;
    border-radius: 6px;
    margin: 1px 0;
}

[data-testid="stSidebar"]
[role="radiogroup"] label:hover {
    background: #243B53;
}

/* INPUT FIELDS */

.stTextInput input,
.stTextArea textarea {
    background: #FFFFFF !important;
    color: #14243B !important;
    font-size: 13px !important;
    border-radius: 7px;
}

.stTextInput input {
    min-height: 36px;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #64748B !important;
    opacity: 1;
}

[data-baseweb="input"],
[data-baseweb="textarea"] {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 7px !important;
}

/* KPI CARDS */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px;
    box-shadow: 0 2px 5px #14243B08;
}

[data-testid="stMetricValue"] {
    color: #0F766E !important;
    font-size: 26px !important;
}

[data-testid="stMetricLabel"] {
    font-size: 12px !important;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    border-radius: 7px;
    min-height: 38px;
    font-size: 13px;
    font-weight: 600;
}

.stButton > button[kind="primary"] {
    background: #0F766E !important;
    border: none !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover {
    background: #115E59 !important;
}

/* COMPACT SPACING */

[data-testid="stVerticalBlock"] {
    gap: 0.75rem;
}

hr {
    margin: 12px 0 !important;
    border-color: #CBD5E1 !important;
}

/* EXPANDERS */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}

/* CAPTIONS */

.stMain [data-testid="stCaptionContainer"] p {
    color: #64748B !important;
    font-size: 12px !important;
}

</style>


""", unsafe_allow_html=True)

if "result" not in st.session_state:
    st.session_state.result = None

def format_metric(value, suffix=""):

    if value is None or pd.isna(value):
        return "Unavailable"

    return f"{value:.1f}{suffix}"

def show_table(df):

    if df is None or df.empty:

        st.info("No available records.")

    else:

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

def show_chart(fig):

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#14243B",
        margin=dict(l=20, r=20, t=50, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

def collect_public_reviews(url):
    # Only explicit schema.org Review objects, not arbitrary page text.
    import json
    from bs4 import BeautifulSoup
    from strategy_engine import check_website_permission, fetch_public_page
    if not check_website_permission(url):
        raise ValueError("Review page access unavailable or not permitted.")
    page = fetch_public_page(url)
    soup = BeautifulSoup(page["content"], "html.parser")
    found = []
    def walk(obj):
        if isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            types = obj.get("@type", [])
            if isinstance(types, str):
                types = [types]
            if any(str(t).split("/")[-1] == "Review" for t in types):
                body = obj.get("reviewBody")
                if isinstance(body, str) and body.strip():
                    found.append(body.strip())
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    walk(value)
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            walk(json.loads(script.get_text() or script.string or ""))
        except (ValueError, RecursionError):
            continue
    for tag in soup.select('[itemprop="reviewBody"]'):
        text = tag.get_text(" ", strip=True) or tag.get("content", "")
        if text:
            found.append(text)
    return list(dict.fromkeys(found))[:1000]



with st.sidebar:

    st.title("MarketPulse AI")

    st.caption(
        "DIGITAL MARKETING INTELLIGENCE"
    )

    st.divider()

    page = st.radio(

        "WORKSPACE",

        [
            "Business Setup",
            "Executive Overview",
            "Website Audit",
            "Competitor Analysis",
            "SEO Content Studio",
            "Customer Intelligence",
            "Market Forecast",
            "AI Action Plan",
            "Reports"
        ]
    )

    st.divider()

    st.caption("INTELLIGENCE ENGINE")

    st.write("Sentiment Analysis")
    st.write("Trend Forecasting")
    st.write("SEO & NLP Intelligence")
    st.write("Strategy Recommendation")

    st.divider()

    if st.session_state.result is not None:

        st.success("Analysis Available")

        st.caption(
            st.session_state.result["business_name"]
        )

    else:

        st.info("Start a business analysis.")

    st.caption("MarketPulse AI | Version 1.0")

st.title(page)

st.caption(
    "Analyze • Predict • Recommend • Improve"
)


if page == "Business Setup":

    st.subheader("Configure Your Business")

    st.info(
        "Enter business information to generate "
        "personalized marketing intelligence."
    )

    col1, col2 = st.columns(2)

    with col1:

        business_name = st.text_input(
            "Business / Brand Name",
            placeholder="FashionHub"
        )

        website_url = st.text_input(
            "Your Website URL",
            placeholder="https://yourwebsite.com"
        )

    with col2:

        product_name = st.text_input(
            "Product / Category",
            placeholder="Denim Jackets"
        )

        competitor_url = st.text_input(
            "Competitor Website URL (Optional)",
            placeholder="https://competitor.com"
        )

    st.divider()

    st.subheader("Customer Review Intelligence")
    source = st.radio("Review source", ["Automatic website reviews", "Historical market research", "Upload CSV", "Manual entry", "Skip reviews"], horizontal=False)
    reviews = []
    review_url = ""
    if source == "Automatic website reviews":
        review_url = st.text_input("Public product review page URL", placeholder="Leave blank to use your website URL")
        st.caption("Reads supported public structured reviews only. No login or access restrictions are bypassed.")
    elif source == "Historical market research":
        st.warning("Historical Amazon fashion sample, not reviews of your business. Matches product words in review text only.")
    elif source == "Upload CSV":
        uploaded = st.file_uploader("Optional review CSV", type=["csv"])
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded, nrows=10000)
                column = st.selectbox("Review text column", df.columns.tolist())
                reviews = df[column].dropna().astype(str).tolist()
            except Exception as error:
                st.error(str(error))
    elif source == "Manual entry":
        reviews = st.text_area("One review per line").splitlines()

    st.divider()

    use_live = st.toggle(

        "Allow Live Website Analysis",

        value=True,

        help="Use available cached data when live "
             "analysis is unavailable."
    )

    st.caption(
        "Trend predictions use the available historical "
        "dataset, not a live Google Trends feed."
    )

    if st.button(

        "Generate Complete Business Intelligence",

        type="primary",

        use_container_width=True
    ):

        if not all([

            business_name.strip(),

            product_name.strip(),

            website_url.strip()
        ]):

            st.error(
                "Enter business name, product name "
                "and website URL."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing business data and "
                    "generating personalized strategies..."
                ):

                    review_note = source
                    if source == "Automatic website reviews":
                        if use_live:
                            try:
                                reviews = collect_public_reviews(review_url.strip() or website_url)
                            except Exception as error:
                                st.warning(f"Review collection unavailable: {error}")
                        else:
                            st.warning("Automatic review collection requires live mode.")
                    elif source == "Historical market research":
                        import re
                        historical = pd.read_csv(PROJECT_ROOT / "data/processed/cleaned_customer_reviews.csv")
                        text = historical["clean_text"].fillna("").astype(str)
                        words = re.findall(r"[a-zA-Z]+", product_name.lower())
                        mask = pd.Series(bool(words), index=text.index)
                        for word in words:
                            mask &= text.str.contains(r"\b" + re.escape(word) + r"s?\b", case=False, regex=True)
                        reviews = text[mask].head(1000).tolist()
                    reviews = list(dict.fromkeys(r.strip() for r in reviews if r.strip()))
                    if not reviews:
                        st.info("No reviews available. Continuing without customer analysis.")
                    result = run_marketpulse_intelligence(

                        business_name=business_name,

                        product_name=product_name,

                        website_url=website_url,

                        competitor_url=competitor_url,

                        reviews=reviews[:10000],

                        use_live=use_live
                    )

                    result["review_source"] = review_note
                    result["business_summary"]["review_source"] = review_note
                    if source == "Historical market research":
                        actions = result["business_action_plan"]
                        mask = actions["source"] == "Customer Intelligence"
                        actions.loc[mask, "source"] = "Historical Market Research"
                        actions.loc[mask, "evidence"] = "Historical sample only; verify against your own customers. " + actions.loc[mask, "evidence"].fillna("")
                    for state_key in list(st.session_state.keys()):

                        if state_key.startswith(
                            ("action_", "title_", "meta_")
                        ):

                            del st.session_state[state_key]

                    st.session_state.completed_actions = set()

                    st.session_state.result = result

                st.success(
                    "Analysis generated. Review the "
                    "data availability and results "
                    "using the sidebar."
                )

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )

elif st.session_state.result is None:

    st.info(
        "Please complete Business Setup first."
    )

else:

    result = st.session_state.result

    summary = result["business_summary"]

    st.caption(
        f'{result["business_name"]} | '
        f'{result["product_name"]}'
    )


    if page == "Executive Overview":

        st.caption("Review source: " + result.get("review_source", "Not recorded"))
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(

            "Website SEO Health",

            format_metric(
                summary["website_seo_score"],
                "/100"
            )
        )

        col2.metric(

            "Competitor SEO",

            format_metric(
                summary["competitor_seo_score"],
                "/100"
            )
        )

        col3.metric(

            "Negative Reviews",

            format_metric(
                summary["negative_review_percentage"],
                "%"
            )
        )

        col4.metric(

            "High Priority Actions",

            summary["high_priority_actions"]
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("SEO Performance")

            seo_df = pd.DataFrame({

                "Website": [
                    "Your Website",
                    "Competitor"
                ],

                "Score": [

                    summary["website_seo_score"],

                    summary["competitor_seo_score"]
                ]
            }).dropna()

            if not seo_df.empty:

                fig = px.bar(

                    seo_df,

                    x="Website",

                    y="Score",

                    color="Website",

                    text_auto=True,

                    color_discrete_sequence=[
                        "#14B8A6",
                        "#818CF8"
                    ]
                )

                fig.update_yaxes(range=[0, 100])

                show_chart(fig)

            else:

                st.info("SEO data unavailable.")

        with right:

            st.subheader("Customer Sentiment")

            sentiment = result[
                "customer_intelligence"
            ]["sentiment_distribution"]

            if sentiment:

                fig = px.pie(

                    names=list(sentiment.keys()),

                    values=list(sentiment.values()),

                    hole=0.65,

                    color=list(sentiment.keys()),

                    color_discrete_map={

                        "Positive": "#14B8A6",

                        "Neutral": "#F59E0B",

                        "Negative": "#EF4444"
                    }
                )

                show_chart(fig)

            else:

                st.info("No customer reviews provided.")

        st.subheader("Market Intelligence")

        st.metric(
            "Product Trend",
            summary["trend_status"]
        )

        st.subheader("Top Recommended Actions")

        show_table(

            result["business_action_plan"]

            .head(5)
        )

        st.subheader("Data Availability")

        for key in [
            "website_intelligence",
            "competitor_intelligence"
        ]:

            website = result[key]

            st.write(

                key.replace("_", " ").title(),

                website.get("scraping_status"),

                website.get("data_source"),

                website.get("collected_at", "")
            )


    elif page == "Website Audit":

        website = result["website_intelligence"]

        seo = result["website_seo"]

        if website.get("scraping_status") != "Success":

            st.warning(
                website.get(
                    "error",
                    "Website data unavailable."
                )
            )

        else:

            st.caption(
                f'Source: {website.get("data_source")} | '
                f'Collected: {website.get("collected_at")}'
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "SEO Health",

                format_metric(
                    seo["seo_health_score"],
                    "/100"
                )
            )

            col2.metric(
                "SEO Category",
                seo["seo_category"]
            )

            col3.metric(
                "Content Words",
                website["word_count"]
            )

            st.subheader("SEO Health Analysis")

            fig = go.Figure(go.Indicator(

                mode="gauge+number",

                value=seo["seo_health_score"],

                gauge={

                    "axis": {"range": [0, 100]},

                    "bar": {"color": "#14B8A6"},

                    "steps": [

                        {
                            "range": [0, 40],
                            "color": "#4C1D24"
                        },

                        {
                            "range": [40, 60],
                            "color": "#59451A"
                        },

                        {
                            "range": [60, 100],
                            "color": "#123D3B"
                        }
                    ]
                }
            ))

            show_chart(fig)

            st.subheader("SEO Technical Checks")

            for check, value in seo["checks"].items():

                label = check.replace(
                    "_", " "
                ).title()

                if value is None:

                    st.info(f"{label}: Not Applicable")

                elif value == 1:

                    st.success(f"{label}: Passed")

                elif value == 0:

                    st.warning(f"{label}: Needs Improvement")

                else:

                    st.write(f"{label}: {value:.1%}")

            st.subheader("Recommended Solutions")

            actions = result["business_action_plan"]

            show_table(

                actions[
                    actions["source"] == "Website SEO Analysis"
                ]
            )

            st.caption(
                "Custom page-level SEO score, "
                "not an official Google ranking score."
            )


    elif page == "Competitor Analysis":

        st.subheader("Website Performance Comparison")

        show_table(
            result["competitor_comparison"]
        )

        for key in [
            "website_intelligence",
            "competitor_intelligence"
        ]:

            website = result[key]

            st.caption(

                f'{key}: '

                f'{website.get("data_source", "Unavailable")} | '

                f'{website.get("collected_at", "")}'
            )

        content = result["content_intelligence"]

        st.subheader("Content Intelligence")

        st.metric(

            "Content Similarity",

            format_metric(
                content["content_similarity"],
                "%"
            )
        )

        st.subheader("Competitor Content Gaps")

        show_table(content["content_gaps"])

        st.subheader("Competitive Improvement Plan")

        actions = result["business_action_plan"]

        show_table(

            actions[

                actions["source"].isin([

                    "Competitor Intelligence",

                    "Content Intelligence"
                ])
            ]
        )

        st.caption(
            "Content similarity measures textual overlap, "
            "not business competitiveness or ranking."
        )


    elif page == "SEO Content Studio":

        st.subheader(
            "Personalized SEO Content Recommendations"
        )

        tab1, tab2, tab3 = st.tabs([

            "SEO Keywords",

            "SEO Titles",

            "Meta Descriptions"
        ])

        with tab1:

            keywords = result["seo_keywords"]

            show_table(keywords)

            if not keywords.empty:

                st.download_button(

                    "Download Recommended Keywords",

                    data="\n".join(
                        keywords["keyword"]
                    ),

                    file_name="seo_keywords.txt",

                    mime="text/plain"
                )

            st.caption(
                "Keyword relevance is based on product "
                "information and available page content. "
                "Search volume is not measured."
            )

        with tab2:

            for index, row in result[
                "seo_titles"
            ].iterrows():

                st.text_area(

                    f"SEO Title {index + 1}",

                    value=row["suggested_title"],

                    key=f"title_{index}",

                    height=75
                )

                st.caption(
                    f'{row["character_count"]} characters | '
                    f'{row["length_status"]}'
                )

        with tab3:

            for index, row in result[
                "meta_descriptions"
            ].iterrows():

                st.text_area(

                    f"Meta Description {index + 1}",

                    value=row["suggested_description"],

                    key=f"meta_{index}",

                    height=110
                )

                st.caption(
                    f'{row["character_count"]} characters | '
                    f'{row["length_status"]}'
                )

        st.info(
            "Review suggested content for accuracy "
            "before publishing."
        )


    elif page == "Customer Intelligence":

        customer = result["customer_intelligence"]

        st.subheader("Customer Feedback Intelligence")
        st.caption("Review source: " + result.get("review_source", "Not recorded"))
        if result.get("review_source") == "Historical market research":
            st.warning("Historical market sample, not business-specific feedback.")

        if customer["status"] == "Success":

            distribution = customer["sentiment_distribution"]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Reviews",
                customer["total_reviews"]
            )

            col2.metric(
                "Positive",
                distribution.get("Positive", 0)
            )

            col3.metric(
                "Neutral",
                distribution.get("Neutral", 0)
            )

            col4.metric(
                "Negative",
                distribution.get("Negative", 0)
            )

            st.divider()

            left, right = st.columns(2)

            with left:

                st.subheader("Sentiment Distribution")

                fig = px.pie(
                    names=list(distribution.keys()),
                    values=list(distribution.values()),
                    hole=0.6,
                    color=list(distribution.keys()),
                    color_discrete_map={
                        "Positive": "#14B8A6",
                        "Neutral": "#F59E0B",
                        "Negative": "#EF4444"
                    }
                )

                show_chart(fig)

            with right:

                st.subheader("Major Customer Problems")

                problems = customer["problem_summary"]

                if not problems.empty:

                    fig = px.bar(
                        problems,
                        x="affected_percentage",
                        y="problem",
                        orientation="h",
                        color="affected_percentage",
                        color_continuous_scale="Teal"
                    )

                    fig.update_layout(
                        yaxis=dict(autorange="reversed")
                    )

                    show_chart(fig)

                else:

                    st.info(
                        "No known complaint patterns detected."
                    )

            st.subheader("Problem-Specific Solutions")

            show_table(customer["action_plan"])

            st.subheader("Detailed Review Analysis")

            show_table(customer["review_analysis"])

            st.caption(
                "One review can contain multiple problems. "
                "Complaint percentages may exceed 100% "
                "when added together."
            )

        else:

            st.info("No customer reviews provided.")

        st.divider()

        st.subheader("Live Sentiment Prediction")

        review_input = st.text_area(
            "Enter a new customer review",
            placeholder="The jacket is too small...",
            height=90
        )

        if st.button(
            "Analyze Customer Review",
            type="primary"
        ):

            if not review_input.strip():

                st.warning("Please enter a review.")

            else:

                try:

                    prediction = analyze_customer_review(
                        review_input
                    )

                    if prediction["status"] == "Success":

                        st.metric(
                            "Predicted Sentiment",
                            prediction["sentiment"]
                        )

                        st.metric(
                            "Detected Problems",
                            prediction["total_problems"]
                        )

                        for recommendation in prediction[
                            "recommendations"
                        ]:

                            with st.expander(
                                recommendation["problem"],
                                expanded=True
                            ):

                                st.write("Recommended Solutions")

                                for action in recommendation[
                                    "recommended_actions"
                                ]:

                                    st.write("- " + action)

                        if not prediction["recommendations"]:

                            st.info(
                                "No known complaint pattern "
                                "was detected."
                            )

                    else:

                        st.warning("Invalid review input.")

                except Exception as error:

                    st.error(str(error))

        st.caption(
            "Sentiment is predicted by the trained ML model. "
            "Complaint detection uses predefined patterns."
        )


    elif page == "Market Forecast":

        trend = result["trend_intelligence"]

        if trend["status"] != "Success":

            st.warning(
                f'Trend Status: {trend["status"]}'
            )

            if trend.get("available_products"):

                st.write("Available Product Categories:")

                st.write(
                    trend["available_products"]
                )

            if trend.get("error"):

                st.caption(trend["error"])

        else:

            opportunities = trend["opportunities"]

            opportunity = opportunities.iloc[0]

            st.caption(
                f'Model: {trend["model_name"]} | '
                f'History ends: {trend["history_end_date"]}'
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Current Interest",
                format_metric(
                    opportunity["current_interest"],
                    "/100"
                )
            )

            col2.metric(
                "Predicted Average",
                format_metric(
                    opportunity["predicted_average"],
                    "/100"
                )
            )

            col3.metric(
                "Predicted Growth",
                format_metric(
                    opportunity["predicted_growth_pct"],
                    "%"
                )
            )

            col4.metric(
                "Trend Status",
                opportunity["trend_status"]
            )

            st.divider()

            st.subheader(
                "Historical & Future Market Trends"
            )

            history = pd.read_csv(
                PROJECT_ROOT /
                "data/processed/cleaned_fashion_trends.csv",
                parse_dates=["date"]
            ).sort_values("date")

            keyword = opportunity["keyword"]

            forecasts = trend["forecasts"].sort_values(
                "date"
            )

            fig = go.Figure()

            if keyword in history.columns:

                historical = history.tail(26)

                fig.add_trace(go.Scatter(

                    x=historical["date"],

                    y=historical[keyword],

                    mode="lines",

                    name="Historical Interest",

                    line=dict(
                        color="#14B8A6",
                        width=3
                    )
                ))

            fig.add_trace(go.Scatter(

                x=forecasts["date"],

                y=forecasts["predicted_interest"],

                mode="lines+markers",

                name="Future Forecast",

                line=dict(
                    color="#A78BFA",
                    width=3,
                    dash="dash"
                )
            ))

            fig.update_yaxes(
                range=[0, 100],
                title="Search Interest"
            )

            fig.update_xaxes(title="Date")

            show_chart(fig)

            st.subheader("Four-Week Forecast")

            show_table(forecasts)

            st.subheader("Marketing Campaign Strategy")

            for strategy in trend["strategies"]:

                st.success(
                    strategy["strategy"]
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Priority",
                    strategy["priority"]
                )

                col2.metric(
                    "Predicted Peak Date",
                    strategy["peak_forecast_date"]
                )

                st.write("Recommended Marketing Actions")

                for action in strategy[
                    "recommended_actions"
                ]:

                    st.write("- " + action)

            st.caption(
                "Forecasts represent relative Google Trends "
                "search interest, not predicted sales or "
                "guaranteed marketing returns. Forecast dates "
                "start after the latest available observation."
            )


    elif page == "AI Action Plan":

        actions = result["business_action_plan"].copy()

        st.subheader(
            "Personalized Business Improvement Plan"
        )

        if "completed_actions" not in st.session_state:

            st.session_state.completed_actions = set()

        completed = st.session_state.completed_actions

        total_actions = len(actions)

        completed_count = sum(
            int(action_id) in completed
            for action_id in actions["action_id"]
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Actions",
            total_actions
        )

        col2.metric(
            "High Priority",
            summary["high_priority_actions"]
        )

        col3.metric(
            "Completed",
            completed_count
        )

        col4.metric(
            "Pending",
            total_actions - completed_count
        )

        if total_actions:

            st.progress(
                completed_count / total_actions
            )

        selected_priorities = st.multiselect(

            "Filter by Priority",

            ["High", "Medium", "Low"],

            default=["High", "Medium", "Low"]
        )

        filtered_actions = actions[
            actions["priority"].isin(
                selected_priorities
            )
        ]

        st.divider()

        for _, row in filtered_actions.iterrows():

            action_id = int(row["action_id"])

            heading = (
                f'{action_id}. {row["problem"]} '
                f'| {row["priority"]} Priority'
            )

            with st.expander(heading):

                st.write("**Recommended Solution**")

                st.write(row["recommended_action"])

                st.write("**Intelligence Source**")

                st.write(row["source"])

                st.write("**Suggested Timeline**")

                st.write(row["suggested_timeline"])

                if pd.notna(row["evidence"]):

                    st.write("**Supporting Evidence**")

                    st.write(row["evidence"])

                checked = st.checkbox(

                    "Mark as Completed",

                    value=action_id in completed,

                    key=f"action_{action_id}"
                )

                if checked != (action_id in completed):

                    if checked:

                        completed.add(action_id)

                    else:

                        completed.discard(action_id)

                    st.rerun()

        actions["status"] = actions["action_id"].apply(

            lambda action_id:

                "Completed"
                if int(action_id) in completed
                else "Pending"
        )

        result["business_action_plan"] = actions

        st.caption(
            "Priorities and timelines are suggested "
            "business planning rules."
        )


    elif page == "Reports":

        st.subheader("Business Intelligence Reports")

        st.write(
            "Download the complete personalized "
            "marketing intelligence report."
        )

        completed = st.session_state.get(
            "completed_actions",
            set()
        )

        report_actions = result[
            "business_action_plan"
        ].copy()

        report_actions["status"] = report_actions[
            "action_id"
        ].apply(

            lambda action_id:

                "Completed"
                if int(action_id) in completed
                else "Pending"
        )

        result["business_action_plan"] = report_actions

        st.subheader("Report Summary")

        show_table(
            pd.DataFrame([summary])
        )

        try:

            report_data = generate_marketing_report(
                result
            )

            st.download_button(

                label="Download Complete Excel Report",

                data=report_data,

                file_name="MarketPulse_AI_Report.xlsx",

                mime=(
                    "application/vnd.openxmlformats-"
                    "officedocument.spreadsheetml.sheet"
                ),

                type="primary",

                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Report generation failed: {error}"
            )

        st.subheader("Individual Reports")

        report_options = {

            "Business Action Plan":
                result["business_action_plan"],

            "SEO Keywords":
                result["seo_keywords"],

            "Competitor Comparison":
                result["competitor_comparison"],

            "Customer Problems":
                result["customer_intelligence"][
                    "problem_summary"
                ],

            "Future Forecast":
                result["trend_intelligence"][
                    "forecasts"
                ]
        }

        for report_name, dataframe in report_options.items():

            if not dataframe.empty:

                safe_df = dataframe.copy()

                for column in safe_df.select_dtypes(
                    include=["object", "string"]
                ).columns:

                    safe_df[column] = safe_df[column].map(

                        lambda value:

                            "'" + value

                            if isinstance(value, str)
                            and value.lstrip().startswith(
                                ("=", "+", "-", "@")
                            )

                            else value
                    )

                st.download_button(

                    label=f"Download {report_name}",

                    data=safe_df.to_csv(index=False),

                    file_name=(
                        report_name.lower()
                        .replace(" ", "_") + ".csv"
                    ),

                    mime="text/csv",

                    use_container_width=True
                )

        st.caption(
            f'Report generated: {result["generated_at"]}'
        )


st.divider()

st.caption(
    "MarketPulse AI | AI-Powered Competitive Digital "
    "Marketing Intelligence & Strategy Recommendation System"
)

st.caption(
    "Machine Learning • NLP • Business Analytics • "
    "Decision Support"
)
