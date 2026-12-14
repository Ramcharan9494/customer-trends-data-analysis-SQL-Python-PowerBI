import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Customer Shopping Behavior Analysis",
    page_icon="🛍️",
    layout="wide",
)

# -----------------------------
# Data loading and preparation
# -----------------------------
DEFAULT_CSV = Path(__file__).parent / "customer_shopping_behavior.csv"

COLUMN_MAP = {
    "Customer ID": "customer_id",
    "Age": "age",
    "Gender": "gender",
    "Item Purchased": "item_purchased",
    "Category": "category",
    "Purchase Amount (USD)": "purchase_amount",
    "Location": "location",
    "Size": "size",
    "Color": "color",
    "Season": "season",
    "Review Rating": "review_rating",
    "Subscription Status": "subscription_status",
    "Shipping Type": "shipping_type",
    "Discount Applied": "discount_applied",
    "Promo Code Used": "promo_code_used",
    "Previous Purchases": "previous_purchases",
    "Payment Method": "payment_method",
    "Frequency of Purchases": "frequency_of_purchases",
}

FREQUENCY_DAYS = {
    "Fortnightly": 14,
    "Weekly": 7,
    "Monthly": 30,
    "Quarterly": 90,
    "Bi-Weekly": 14,
    "Annually": 365,
    "Every 3 Months": 90,
}


@st.cache_data
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(file_bytes))
    # Accept either the original CSV headers or already-standardized headers.
    if set(COLUMN_MAP).issubset(raw.columns):
        df = raw.rename(columns=COLUMN_MAP)
    else:
        df = raw.copy()
        df.columns = (
            df.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"[^a-z0-9]+", "_", regex=True)
            .str.strip("_")
        )
        df = df.rename(
            columns={
                "purchase_amount_usd": "purchase_amount",
                "age_groups": "age_group",
                "purchase_frequancy_days": "purchase_frequency_days",
            }
        )

    required = {
        "customer_id", "age", "gender", "item_purchased", "category",
        "purchase_amount", "season", "review_rating", "subscription_status",
        "shipping_type", "discount_applied", "previous_purchases",
        "frequency_of_purchases",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    numeric_cols = [
        "customer_id", "age", "purchase_amount", "review_rating",
        "previous_purchases",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # The project report describes category-level median imputation.
    df["review_rating"] = df.groupby("category")["review_rating"].transform(
        lambda s: s.fillna(s.median())
    )
    df["review_rating"] = df["review_rating"].fillna(df["review_rating"].median())

    # Match the project's four age bands, using quartiles.
    labels = ["Young Adult", "Adult", "Middle-aged", "Senior"]
    try:
        df["age_group"] = pd.qcut(
            df["age"], q=4, labels=labels, duplicates="drop"
        )
    except ValueError:
        df["age_group"] = pd.cut(df["age"], bins=4, labels=labels)

    df["purchase_frequency_days"] = df["frequency_of_purchases"].map(
        FREQUENCY_DAYS
    )
    # The SQL analysis uses discount_applied; promo_code_used is not needed.
    return df


def money(value):
    return f"${value:,.2f}"


st.title("🛍️ Customer Shopping Behavior Analysis")
st.caption(
    "Explore 3,900 retail purchase records, customer segments, product preferences, "
    "discount usage, shipping and subscription patterns."
)

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader("Upload customer shopping CSV", type=["csv"])
    st.caption("For deployment, keep the project CSV beside app.py.")
    if uploaded_file is not None:
        csv_bytes = uploaded_file.getvalue()
    elif DEFAULT_CSV.exists():
        csv_bytes = DEFAULT_CSV.read_bytes()
        st.success("Using the project CSV bundled with this app.")
    else:
        st.warning("Upload the customer shopping CSV to begin.")
        st.stop()

try:
    df = load_csv(csv_bytes)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

# -----------------------------
# Sidebar filters
# -----------------------------
with st.sidebar:
    st.divider()
    st.header("Dashboard filters")
    gender_options = sorted(df["gender"].dropna().astype(str).unique())
    category_options = sorted(df["category"].dropna().astype(str).unique())
    season_options = sorted(df["season"].dropna().astype(str).unique())
    subscription_options = sorted(
        df["subscription_status"].dropna().astype(str).unique()
    )

    selected_gender = st.multiselect("Gender", gender_options, default=gender_options)
    selected_category = st.multiselect(
        "Category", category_options, default=category_options
    )
    selected_season = st.multiselect("Season", season_options, default=season_options)
    selected_subscription = st.multiselect(
        "Subscription status", subscription_options, default=subscription_options
    )
    if st.button("Reset filters"):
        st.rerun()

filtered = df[
    df["gender"].astype(str).isin(selected_gender)
    & df["category"].astype(str).isin(selected_category)
    & df["season"].astype(str).isin(selected_season)
    & df["subscription_status"].astype(str).isin(selected_subscription)
].copy()

if filtered.empty:
    st.warning("No records match these filters. Change one or more filters.")
    st.stop()

# -----------------------------
# KPI cards
# -----------------------------
total_revenue = filtered["purchase_amount"].sum()
record_count = len(filtered)
avg_purchase = filtered["purchase_amount"].mean()
avg_rating = filtered["review_rating"].mean()
subscription_rate = (
    filtered["subscription_status"].astype(str).eq("Yes").mean() * 100
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Purchase revenue", money(total_revenue))
k2.metric("Purchase records", f"{record_count:,}")
k3.metric("Average purchase", money(avg_purchase))
k4.metric("Average rating", f"{avg_rating:.2f} / 5")
k5.metric("Subscription rate", f"{subscription_rate:.1f}%")

st.caption(f"Showing {record_count:,} of {len(df):,} records after filtering.")
st.divider()

# -----------------------------
# Main charts
# -----------------------------
left, right = st.columns(2)

with left:
    st.subheader("Revenue by gender")
    gender_revenue = (
        filtered.groupby("gender", as_index=False)["purchase_amount"]
        .sum()
        .sort_values("purchase_amount", ascending=False)
    )
    fig = px.bar(
        gender_revenue, x="gender", y="purchase_amount",
        color="gender", text_auto=".2s",
        labels={"gender": "Gender", "purchase_amount": "Revenue (USD)"},
    )
    fig.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Revenue by product category")
    category_revenue = (
        filtered.groupby("category", as_index=False)["purchase_amount"]
        .sum()
        .sort_values("purchase_amount", ascending=False)
    )
    fig = px.bar(
        category_revenue, x="category", y="purchase_amount",
        color="category", text_auto=".2s",
        labels={"category": "Category", "purchase_amount": "Revenue (USD)"},
    )
    fig.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Revenue by season")
    season_revenue = (
        filtered.groupby("season", as_index=False)["purchase_amount"]
        .sum()
        .sort_values("purchase_amount", ascending=False)
    )
    fig = px.bar(
        season_revenue, x="season", y="purchase_amount",
        color="season", text_auto=".2s",
        labels={"season": "Season", "purchase_amount": "Revenue (USD)"},
    )
    fig.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Revenue by age group")
    age_revenue = (
        filtered.groupby("age_group", observed=False, as_index=False)["purchase_amount"]
        .sum()
        .sort_values("purchase_amount", ascending=False)
    )
    fig = px.bar(
        age_revenue, x="age_group", y="purchase_amount",
        color="age_group", text_auto=".2s",
        labels={"age_group": "Age group", "purchase_amount": "Revenue (USD)"},
    )
    fig.update_layout(showlegend=False, xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Subscription mix")
    subscription_mix = (
        filtered["subscription_status"].value_counts()
        .rename_axis("subscription_status").reset_index(name="records")
    )
    fig = px.pie(
        subscription_mix, names="subscription_status", values="records",
        hole=0.55, title="Share of filtered purchase records",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Average purchase by shipping type")
    shipping = (
        filtered[filtered["shipping_type"].isin(["Standard", "Express"])]
        .groupby("shipping_type", as_index=False)["purchase_amount"].mean()
    )
    if not shipping.empty:
        fig = px.bar(
            shipping, x="shipping_type", y="purchase_amount",
            color="shipping_type", text_auto=".2f",
            labels={"shipping_type": "Shipping type", "purchase_amount": "Average purchase (USD)"},
        )
        fig.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No Standard or Express shipping records in the current filter.")

st.divider()

# -----------------------------
# Business questions from SQL
# -----------------------------
st.header("Business questions and findings")

tab1, tab2, tab3 = st.tabs(
    ["Products & discounts", "Customer segments", "Subscription & age"]
)

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top 5 products by average rating")
        ratings = (
            filtered.groupby("item_purchased", as_index=False)["review_rating"]
            .mean().sort_values("review_rating", ascending=False).head(5)
        )
        st.dataframe(
            ratings.rename(columns={"item_purchased": "Product", "review_rating": "Average rating"}),
            use_container_width=True, hide_index=True,
        )
    with c2:
        st.subheader("Top 5 discount-dependent products")
        discount = filtered.assign(
            discount_flag=filtered["discount_applied"].astype(str).eq("Yes")
        ).groupby("item_purchased", as_index=False).agg(
            discount_rate=("discount_flag", "mean"),
            purchases=("customer_id", "count"),
        )
        discount["discount_rate"] *= 100
        discount = discount.sort_values("discount_rate", ascending=False).head(5)
        st.dataframe(
            discount.rename(columns={
                "item_purchased": "Product",
                "discount_rate": "Discount rate (%)",
                "purchases": "Records",
            }).round(2),
            use_container_width=True, hide_index=True,
        )

    st.subheader("Most purchased products by category")
    top_products = (
        filtered.groupby(["category", "item_purchased"], as_index=False)
        .size().rename(columns={"size": "orders"})
    )
    top_products["rank"] = top_products.groupby("category")["orders"].rank(
        method="first", ascending=False
    )
    top_products = top_products[top_products["rank"] <= 3].sort_values(
        ["category", "rank"]
    )
    st.dataframe(
        top_products.rename(columns={
            "category": "Category", "item_purchased": "Product",
            "orders": "Orders", "rank": "Rank",
        }),
        use_container_width=True, hide_index=True,
    )

with tab2:
    st.subheader("Customer segmentation")
    segments = filtered.copy()
    segments["customer_segment"] = "Loyal"
    segments.loc[segments["previous_purchases"].eq(1), "customer_segment"] = "New"
    segments.loc[
        segments["previous_purchases"].between(2, 10), "customer_segment"
    ] = "Returning"
    segment_counts = (
        segments["customer_segment"].value_counts()
        .rename_axis("customer_segment").reset_index(name="customers")
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.pie(
            segment_counts, names="customer_segment", values="customers",
            hole=0.5,
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.dataframe(
            segment_counts.rename(columns={
                "customer_segment": "Segment", "customers": "Customers"
            }),
            use_container_width=True, hide_index=True,
        )

    st.subheader("High-spending discount users")
    high_discount = filtered[
        filtered["discount_applied"].astype(str).eq("Yes")
        & (filtered["purchase_amount"] > df["purchase_amount"].mean())
    ][["customer_id", "purchase_amount", "category", "item_purchased"]]
    st.write(
        f"{len(high_discount):,} filtered records used a discount and spent "
        f"above the full-dataset average of {money(df['purchase_amount'].mean())}."
    )
    st.dataframe(high_discount.head(100), use_container_width=True, hide_index=True)
    if len(high_discount) > 100:
        st.caption("Showing the first 100 matching records.")

with tab3:
    st.subheader("Subscriber vs non-subscriber comparison")
    sub_summary = (
        filtered.groupby("subscription_status", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            average_spend=("purchase_amount", "mean"),
            total_revenue=("purchase_amount", "sum"),
        )
    )
    sub_summary["average_spend"] = sub_summary["average_spend"].round(2)
    st.dataframe(
        sub_summary.rename(columns={
            "subscription_status": "Subscription",
            "customers": "Records",
            "average_spend": "Average spend (USD)",
            "total_revenue": "Total revenue (USD)",
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Repeat buyers and subscription status")
    repeat_buyers = filtered[filtered["previous_purchases"] > 5]
    if not repeat_buyers.empty:
        repeat_summary = (
            repeat_buyers["subscription_status"].value_counts()
            .rename_axis("subscription_status").reset_index(name="repeat_buyers")
        )
        st.dataframe(
            repeat_summary.rename(columns={
                "subscription_status": "Subscription",
                "repeat_buyers": "Repeat buyer records",
            }),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("No repeat buyers match the current filters.")

st.divider()

# -----------------------------
# Data preview and download
# -----------------------------
st.header("Explore and download data")
with st.expander("Show filtered dataset"):
    st.dataframe(filtered, use_container_width=True, hide_index=True)

csv_export = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download filtered data as CSV",
    data=csv_export,
    file_name="customer_shopping_behavior_filtered.csv",
    mime="text/csv",
)

st.caption(
    "Notes: The dataset is a cross-sectional set of 3,900 purchase records. "
    "It has no transaction date, so it cannot support month-over-month or "
    "year-over-year trend analysis. Findings are descriptive and do not prove causation."
)
