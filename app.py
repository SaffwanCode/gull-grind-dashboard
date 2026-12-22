import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm

# Dashboard configuration
st.set_page_config(
    page_title="Gull & Grind | Sales Analytics",
    page_icon="☕",
    layout="wide"
)

# Load datasets
@st.cache_data
def load_data():
    sales = pd.read_csv(
        "data/gull_grind_daily_sales.csv",
        parse_dates=["date"]
    )

    stores = pd.read_csv(
        "data/gull_grind_stores.csv",
        parse_dates=["opened"]
    )

    calendar = pd.read_csv(
        "data/gull_grind_calendar_2026.csv",
        parse_dates=["date"]
    )

    return sales, stores, calendar


sales, stores, calendar = load_data()


# DATA CLEANING AND PREPARATION
# Record original data quality information
closed_days = (sales["open"] == 0).sum()
missing_temp = sales["temp_high_c"].isna().sum()
missing_sales = sales["total_sales"].isna().sum()
missing_customers = sales["customers"].isna().sum()

# Replace blank holiday and event labels
sales["holiday"] = sales["holiday"].fillna("Regular Day")
sales["event"] = sales["event"].fillna("No Event")

calendar["holiday"] = calendar["holiday"].fillna("Regular Day")
calendar["event"] = calendar["event"].fillna("No Event")

# Estimate missing temperatures using regional daily temperatures
daily_temp = (
    sales.groupby("date")["temp_high_c"]
    .mean()
    .sort_index()
    .interpolate()
)

sales["temp_high_c"] = sales["temp_high_c"].fillna(
    sales["date"].map(daily_temp)
)

# Create additional date columns
sales["year"] = sales["date"].dt.year
sales["month"] = sales["date"].dt.month
sales["month_name"] = sales["date"].dt.month_name()
sales["day_name"] = sales["date"].dt.day_name()
sales["day_number"] = sales["date"].dt.dayofweek

# Separate open days for average calculations
open_sales = sales[sales["open"] == 1].copy()

# Calculate operational efficiency
open_sales["sales_per_customer"] = (
    open_sales["total_sales"]
    / open_sales["customers"].replace(0, np.nan)
)

open_sales["customers_per_staff_hour"] = (
    open_sales["customers"]
    / open_sales["staff_hours"].replace(0, np.nan)
)
# ----------------------------------------
# SIDEBAR AND NAVIGATION
# ----------------------------------------

st.sidebar.title("☕ Gull & Grind")
st.sidebar.caption("Business Intelligence Dashboard")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Sales Trends",
        "Business Patterns",
        "Weather Analysis",
        "Operational Efficiency",
        "2026 Forecast",
        "About the Data"
    ]
)

st.sidebar.divider()

st.sidebar.header("Filters")

# Store selection
store_options = sorted(stores["store_name"].unique())

selected_stores = st.sidebar.multiselect(
    "Store Locations",
    options=store_options,
    default=store_options
)

# Date range selection
date_range = st.sidebar.date_input(
    "Historical Date Range",
    value=(
        pd.Timestamp("2025-01-01").date(),
        pd.Timestamp("2025-12-31").date()
    ),
    min_value=sales["date"].min().date(),
    max_value=sales["date"].max().date()
)

# Performance measure selection
measure_options = {
    "Total Sales": "total_sales",
    "Customers": "customers",
    "Coffee Sales": "coffee_sales",
    "Ice Cream Sales": "ice_cream_sales",
    "Food Sales": "food_sales"
}

selected_measure = st.sidebar.selectbox(
    "Performance Measure",
    options=list(measure_options.keys())
)

measure = measure_options[selected_measure]

st.sidebar.divider()

st.sidebar.caption("Historical Data: 2022–2025")
st.sidebar.caption("Forecast Period: 2026")
st.sidebar.caption("All monetary values in CAD")


# FILTER VALIDATION


if not selected_stores:
    st.warning("Please select at least one store.")
    st.stop()

if len(date_range) != 2:
    st.info("Please select both a start date and an end date.")
    st.stop()

start_date = pd.Timestamp(date_range[0])
end_date = pd.Timestamp(date_range[1])

# APPLY FILTERS

filtered_sales = sales[
    (sales["store_name"].isin(selected_stores)) &
    (sales["date"].between(start_date, end_date))
].copy()

filtered_open = open_sales[
    (open_sales["store_name"].isin(selected_stores)) &
    (open_sales["date"].between(start_date, end_date))
].copy()

filtered_stores = stores[
    stores["store_name"].isin(selected_stores)
].copy()

# DASHBOARD HEADER


st.title(page)

st.caption(
    f"Gull & Grind Café & Creamery  |  "
    f"{start_date.strftime('%b %d, %Y')} – "
    f"{end_date.strftime('%b %d, %Y')}  |  "
    f"{len(selected_stores)} Locations"
)

st.divider()


# KPI CALCULATION FUNCTIONS

def calculate_kpis(data):

    total_sales = data["total_sales"].sum(min_count=1)
    total_customers = data["customers"].sum(min_count=1)

    # Use matching observations for each ratio
    customer_data = data.dropna(
        subset=["total_sales", "customers"]
    )

    staff_data = data.dropna(
        subset=["customers", "staff_hours"]
    )

    customers = customer_data["customers"].sum()
    hours = staff_data["staff_hours"].sum()

    sales_per_customer = (
        customer_data["total_sales"].sum() / customers
        if customers > 0 else np.nan
    )

    customers_per_hour = (
        staff_data["customers"].sum() / hours
        if hours > 0 else np.nan
    )

    return (
        total_sales,
        total_customers,
        sales_per_customer,
        customers_per_hour
    )


def percentage_change(current, previous):

    if pd.isna(current) or pd.isna(previous) or previous == 0:
        return None

    change = ((current - previous) / previous) * 100

    return f"{change:+.1f}%"


def format_metric(value, prefix="", decimals=0):

    if pd.isna(value):
        return "N/A"

    return f"{prefix}{value:,.{decimals}f}"

# PAGE 1 - EXECUTIVE OVERVIEW

if page == "Executive Overview":

    # Calculate previous year's date range
    previous_start = start_date - pd.DateOffset(years=1)
    previous_end = end_date - pd.DateOffset(years=1)

    previous_sales = sales[
        (sales["store_name"].isin(selected_stores)) &
        (sales["date"].between(previous_start, previous_end))
    ].copy()

    # Calculate current and previous performance
    current = calculate_kpis(filtered_sales)
    previous = calculate_kpis(previous_sales)

    # Avoid comparing against incomplete historical periods
    if previous_start < sales["date"].min():
        previous = (np.nan,) * 4

    st.subheader("Business Performance")

    st.caption(
        "Percentage changes compare the selected period "
        "with the same period one year earlier."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Sales",
            value=format_metric(current[0], "$"),
            delta=percentage_change(current[0], previous[0]),
            border=True
        )

    with col2:
        st.metric(
            label="Total Customers",
            value=format_metric(current[1]),
            delta=percentage_change(current[1], previous[1]),
            border=True
        )

    with col3:
        st.metric(
            label="Sales per Customer",
            value=format_metric(current[2], "$", 2),
            delta=percentage_change(current[2], previous[2]),
            border=True
        )

    with col4:
        st.metric(
            label="Customers per Staff Hour",
            value=format_metric(current[3], "", 2),
            delta=percentage_change(current[3], previous[3]),
            border=True
        )

    if filtered_sales.empty:
        st.info("No records are available for this selection.")

    if filtered_sales["total_sales"].isna().any():
        st.caption(
            "Sales totals exclude days with missing sales records."
        )

    if (filtered_stores["opened"] > previous_start).any():
        st.caption(
            "Some stores opened during or after the comparison "
            "period, which may affect year-over-year growth."
        )

    st.divider()

        # Store performance and geographical map
    left, right = st.columns([1.2, 1])

    with left:

        st.subheader("Store Performance")

        store_summary = (
            filtered_sales.groupby("store_name")[measure]
            .sum(min_count=1)
            .reset_index()
            .dropna(subset=[measure])
            .sort_values(measure)
        )

        unit = "Customers" if measure == "customers" else "CAD"

        if not store_summary.empty:

            fig = px.bar(
                store_summary,
                x=measure,
                y="store_name",
                orientation="h",
                title=f"{selected_measure} by Store",
                labels={
                    "store_name": "Store Location",
                    measure: f"{selected_measure} ({unit})"
                },
                color_discrete_sequence=["#2A9D8F"],
                text_auto=",.0f"
            )

            fig.update_layout(
                height=420,
                showlegend=False,
                margin=dict(l=10, r=30, t=60, b=20)
            )

            fig.update_traces(
                textposition="auto"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                f"Longer bars indicate higher "
                f"{selected_measure.lower()} during the selected period."
            )

        else:
            st.info("No performance data available.")

    with right:

        st.subheader("Store Locations")

        st.map(
            filtered_stores,
            latitude="latitude",
            longitude="longitude",
            size=180,
            color="#2A9D8F",
            height=420
        )

        st.caption(
            "Each marker represents a selected Gull & Grind "
            "location in the Niagara region."
        )

    st.divider()

        # Detailed store performance table
    st.subheader("Store Performance Breakdown")

    performance_rows = []

    for store in selected_stores:

        store_data = filtered_sales[
            filtered_sales["store_name"] == store
        ]

        prior_data = previous_sales[
            previous_sales["store_name"] == store
        ]

        metrics = calculate_kpis(store_data)
        prior_metrics = calculate_kpis(prior_data)

        growth = (
            percentage_change(metrics[0], prior_metrics[0])
            if previous_start >= sales["date"].min()
            else None
        )

        performance_rows.append({
            "Store": store,
            "Total Sales (CAD)": metrics[0],
            "Customers": metrics[1],
            "Sales per Customer (CAD)": metrics[2],
            "Customers per Staff Hour": metrics[3],
            "Sales Growth": growth or "N/A"
        })

    performance_table = pd.DataFrame(performance_rows)

    performance_table = performance_table.sort_values(
        "Total Sales (CAD)",
        ascending=False
    )

    st.dataframe(
        performance_table.style.format({
            "Total Sales (CAD)": "${:,.2f}",
            "Customers": "{:,.0f}",
            "Sales per Customer (CAD)": "${:,.2f}",
            "Customers per Staff Hour": "{:.2f}"
        }, na_rep="N/A"),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Compare sales, customer traffic and operating efficiency "
        "across the selected locations."
    )
    