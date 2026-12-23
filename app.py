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

   

elif page == "Sales Trends":

    st.subheader("Performance Over Time")

    # Time aggregation selection
    frequency = st.radio(
        "Time Interval",
        ["Daily", "Weekly", "Monthly"],
        index=2,
        horizontal=True
    )

    frequency_map = {
        "Daily": "D",
        "Weekly": "W-SUN",
        "Monthly": "MS"
    }

    if filtered_sales.empty:
        st.info("No records are available for this selection.")
        st.stop()

    # Aggregate selected measure by store and time
    trend_data = (
        filtered_sales
        .groupby([
            "store_name",
            pd.Grouper(
                key="date",
                freq=frequency_map[frequency]
            )
        ])[measure]
        .sum(min_count=1)
        .reset_index()
        .sort_values("date")
    )

    # Determine measurement units
    unit = "Customers" if measure == "customers" else "CAD"

    # Interactive line chart
    fig = px.line(
        trend_data,
        x="date",
        y=measure,
        color="store_name",
        markers=frequency == "Monthly",
        title=f"{frequency} {selected_measure} by Store",
        labels={
            "date": (
                "Week Ending (Sunday)"
                if frequency == "Weekly"
                else "Date"
            ),
            measure: f"{selected_measure} ({unit})",
            "store_name": "Store Location"
        },
        color_discrete_sequence=[
            "#2A9D8F",
            "#E9C46A",
            "#E76F51",
            "#6495ED",
            "#BB86FC"
        ]
    )

    fig.update_layout(
        height=500,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        margin=dict(t=130)
    )

    fig.update_traces(
        line=dict(width=2.5)
    )

    if measure != "customers":
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    else:
        fig.update_yaxes(tickformat=",.0f")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        f"Each line represents a store. Higher points indicate "
        f"greater {selected_measure.lower()} during that period."
    )

    if filtered_sales[measure].isna().any():
        st.caption(
            "Totals exclude missing observations and may "
            "understate performance in affected periods."
        )

    if frequency == "Weekly":
        st.caption(
            "Weeks run from Monday to Sunday. Boundary weeks "
            "may contain fewer than seven selected days."
        )

    st.divider()

    # Detailed performance table
    st.subheader("Performance Data")

    trend_table = trend_data.pivot(
        index="date",
        columns="store_name",
        values=measure
    )

    trend_table["All Selected Stores"] = (
        trend_table.sum(axis=1, min_count=1)
    )

    if frequency == "Monthly":
        trend_table.index = trend_table.index.strftime("%b %Y")
    else:
        trend_table.index = trend_table.index.strftime("%d %b %Y")

    trend_table.index.name = (
        "Week Ending" if frequency == "Weekly" else "Period"
    )

    trend_table.columns.name = None

    number_format = (
        "{:,.0f}" if measure == "customers" else "${:,.2f}"
    )

    st.dataframe(
        trend_table.style.format(
            number_format,
            na_rep="N/A"
        ),
        use_container_width=True
    )

    # Allow the analyst to download the results
    st.download_button(
        label="Download Performance Data",
        data=trend_table.to_csv().encode("utf-8"),
        file_name=f"{frequency}_{measure}.csv",
        mime="text/csv"
    )

    
# PAGE 3 - BUSINESS PATTERNS


elif page == "Business Patterns":

    st.subheader("Seasonal and Calendar Patterns")

    st.caption(
        "Explore average daily performance across different "
        "business periods using open store-days only."
    )

    pattern_options = {
        "Day of Week": "day_name",
        "Month": "month_name",
        "Holiday": "holiday",
        "Festival": "event",
        "Brock Session": "brock_session"
    }

    selected_pattern = st.radio(
        "Compare Performance By",
        options=list(pattern_options.keys()),
        horizontal=True
    )

    pattern = pattern_options[selected_pattern]

    # Exclude missing measurements
    pattern_data = filtered_open.dropna(
        subset=[measure]
    ).copy()

    if pattern_data.empty:
        st.info("No open-day data available for this selection.")
        st.stop()

    # Improve academic calendar labels
    pattern_data["brock_session"] = (
        pattern_data["brock_session"]
        .str.replace("_", " ")
        .str.title()
    )

    # Calculate average performance and sample size
    pattern_summary = (
        pattern_data.groupby(pattern)[measure]
        .agg(["mean", "count"])
        .reset_index()
    )

    pattern_summary.columns = [
        "Category",
        "Average",
        "Open Store-Days"
    ]

    # Correct chronological order
    weekday_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    month_order = [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December"
    ]

    if selected_pattern == "Day of Week":
        category_order = weekday_order

    elif selected_pattern == "Month":
        category_order = month_order

    else:
        category_order = (
            pattern_summary
            .sort_values("Average", ascending=False)
            ["Category"].tolist()
        )

    pattern_summary["Category"] = pd.Categorical(
        pattern_summary["Category"],
        categories=category_order,
        ordered=True
    )

    pattern_summary = pattern_summary.sort_values("Category")

    # Identify strongest and weakest categories
    highest = pattern_summary.loc[
        pattern_summary["Average"].idxmax()
    ]

    lowest = pattern_summary.loc[
        pattern_summary["Average"].idxmin()
    ]

    overall_average = pattern_data[measure].mean()

    prefix = "" if measure == "customers" else "$"
    unit = "Customers" if measure == "customers" else "CAD"

    # Summary cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Average per Open Store-Day",
            format_metric(overall_average, prefix, 2),
            border=True
        )

    with col2:
        st.metric(
            f"Highest — {highest['Category']}",
            format_metric(highest["Average"], prefix, 2),
            border=True
        )

    with col3:
        st.metric(
            f"Lowest — {lowest['Category']}",
            format_metric(lowest["Average"], prefix, 2),
            border=True
        )

    st.divider()

    # Interactive bar chart
    fig = px.bar(
        pattern_summary,
        x="Category",
        y="Average",
        title=f"Average {selected_measure} by {selected_pattern}",
        labels={
            "Category": selected_pattern,
            "Average": f"Average {selected_measure} per Open Store-Day ({unit})"
        },
        hover_data=["Open Store-Days"],
        color_discrete_sequence=["#2A9D8F"],
        text_auto=",.1f"
    )

    # Overall average reference line
    fig.add_hline(
        y=overall_average,
        line_dash="dash",
        line_color="#E9C46A",
        annotation_text="Overall Average",
        annotation_position="top right"
    )

    fig.update_layout(
        height=500,
        showlegend=False,
        margin=dict(t=70, b=100)
    )

    fig.update_yaxes(
        tickprefix=prefix,
        tickformat=",.0f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Higher bars indicate stronger average performance "
        "per open store-day. The dashed line represents "
        "the overall average."
    )

    st.divider()

    # Automatically generated business insight
    st.subheader("Key Finding")

    if overall_average > 0:

        difference = (
            (highest["Average"] - overall_average)
            / overall_average
        ) * 100

        st.info(
            f"{highest['Category']} recorded the highest "
            f"average {selected_measure.lower()} at "
            f"{prefix}{highest['Average']:,.2f} per open "
            f"store-day, {difference:.1f}% above the "
            f"overall average."
        )

    # Detailed breakdown
    st.subheader("Pattern Breakdown")

    display_table = pattern_summary.rename(
        columns={
            "Category": selected_pattern,
            "Average": f"Average {selected_measure}"
        }
    )

    st.dataframe(
        display_table.style.format({
            f"Average {selected_measure}": prefix + "{:,.2f}",
            "Open Store-Days": "{:,.0f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Categories with fewer open store-days may be less "
        "representative. Differences may also reflect the "
        "mix of stores operating during each period."
    )

# PAGE 4 - WEATHER ANALYSIS


elif page == "Weather Analysis":

    st.subheader("Weather and Business Performance")

    weather_data = filtered_open.dropna(
        subset=[measure, "temp_high_c"]
    ).copy()

    if weather_data.empty:
        st.info("No weather data available for this selection.")
        st.stop()

    # Interactive temperature filter
    temperature_range = st.slider(
        "Daily High Temperature (°C)",
        min_value=-40,
        max_value=50,
        value=(-40, 50),
        step=1
    )

    weather_data = weather_data[
        weather_data["temp_high_c"].between(
            temperature_range[0],
            temperature_range[1]
        )
    ].copy()

    if weather_data.empty:
        st.warning("No observations within this temperature range.")
        st.stop()

    prefix = "" if measure == "customers" else "$"
    unit = "Customers" if measure == "customers" else "CAD"

    # Classify weather conditions
    weather_data["Condition"] = np.select(
        [
            weather_data["weather"] == "rain",
            weather_data["precip_mm"] == 0
        ],
        ["Rainy", "Dry"],
        default="Other"
    )

    rainy = weather_data[
        weather_data["Condition"] == "Rainy"
    ]

    dry = weather_data[
        weather_data["Condition"] == "Dry"
    ]

    # Weather summary cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Average High Temperature",
            f"{weather_data['temp_high_c'].mean():.1f} °C",
            border=True
        )

    with col2:
        st.metric(
            f"Rainy Days — Avg. {selected_measure}",
            format_metric(rainy[measure].mean(), prefix, 2),
            border=True
        )

    with col3:
        st.metric(
            f"Dry Days — Avg. {selected_measure}",
            format_metric(dry[measure].mean(), prefix, 2),
            border=True
        )

    st.divider()

    # Temperature scatter plot
    st.subheader("Temperature Sensitivity")

    fig = px.scatter(
        weather_data,
        x="temp_high_c",
        y=measure,
        color="store_name",
        opacity=0.5,
        hover_data=["date"],
        title=f"Temperature vs. {selected_measure}",
        labels={
            "temp_high_c": "Daily High Temperature (°C)",
            measure: f"{selected_measure} ({unit})",
            "store_name": "Store Location",
            "date": "Date"
        },
        color_discrete_sequence=[
            "#2A9D8F",
            "#E9C46A",
            "#E76F51",
            "#6495ED",
            "#BB86FC"
        ]
    )

    fig.update_layout(
        height=500,
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    fig.update_yaxes(
        tickprefix=prefix,
        tickformat=",.0f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Each point represents one open store-day. "
        "An upward pattern indicates that higher temperatures "
        "are associated with higher performance."
    )

    st.divider()

    # Rainy versus dry comparison
    st.subheader("Rainy vs. Dry Days")

    comparison_data = weather_data[
        weather_data["Condition"].isin(["Rainy", "Dry"])
    ]

    if not comparison_data.empty:

        rain_summary = (
            comparison_data
            .groupby(["store_name", "Condition"])[measure]
            .agg(["mean", "count"])
            .reset_index()
        )

        rain_summary.columns = [
            "Store",
            "Condition",
            "Average",
            "Open Store-Days"
        ]

        fig = px.bar(
            rain_summary,
            x="Store",
            y="Average",
            color="Condition",
            barmode="group",
            text_auto=",.1f",
            hover_data=["Open Store-Days"],
            title=f"Average {selected_measure} by Weather Condition",
            labels={
                "Store": "Store Location",
                "Average": f"Average Daily {selected_measure} ({unit})"
            },
            color_discrete_map={
                "Rainy": "#6495ED",
                "Dry": "#E9C46A"
            }
        )

        fig.update_layout(height=450)

        fig.update_yaxes(
            tickprefix=prefix,
            tickformat=",.0f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Compare average open-day performance during rain "
            "with days without precipitation. Snowy days are "
            "excluded from this comparison."
        )

    else:
        st.info("No rainy or dry days available.")

    st.divider()

    # Calculate temperature correlations
    st.subheader("Temperature Correlation by Store")

    correlation_rows = []

    for store in selected_stores:

        store_weather = weather_data[
            weather_data["store_name"] == store
        ]

        if (
            len(store_weather) >= 2
            and store_weather["temp_high_c"].nunique() > 1
            and store_weather[measure].nunique() > 1
        ):
            correlation = store_weather["temp_high_c"].corr(
                store_weather[measure]
            )
        else:
            correlation = np.nan

        if pd.isna(correlation):
            relationship = "Insufficient variation or data"
        elif correlation >= 0.7:
            relationship = "Strong positive"
        elif correlation >= 0.3:
            relationship = "Moderate positive"
        elif correlation <= -0.7:
            relationship = "Strong negative"
        elif correlation <= -0.3:
            relationship = "Moderate negative"
        else:
            relationship = "Weak linear relationship"

        correlation_rows.append({
            "Store": store,
            "Correlation": correlation,
            "Relationship": relationship,
            "Open Store-Days": len(store_weather)
        })

    correlation_table = pd.DataFrame(correlation_rows)

    st.dataframe(
        correlation_table.style.format(
            {"Correlation": "{:.3f}"},
            na_rep="N/A"
        ),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Correlation ranges from -1 to +1. Positive values "
        "indicate that performance tends to increase with "
        "temperature. Correlation does not establish causation."
    )
    # ----------------------------------------
# PAGE 5 - OPERATIONAL EFFICIENCY
# ----------------------------------------

elif page == "Operational Efficiency":

    st.subheader("Customer Value and Staff Productivity")

    efficiency_data = filtered_open.dropna(
        subset=["total_sales", "customers", "staff_hours"]
    ).copy()

    if efficiency_data.empty:
        st.info("No efficiency data available for this selection.")
        st.stop()

    # Calculate overall efficiency
    metrics = calculate_kpis(efficiency_data)

    total_hours = efficiency_data["staff_hours"].sum()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Sales per Customer",
            format_metric(metrics[2], "$", 2),
            border=True
        )

    with col2:
        st.metric(
            "Customers per Staff Hour",
            format_metric(metrics[3], "", 2),
            border=True
        )

    with col3:
        st.metric(
            "Staff Hours Recorded",
            f"{total_hours:,.1f}",
            border=True
        )

    st.caption(
        "Efficiency calculations use open days with complete "
        "sales, customer and staffing records."
    )

    st.divider()

    # Monthly efficiency trends
    st.subheader("Efficiency Over Time")

    efficiency_measure = st.radio(
        "Select Efficiency Metric",
        ["Sales per Customer", "Customers per Staff Hour"],
        horizontal=True
    )

    monthly_efficiency = (
        efficiency_data.groupby([
            "store_name",
            pd.Grouper(key="date", freq="MS")
        ])[["total_sales", "customers", "staff_hours"]]
        .sum()
        .reset_index()
        .sort_values("date")
    )

    monthly_efficiency["Sales per Customer"] = (
        monthly_efficiency["total_sales"]
        / monthly_efficiency["customers"].replace(0, np.nan)
    )

    monthly_efficiency["Customers per Staff Hour"] = (
        monthly_efficiency["customers"]
        / monthly_efficiency["staff_hours"].replace(0, np.nan)
    )

    if efficiency_measure == "Sales per Customer":
        axis_label = "Sales per Customer (CAD)"
        prefix = "$"
    else:
        axis_label = "Customers per Staff Hour"
        prefix = ""

    fig = px.line(
        monthly_efficiency,
        x="date",
        y=efficiency_measure,
        color="store_name",
        markers=True,
        title=f"Monthly {efficiency_measure} by Store",
        labels={
            "date": "Month",
            "store_name": "Store Location",
            efficiency_measure: axis_label
        },
        color_discrete_sequence=[
            "#2A9D8F",
            "#E9C46A",
            "#E76F51",
            "#6495ED",
            "#BB86FC"
        ]
    )

    fig.update_layout(
        height=450,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=-0.25
        )
    )

    fig.update_yaxes(
        tickprefix=prefix,
        tickformat=",.2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Higher values indicate greater revenue per customer "
        "or more customers served per paid staff hour, "
        "depending on the selected metric."
    )

    st.divider()

    # Promotion analysis
    st.subheader("Promotion Effectiveness")

    st.caption(
        "Compare promotion days with ordinary days at the "
        "same store and on the same weekday."
    )

    promo_data = filtered_open.dropna(
        subset=[measure]
    ).copy()

    promo_data["Day Type"] = promo_data["promo"].map({
        0: "Regular Day",
        1: "Promotion Day"
    })

    # Select one store for a fairer comparison
    promo_store = st.selectbox(
        "Store for Promotion Analysis",
        selected_stores
    )

    promo_data = promo_data[
        promo_data["store_name"] == promo_store
    ].copy()

    weekday_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    promo_summary = (
        promo_data.groupby(["day_name", "Day Type"])[measure]
        .agg(["mean", "count"])
        .reset_index()
    )

    promo_summary.columns = [
        "Weekday",
        "Day Type",
        "Average",
        "Open Store-Days"
    ]

    # Keep weekdays with both types of observations
    valid_days = (
        promo_summary.groupby("Weekday")["Day Type"]
        .nunique()
    )

    valid_days = valid_days[valid_days == 2].index

    promo_summary = promo_summary[
        promo_summary["Weekday"].isin(valid_days)
    ].copy()

    if promo_summary.empty:

        st.info(
            "No matching promotion and regular days are "
            "available. Try selecting a longer date range "
            "or another store."
        )

    else:

        prefix = "" if measure == "customers" else "$"
        unit = "Customers" if measure == "customers" else "CAD"

        # Promotion comparison chart
        fig = px.bar(
            promo_summary,
            x="Weekday",
            y="Average",
            color="Day Type",
            barmode="group",
            text_auto=",.1f",
            hover_data=["Open Store-Days"],
            category_orders={
                "Weekday": weekday_order
            },
            color_discrete_map={
                "Regular Day": "#2A9D8F",
                "Promotion Day": "#E9C46A"
            },
            title=f"Average {selected_measure} by Promotion Status",
            labels={
                "Average": f"Average Daily {selected_measure} ({unit})",
                "Weekday": "Day of Week"
            }
        )

        fig.update_layout(height=450)

        fig.update_yaxes(
            tickprefix=prefix,
            tickformat=",.0f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Compare the two bars within each weekday to "
            "see whether promotion days recorded higher "
            "or lower average performance."
        )

        st.divider()

        # Calculate percentage differences
        st.subheader("Promotion Performance Breakdown")

        comparison = promo_summary.pivot(
            index="Weekday",
            columns="Day Type",
            values="Average"
        )

        comparison["Difference (%)"] = (
            (
                comparison["Promotion Day"]
                - comparison["Regular Day"]
            )
            / comparison["Regular Day"].replace(0, np.nan)
        ) * 100

        # Include observation counts
        counts = promo_summary.pivot(
            index="Weekday",
            columns="Day Type",
            values="Open Store-Days"
        )

        comparison["Regular Days"] = counts["Regular Day"]
        comparison["Promotion Days"] = counts["Promotion Day"]

        comparison = comparison.reindex(
            [day for day in weekday_order
             if day in comparison.index]
        )

        comparison.columns.name = None

        st.dataframe(
            comparison.style.format({
                "Regular Day": prefix + "{:,.2f}",
                "Promotion Day": prefix + "{:,.2f}",
                "Difference (%)": "{:+.2f}%",
                "Regular Days": "{:,.0f}",
                "Promotion Days": "{:,.0f}"
            }, na_rep="N/A"),
            use_container_width=True
        )

        st.caption(
            "Positive percentages indicate higher average "
            "performance on promotion days. Small sample sizes, "
            "weather and seasonal differences may influence "
            "results. These comparisons do not establish "
            "causation or profitability."
        )