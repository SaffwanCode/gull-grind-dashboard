"""Run python forecast.py from the repository root."""
import numpy as np
import pandas as pd


def load(name):
    return pd.read_csv(f"data/gull_grind_{name}.csv", parse_dates=["date"])


def forecast(history, calendar, summer_change=0):
    """Predict each calendar row using weather from training years only."""
    h = history.copy()
    f = calendar.copy()
    regional = h.groupby("date").agg(temp=("temp_high_c", "mean"),
                                     rainfall=("precip_mm", "mean"))
    regional["temp"] = regional.temp.interpolate()
    regional["wet"] = (regional.rainfall > 0).astype(float)
    typical = regional.groupby(regional.index.strftime("%m-%d")).mean()
    for col in ["temp", "wet"]:
        h[col] = h.date.map(regional[col])
        f[col] = f.date.dt.strftime("%m-%d").map(typical[col])
    f.loc[f.date.dt.month.between(6, 8), "temp"] += summer_change
    last_year = h.date.dt.year.max()
    f["forecast_total_sales"] = 0.0
    fit = {}
    for store in f.store_id.unique():
        train = h[(h.store_id == store) & (h.open == 1) & (h.total_sales > 0)]
        mask = (f.store_id == store) & (f.open == 1)
        # Combine predictors so calendar categories have matching columns.
        columns = ["date", "promo", "temp", "wet", "holiday", "event", "brock_session"]
        data = pd.concat([train[columns], f.loc[mask, columns]], ignore_index=True)
        date = data.date
        categories = pd.DataFrame({
            "weekday": date.dt.dayofweek,
            "year": date.dt.year.clip(upper=last_year),
            "holiday": data.holiday.fillna("Regular Day"),
            "event": data.event.fillna("No Event")
        })
        # Smooth seasons alone worked better for the campus and newest shop.
        if store in ("S01", "S02", "S03"):
            categories["month"] = date.dt.month
        if store == "S04":
            categories["session"] = data.brock_session
        x = pd.get_dummies(categories.astype(str), dtype=float)
        x["constant"] = 1.0
        x["promotion"] = data.promo
        x["wet"] = data.wet
        x["temperature"] = data.temp / 10
        x["warm"] = (data.temp - 15).clip(lower=0) / 10
        # Smooth seasonal terms help cover months with little history.
        angle = 2 * np.pi * date.dt.dayofyear / 365.25
        x["spring"] = np.sin(angle)
        x["summer"] = np.cos(angle)
        intercept = x.columns.get_loc("constant")
        x = x.to_numpy(dtype=float)
        y = train.total_sales.to_numpy()
        a = x[:len(y)]
        # Ridge regression stabilizes estimates for rare calendar events.
        penalty = np.eye(a.shape[1])
        penalty[intercept, intercept] = 0
        beta = np.linalg.solve(a.T @ a + penalty, a.T @ np.log(y))
        fitted = np.exp(a @ beta)
        fit[store] = 1 - ((y - fitted)**2).sum() / ((y - y.mean())**2).sum()
        f.loc[mask, "forecast_total_sales"] = np.exp(x[len(y):] @ beta)

    # Keep the latest year's level fixed and apply the known price rise once.
    f.loc[f.date >= "2026-04-01", "forecast_total_sales"] *= 1.03
    f["forecast_total_sales"] = f.forecast_total_sales.round(2)
    return f[["date", "store_id", "forecast_total_sales"]], fit


def validate(history):
    actual = history[history.date.dt.year == 2025].copy()
    predicted, _ = forecast(history[history.date.dt.year < 2025], actual)
    actual["estimate"] = predicted.forecast_total_sales
    actual["missing"] = actual.total_sales.isna()
    weekly = actual.groupby(["store_id", pd.Grouper(key="date", freq="W-SUN")])[
        ["total_sales", "estimate", "missing"]].sum()
    valid = weekly[(weekly.total_sales > 0) & (weekly.missing == 0)]
    errors = 100 * (valid.estimate / valid.total_sales - 1).abs()
    print("2025 weekly error by store (%)", errors.groupby(level=0).mean().round(2))
    print("Mean weekly error (%)", round(errors.mean(), 2), "weeks", len(errors))


if __name__ == "__main__":
    history = load("daily_sales")
    calendar = load("calendar_2026")
    validate(history)
    result, scores = forecast(history, calendar)
    assert len(result) == 1825 and not result.duplicated(["date", "store_id"]).any()
    assert not result.isna().any().any()
    assert np.isfinite(result.forecast_total_sales).all()
    assert (result.forecast_total_sales.eq(0) == calendar.open.eq(0)).all()
    result.to_csv("forecast_2026.csv", index=False, float_format="%.2f")
    print("Historical R²", pd.Series(scores).round(3))
    print("2026 total", round(result.forecast_total_sales.sum(), 2))
