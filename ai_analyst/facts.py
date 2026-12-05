"""Facts about the mobile app, computed with pandas.

These facts are the only material the LLM sees when it suggests hypotheses or
writes a summary. Every fact has an id (F1, F2, ...), a short statement and the
raw numbers, so any number in the model's answer can be traced back.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import USER_ATTRIBUTES


@dataclass
class Fact:
    id: str
    topic: str
    statement: str
    data: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"id": self.id, "topic": self.topic, "statement": self.statement, "data": self.data}


def _pct(part: float, whole: float) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def _money(value: float) -> float:
    return round(float(value), 2)


def data_window(tables: dict[str, pd.DataFrame]) -> dict:
    stamps = tables["sessions"]["session_start_dt"]
    start, last = stamps.min(), stamps.max()
    partial = last.hour < 23
    last_full_day = last.normalize() - pd.Timedelta(days=1) if partial else last.normalize()
    return {"start": start.normalize(), "end": last, "last_full_day": last_full_day, "last_day_partial": partial}


def daily_metrics(tables: dict[str, pd.DataFrame], users: pd.DataFrame) -> pd.DataFrame:
    window = data_window(tables)
    sessions, payments = tables["sessions"], tables["payments"]
    s_day = sessions["session_start_dt"].dt.normalize()
    p_day = payments["pay_dt"].dt.normalize()
    daily = pd.DataFrame({
        "new_users": users.groupby(users["reg_dt"].dt.normalize()).size(),
        "active_users": sessions.groupby(s_day)["user_id"].nunique(),
        "sessions": sessions.groupby(s_day).size(),
        "revenue": payments.groupby(p_day)["amount_usd"].sum(),
        "payers": payments.groupby(p_day)["user_id"].nunique(),
    })
    days = pd.date_range(window["start"], window["end"].normalize(), freq="D")
    daily = daily.reindex(days).fillna(0)
    daily.index.name = "date"
    return daily


def largest_shift(series: pd.Series, window: int = 7) -> dict:
    """Day where the average of the next `window` days differs most from the previous `window` days."""
    best = None
    for i in range(window, len(series) - window + 1):
        before = series.iloc[i - window:i].mean()
        after = series.iloc[i:i + window].mean()
        if before > 0:
            ratio = after / before
            score = max(ratio, 1 / ratio) if ratio > 0 else float("inf")
            if best is None or score > best["score"]:
                best = {"date": series.index[i], "before": before, "after": after, "ratio": ratio, "score": score}
    return best or {}


def segment_table(users: pd.DataFrame, column: str, top: int | None = None) -> pd.DataFrame:
    active = users[(users["sessions"] > 0) | (users["payments"] > 0)]
    grouped = active.groupby(column).agg(active_users=("user_id", "size"),
                                         payers=("payments", lambda x: int((x > 0).sum())),
                                         payments=("payments", "sum"), revenue=("revenue", "sum"),
                                         sessions=("sessions", "sum"), minutes=("session_minutes", "sum"))
    table = pd.DataFrame({
        "active_users": grouped["active_users"].astype(int),
        "share_of_active_pct": (100 * grouped["active_users"] / grouped["active_users"].sum()).round(2),
        "payer_conversion_pct": (100 * grouped["payers"] / grouped["active_users"]).round(2),
        "arpu_usd": (grouped["revenue"] / grouped["active_users"]).round(3),
        "avg_check_usd": (grouped["revenue"] / grouped["payments"].where(grouped["payments"] > 0)).round(2),
        "avg_session_min": (grouped["minutes"] / grouped["sessions"].where(grouped["sessions"] > 0)).round(1),
        "revenue_usd": grouped["revenue"].round(2),
    }).sort_values("active_users", ascending=False)
    if top:
        table = table.head(top)
    return table


def _segment_fact(fid: str, users: pd.DataFrame, column: str, label: str, top: int | None = None) -> Fact:
    table = segment_table(users, column, top)
    big = table[table["active_users"] >= 300]  # ignore tiny segments when naming the extremes
    big = big if len(big) >= 2 else table
    hi = big["payer_conversion_pct"].idxmax()
    lo = big["payer_conversion_pct"].idxmin()
    statement = (f"By {label}: largest segment is {table.index[0]} with {table['share_of_active_pct'].iloc[0]}% of active users. "
                 f"Highest payer conversion: {hi} {big.loc[hi, 'payer_conversion_pct']}%, "
                 f"lowest: {lo} {big.loc[lo, 'payer_conversion_pct']}% (segments with 300+ active users).")
    rows = table.reset_index().rename(columns={column: "segment"}).to_dict("records")
    return Fact(fid, f"segments_{column}", statement, {"segments": rows})


def build_app_facts(tables: dict[str, pd.DataFrame], users: pd.DataFrame) -> list[Fact]:
    window = data_window(tables)
    daily = daily_metrics(tables, users)
    full = daily.loc[:window["last_full_day"]]
    payments, sessions = tables["payments"], tables["sessions"]
    facts: list[Fact] = []

    active = int(sessions["user_id"].nunique())
    payers = int(payments["user_id"].nunique())
    revenue = float(payments["amount_usd"].sum())
    in_window = users["reg_dt"] >= window["start"]
    facts.append(Fact("F1", "overall", (
        f"From {window['start']:%Y-%m-%d} to {window['end']:%Y-%m-%d %H:%M}: {int(in_window.sum()):,} new users, "
        f"{active:,} active users, {payers:,} payers, revenue ${revenue:,.2f} from {len(payments):,} payments. "
        f"Payer conversion {_pct(payers, active)}% of active users, ARPU ${revenue / active:.3f}, "
        f"ARPPU ${revenue / payers:.2f}, average check ${payments['amount_usd'].mean():.2f}."),
        {"new_users": int(in_window.sum()), "active_users": active, "payers": payers, "revenue_usd": _money(revenue),
         "payments": len(payments), "payer_conversion_pct": _pct(payers, active), "arpu_usd": round(revenue / active, 3),
         "arppu_usd": _money(revenue / payers), "avg_check_usd": _money(payments["amount_usd"].mean()),
         "last_day_partial": window["last_day_partial"]}))

    old_users = int((~in_window).sum())
    activities = tables.get("activities")
    splits = tables.get("user_split_groups")
    orphan_sessions = int((~sessions["user_id"].isin(users["user_id"])).sum())
    coverage = [f"{old_users:,} registered users signed up before the data window (oldest {users['reg_dt'].min():%Y-%m-%d})."]
    data = {"users_registered_before_window": old_users, "sessions_without_registration": orphan_sessions}
    if activities is not None:
        coverage.append(f"Table activities covers only {activities['dt'].min():%Y-%m-%d} to {activities['dt'].max():%Y-%m-%d}.")
        data["activities_first"] = str(activities["dt"].min().date())
        data["activities_last"] = str(activities["dt"].max().date())
    if splits is not None:
        coverage.append(f"A/B split assignments start on {splits['dt'].min():%Y-%m-%d %H:%M} "
                        f"({splits['user_id'].nunique():,} users in {splits['group_id'].nunique()} groups).")
        data["split_users"] = int(splits["user_id"].nunique())
    if window["last_day_partial"]:
        coverage.append(f"The last day {window['end']:%Y-%m-%d} is partial: data ends at {window['end']:%H:%M}.")
    facts.append(Fact("F2", "data_coverage", " ".join(coverage), data))

    shift = largest_shift(full["active_users"])
    if shift:
        d = shift["date"]
        before = full.loc[:d - pd.Timedelta(days=1)].tail(7)
        after = full.loc[d:].head(7)
        rows = {}
        for metric in ("active_users", "new_users", "revenue", "payers"):
            b, a = before[metric].mean(), after[metric].mean()
            rows[metric] = {"avg_7d_before": round(b, 1), "avg_7d_after": round(a, 1), "ratio": round(a / b, 2) if b else None}
        facts.append(Fact("F3", "step_change", (
            f"The largest level shift in daily active users starts on {d:%Y-%m-%d}: 7-day average "
            f"{rows['active_users']['avg_7d_before']:,} before versus {rows['active_users']['avg_7d_after']:,} after "
            f"(x{rows['active_users']['ratio']}). Over the same days new users went from {rows['new_users']['avg_7d_before']:,} "
            f"to {rows['new_users']['avg_7d_after']:,} per day (x{rows['new_users']['ratio']}) and revenue from "
            f"${rows['revenue']['avg_7d_before']:,} to ${rows['revenue']['avg_7d_after']:,} per day (x{rows['revenue']['ratio']})."),
            {"date": str(d.date()), **rows}))

    peak_day = full["active_users"].idxmax()
    peak = int(full["active_users"].max())
    last = int(full["active_users"].iloc[-1])
    new_last7 = round(full["new_users"].tail(7).mean(), 1)
    facts.append(Fact("F4", "activity_trend", (
        f"Daily active users peaked at {peak:,} on {peak_day:%Y-%m-%d} and were {last:,} on the last full day "
        f"{full.index[-1]:%Y-%m-%d} ({_pct(last - peak, peak)}% from the peak), while new users in the last 7 full days "
        f"averaged {new_last7:,} per day."),
        {"peak_dau": peak, "peak_date": str(peak_day.date()), "last_full_day_dau": last,
         "change_from_peak_pct": _pct(last - peak, peak), "new_users_last7_avg": new_last7}))

    labels = {"platform": "platform", "country_name": "country (top 8 by active users)",
              "split_group": "A/B split group", "gender": "gender", "age_band": "age band"}
    for i, column in enumerate(USER_ATTRIBUTES, start=5):
        facts.append(_segment_fact(f"F{i}", users, column, labels[column], top=8 if column == "country_name" else None))
    next_id = 5 + len(USER_ATTRIBUTES)

    weekday = full.assign(weekday=full.index.day_name()).groupby("weekday")["active_users"].mean().round(0)
    hours = sessions["session_start_dt"].dt.hour.value_counts(normalize=True).mul(100).round(2).sort_index()
    top_hours, low_hours = hours.nlargest(3), hours.nsmallest(3)
    facts.append(Fact(f"F{next_id}", "time_patterns", (
        f"Average daily active users by weekday range from {int(weekday.min()):,} ({weekday.idxmin()}) to "
        f"{int(weekday.max()):,} ({weekday.idxmax()}). Busiest session start hours: "
        + ", ".join(f"{h}:00 ({v}%)" for h, v in top_hours.items()) + "; quietest: "
        + ", ".join(f"{h}:00 ({v}%)" for h, v in low_hours.items()) + "."),
        {"weekday_avg_dau": {k: int(v) for k, v in weekday.items()},
         "session_share_by_hour_pct": {str(k): float(v) for k, v in hours.items()}}))
    next_id += 1

    if "feature_type_dict" in tables:
        typed = payments.merge(tables["feature_type_dict"], on="feature_type_id", how="left")
        by_type = typed.groupby("feature_type_name")["amount_usd"].agg(["sum", "size", "mean"])
        parts = [f"{name}: ${row['sum']:,.2f} ({_pct(row['sum'], revenue)}% of revenue, {int(row['size']):,} payments, "
                 f"average ${row['mean']:.2f})" for name, row in by_type.iterrows()]
        facts.append(Fact(f"F{next_id}", "revenue_by_feature", "Revenue by purchased feature: " + "; ".join(parts) + ".",
                          {name: {"revenue_usd": _money(row["sum"]), "share_pct": _pct(row["sum"], revenue),
                                  "payments": int(row["size"]), "avg_check_usd": _money(row["mean"])}
                           for name, row in by_type.iterrows()}))
        next_id += 1

    # return behaviour of new users: active on 2+ different days
    active_days = sessions.assign(day=sessions["session_start_dt"].dt.normalize()).groupby("user_id")["day"].nunique()
    cutoff = window["last_full_day"] - pd.Timedelta(days=7)
    cohort = users[in_window & (users["reg_dt"] <= cutoff)][["user_id", "reg_dt"]].copy()
    cohort["active_days"] = cohort["user_id"].map(active_days).fillna(0)
    split_day = pd.Timestamp(facts[2].data["date"]) if len(facts) > 2 and "date" in facts[2].data else None
    rows = {}
    for name, part in ({"all": cohort} if split_day is None else
                       {"registered_before_shift": cohort[cohort["reg_dt"] < split_day],
                        "registered_after_shift": cohort[cohort["reg_dt"] >= split_day]}).items():
        rows[name] = {"users": int(len(part)), "no_session_pct": _pct((part["active_days"] == 0).sum(), len(part)),
                      "active_2plus_days_pct": _pct((part["active_days"] >= 2).sum(), len(part))}
    text = "; ".join(f"{name.replace('_', ' ')}: {v['users']:,} users, {v['active_2plus_days_pct']}% active on 2+ different days, "
                     f"{v['no_session_pct']}% never had a session" for name, v in rows.items())
    facts.append(Fact(f"F{next_id}", "returning_new_users",
                      f"New users registered at least 7 days before the end of data ({text}).", rows))
    return facts


def facts_frame(facts: list[Fact]) -> pd.DataFrame:
    return pd.DataFrame([{"id": f.id, "topic": f.topic, "statement": f.statement} for f in facts])


def kpis(facts: list[Fact]) -> dict:
    """Headline numbers for the executive summary."""
    return {f.id: f.as_dict() for f in facts if f.topic in ("overall", "step_change", "activity_trend")}
