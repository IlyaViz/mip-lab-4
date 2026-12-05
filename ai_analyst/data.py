"""Loading CSV files and preparing the mobile app tables.

`load_tables` works with any folder or zip of CSV files. The other helpers know
the structure of the mobile app dataset from lab 3 (registrations, sessions,
payments and dictionaries) and build convenient analysis tables from it.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Union

import pandas as pd

DATE_HINTS = ("dt", "date", "time", "_at")


def _looks_like_datetime(series: pd.Series, name: str) -> bool:
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    hinted = any(hint in name.lower() for hint in DATE_HINTS)
    iso_like = sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.95
    if not (hinted or iso_like):
        return False
    return pd.to_datetime(sample, errors="coerce").notna().mean() > 0.95


def read_csv_smart(source, name: str = "") -> pd.DataFrame:
    """Read a CSV keeping codes like "NA" (Namibia) as text and parsing date columns."""
    df = pd.read_csv(source, keep_default_na=False, na_values=[""])
    for column in df.columns:
        if _looks_like_datetime(df[column], column):
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def load_tables(source: Union[str, Path]) -> dict[str, pd.DataFrame]:
    """Load every CSV from a folder or a zip file into {file name: DataFrame}."""
    source = Path(source)
    tables: dict[str, pd.DataFrame] = {}
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            for member in sorted(archive.namelist()):
                if member.endswith(".csv") and not member.startswith("__MACOSX"):
                    with archive.open(member) as handle:
                        tables[Path(member).stem] = read_csv_smart(handle, member)
    else:
        for path in sorted(source.glob("*.csv")):
            tables[path.stem] = read_csv_smart(path, path.name)
    if not tables:
        raise ValueError(f"No CSV files found in {source}")
    return tables


def age_band(age: pd.Series) -> pd.Series:
    bands = pd.cut(age, bins=[0, 24, 34, 44, 54, 200], labels=["18-24", "25-34", "35-44", "45-54", "55+"])
    return bands.astype(str).replace("nan", "unknown")


def build_user_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per registered user with attributes and activity totals."""
    users = tables["registrations"].copy()
    users = users.merge(tables["country_info_dict"], on="country_code", how="left")
    users["country_name"] = users["country_name"].fillna("Unknown")
    users["age_band"] = age_band(users["age"])
    groups = tables["user_split_groups"].drop_duplicates("user_id")[["user_id", "group_id"]]
    users = users.merge(groups, on="user_id", how="left")
    users["split_group"] = users["group_id"].map(lambda g: "no group" if pd.isna(g) else f"group {int(g)}")
    users = users.drop(columns="group_id").rename(columns={"app": "platform"})

    sessions = tables["sessions"]
    per_user_sessions = (sessions.assign(minutes=sessions["duration"] / 60)
                         .groupby("user_id")
                         .agg(sessions=("minutes", "size"), session_minutes=("minutes", "sum"),
                              first_session=("session_start_dt", "min")))
    payments = tables["payments"]
    per_user_payments = payments.groupby("user_id").agg(payments=("amount_usd", "size"),
                                                         revenue=("amount_usd", "sum"))
    users = users.join(per_user_sessions, on="user_id").join(per_user_payments, on="user_id")
    for column in ("sessions", "session_minutes", "payments", "revenue"):
        users[column] = users[column].fillna(0)
    return users


USER_ATTRIBUTES = ["platform", "country_name", "split_group", "gender", "age_band"]


def enrich_events(events: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Add user attributes (platform, country, ...) to an event table such as sessions."""
    attributes = users[["user_id"] + USER_ATTRIBUTES]
    enriched = events.merge(attributes, on="user_id", how="left")
    for column in USER_ATTRIBUTES:
        enriched[column] = enriched[column].fillna("unknown")
    return enriched
