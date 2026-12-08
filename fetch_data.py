"""
fetch_data.py - Sigenergy API -> Excel updater
=============================================
Pulls daily historical data from the Sigenergy OpenAPI for every date
from the meter start (5 Dec 2025) up to today, then writes/updates the
two sheets (MIL_Usage_Monthly and MIL_Solar_hourly) in the Excel file.

Usage:
    python fetch_data.py              # fetches all missing days up to today
    python fetch_data.py --full       # re-fetches everything from start date
    python fetch_data.py --date 2026-07-15   # fetch a single specific date

Credentials are read from a .env file in the same folder - never hard-code them.

--------------------------------------------------------------------------------
2026-09 CORRECTION - phantom energy injection
--------------------------------------------------------------------------------
The previous build_hourly_rows() contained:

    drop = prev - current
    if drop > 1.0:
        delta = current          # "genuine reset"

That branch recorded the ENTIRE running cumulative as a single interval's
usage. It was never reachable legitimately: this function processes ONE day's
itemList at a time and prev_values is reset to 0.0 for each day, so the
midnight reset is already handled by that initialisation. Within a single day
the counter only climbs, so any backward step is a BAD READING - most often one
of the three inverters failing to answer and dropping out of the summed total.

On 26 Aug 2026 that injected 1,093 kWh of phantom solar and 1,700 kWh of
phantom battery charge into the register, in five intervals, several of them
after dark. Because the SFTP feed pushes cumulative readings, the error was
permanent rather than self-correcting.

The corrected logic below:
  * treats any mid-day backward step as a bad reading, records zero, and HOLDS
    the previous baseline so the next good reading yields the true increment
  * clamps every interval to what the hardware can physically produce
  * uses DATE-AWARE battery limits, because the bank grew from 9 to 14 modules
    on 2026-09-09 and this script can backfill dates from either era
--------------------------------------------------------------------------------
"""

import os
import sys
import json
import time
import argparse
import requests
import pandas as pd
from datetime import date, timedelta
from pathlib import Path
from dotenv import load_dotenv

# --- CONFIG -------------------------------------------------------------------

# Load credentials from .env file in the same folder as this script
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path, override=True)

# Verify credentials loaded - remove these print lines once working
_u = os.getenv("SIGEN_USERNAME")
_p = os.getenv("SIGEN_PASSWORD")
if not _u or not _p:
    print(f"[ERROR]  .env not loaded from {env_path}")
else:
    print(f"[OK]  Credentials loaded for: {_u}")

API_BASE     = os.getenv("SIGEN_API_BASE", "https://openapi-eu.sigencloud.com")
USERNAME     = os.getenv("SIGEN_USERNAME")
PASSWORD     = os.getenv("SIGEN_PASSWORD")
SYSTEM_ID    = os.getenv("SIGEN_SYSTEM_ID", "HUCUDI764140703")

EXCEL_FILE   = Path(__file__).parent / "MIL_Battery_readings_EMS.xlsx"
START_DATE   = date(2025, 12, 5)   # meter start date

# API field -> Excel column name mapping
# Using the cumulative ENERGY fields (kWh, reset daily at midnight)
# NOT the instantaneous POWER fields (kW) which end in "Power"
# These are cumulative daily totals - build_hourly_rows converts them to
# per-interval deltas.
HOURLY_COL_MAP = {
    "powerGeneration": "Total Solar Production Energy (kWh)",
    "powerUse":        "Total Load Consumed Energy (kWh)",
    "esCharging":      "Total Battery Charge Energy (kWh)",
    "esDischarging":   "Total Battery Discharge Energy (kWh)",
    "powerFromGrid":   "Total Grid Imported Energy (kWh)",
    "powerToGrid":     "Total Grid Exported Energy (kWh)",
}

DAILY_COL_MAP = {
    "powerGeneration": "Solar Production Energy (kWh)",
    "powerUse":        "Load Consumed Energy (kWh)",
    "esCharging":      "Battery Charge Energy (kWh)",
    "esDischarging":   "Battery Discharge Energy (kWh)",
    "powerFromGrid":   "Grid Imported Energy (kWh)",
    "powerToGrid":     "Grid Exported Energy (kWh)",
}

# --- PHYSICAL LIMITS ----------------------------------------------------------
# A one-hour interval cannot exceed the installation's rated power in kWh.
# These act as a final safety net: anything above them is impossible and is
# clamped rather than written into the register.
#
# The battery bank was expanded from 9 to 14 modules on 2026-09-09, so battery
# limits are DATE-AWARE. This matters because --full and --date can backfill
# pre-expansion days; using today's higher limits on those would let genuine
# phantoms in the 40-62 kWh band straight through.

BATTERY_EXPANSION_DATE = date(2026, 9, 9)

BATTERY_ERAS = [
    (date(2025, 12, 5),        9),   # original bank: 9 x 9.04 kWh = 81.36 kWh
    (BATTERY_EXPANSION_DATE,  14),   # expanded:     14 x 9.04 kWh = 126.56 kWh
]

CHARGE_KW_PER_MODULE    = 4.4
DISCHARGE_KW_PER_MODULE = 4.8
INVERTER_KW             = 3 * 33.0   # 3 inverters @ 33 kW = 99 kW

# Limits that do not change with battery count
FIXED_LIMITS = {
    "powerGeneration": 78.0,    # 78 kWp PV array
    "powerFromGrid":  100.0,    # capped by the inverters (99 kW)
    "powerToGrid":    100.0,
    "powerUse":       200.0,    # deliberately generous
}

BATTERY_FIELDS = {
    "esCharging":    CHARGE_KW_PER_MODULE,
    "esDischarging": DISCHARGE_KW_PER_MODULE,
}


def battery_modules(d: date) -> int:
    """How many battery modules were installed on this date."""
    n = BATTERY_ERAS[0][1]
    for start, count in BATTERY_ERAS:
        if d >= start:
            n = count
    return n


def max_power_kw(api_field: str, d: date) -> float:
    """Maximum sustained power this channel can deliver on date `d`, in kW."""
    if api_field in FIXED_LIMITS:
        return FIXED_LIMITS[api_field]
    # Battery power is capped by the modules AND by the inverters
    rated = min(battery_modules(d) * BATTERY_FIELDS[api_field], INVERTER_KW)
    return round(rated * 1.05, 1)   # 5% headroom for measurement tolerance


def max_interval_kwh(api_field: str, d: date, hours: float = 1.0) -> float:
    """
    Maximum kWh this channel could physically deliver over `hours`.

    The ceiling scales with the actual gap between readings rather than
    assuming one hour. That matters at the start of a day: the first interval's
    delta covers everything accumulated since midnight, which may span several
    hours if the itemList does not begin at 00:00. Judging that against a
    one-hour ceiling would silently discard legitimate generation.
    """
    return max_power_kw(api_field, d) * max(hours, 0.01)


# --- BILLING RUN CONFIG -------------------------------------------------------

def load_billing_runs() -> list[dict]:
    """
    Load billing run schedule from billing_runs.json.
    Returns list of dicts sorted by end_date ascending.
    """
    config_path = Path(__file__).parent / "billing_runs.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"billing_runs.json not found at {config_path}\n"
            "Create it with your billing run end dates."
        )
    with open(config_path) as f:
        data = json.load(f)
    runs = data["billing_runs"]
    runs = sorted(runs, key=lambda r: r["end_date"])
    return runs


def get_billing_run(d: date) -> str:
    """
    Assign a date to its billing run name using billing_runs.json.
    Each run covers from the day after the previous run ended
    up to and including its own end_date.
    Dates after the last run end date -> 'Pending'.
    """
    runs = load_billing_runs()
    for run in runs:
        end = date.fromisoformat(run["end_date"])
        if d <= end:
            return run["name"]
    return "Pending"


# --- AUTHENTICATION -----------------------------------------------------------

def get_token() -> str:
    """Authenticate with Sigenergy API and return Bearer token."""
    if not USERNAME or not PASSWORD:
        raise ValueError(
            "SIGEN_USERNAME and SIGEN_PASSWORD must be set in your .env file.\n"
            "Create a file called .env in your app folder with:\n"
            "  SIGEN_USERNAME=your@email.com\n"
            "  SIGEN_PASSWORD=yourpassword\n"
            "  SIGEN_SYSTEM_ID=HUCUDI764140703\n"
            "  SIGEN_API_BASE=https://openapi-eu.sigencloud.com"
        )

    url = f"{API_BASE}/openapi/auth/login/password"
    resp = requests.post(url, json={"username": USERNAME, "password": PASSWORD}, timeout=30)
    resp.raise_for_status()
    body = resp.json()

    if body.get("code") != 0:
        raise RuntimeError(f"Authentication failed: {body.get('msg')} (code {body.get('code')})")

    token_data = json.loads(body["data"]) if isinstance(body["data"], str) else body["data"]
    return token_data["accessToken"]


# --- DATA FETCH ---------------------------------------------------------------

def fetch_day(token: str, day: date) -> dict | None:
    """
    Fetch historical data for a single day.
    Returns the full response data dict, or None if no data.
    Rate limit: one request per 5 minutes per station.
    """
    url = f"{API_BASE}/openapi/systems/{SYSTEM_ID}/history"
    headers = {"Authorization": f"Bearer {token}"}
    params  = {"level": "Day", "date": day.strftime("%Y-%m-%d")}

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    body = resp.json()

    if body.get("code") != 0:
        print(f"  [WARN]  {day}: API error {body.get('code')} - {body.get('msg')}")
        return None

    data = body.get("data")
    # API returns data as a JSON string - parse it if needed
    if isinstance(data, str):
        data = json.loads(data)
    return data


# --- DATA PROCESSING ----------------------------------------------------------

def build_hourly_rows(day: date, data: dict) -> list[dict]:
    """
    Convert API itemList into per-interval usage rows for the hourly sheet.

    The API returns CUMULATIVE daily energy totals (kWh, resetting at midnight)
    in fields like powerGeneration, powerUse, esCharging etc. We convert these
    to per-interval USAGE by subtracting the previous value.

    IMPORTANT - why there is no "midnight reset" branch here:
        This function handles ONE day at a time and prev_values starts at 0.0
        for every day, so the midnight reset is already accounted for by that
        initialisation. Within a single day the cumulative counter only ever
        climbs. Any backward step is therefore a BAD READING, not a reset -
        typically one of the three inverters failing to respond and dropping
        out of the summed total.

        The old code treated a backward step as a reset and recorded the whole
        running cumulative as one interval, which is what injected ~2,800 kWh
        of phantom energy on 26 Aug 2026.

    On a bad reading we record zero AND hold the previous baseline, so when a
    good reading arrives the delta spans the gap correctly and nothing is lost.

    Example (normal):
        API row 1: powerGeneration = 1.5  (cumulative from midnight)
        API row 2: powerGeneration = 3.2
        Stored row 1: 1.5 - 0.0 = 1.5 kWh
        Stored row 2: 3.2 - 1.5 = 1.7 kWh

    Example (bad reading, one inverter drops out then recovers):
        prev = 247.14, current = 164.76   -> 0.0 kWh, baseline held at 247.14
        prev = 247.14, current = 247.14   -> 0.0 kWh, correct: nothing happened
    """
    items = data.get("itemList", [])
    if not items:
        return []

    rows = []
    prev_values = {api_field: 0.0 for api_field in HOURLY_COL_MAP}
    # Timestamp of the last ACCEPTED reading per field. Not the last row:
    # when a run of bad reads is held, the next good value's delta covers that
    # whole held period, so the ceiling must be scaled by the time since the
    # last value we actually took - otherwise a legitimate 55-minute increment
    # gets judged against a 5-minute ceiling and clamped away.
    last_ok_dt  = {api_field: None for api_field in HOURLY_COL_MAP}
    bad_reads   = 0
    clamped     = 0

    for pos, item in enumerate(items):
        dt_str = item.get("dataTime", "")
        try:
            dt = pd.Timestamp(dt_str)
        except Exception:
            continue

        row = {"Date": dt}
        for api_field, col_name in HOURLY_COL_MAP.items():
            current = float(item.get(api_field, 0) or 0)
            prev    = prev_values[api_field]

            # Span since this field's last accepted reading (or midnight).
            ref     = last_ok_dt[api_field] or dt.normalize()
            span_h  = max((dt - ref).total_seconds() / 3600, 0.01)
            ceiling = max_interval_kwh(api_field, day, span_h)

            drop = prev - current

            if drop > 1.0:
                # Backward step mid-day = bad reading. Record nothing and keep
                # the baseline so the next good reading gives a true increment.
                print(f"    [BAD READ] {dt:%Y-%m-%d %H:%M} {api_field}: "
                      f"source fell {drop:.2f} kWh ({prev:.2f} -> {current:.2f}). "
                      f"Recording 0, holding baseline.")
                delta    = 0.0
                new_prev = prev
                bad_reads += 1
                # do NOT advance last_ok_dt - the next good reading must be
                # allowed to cover this gap

            elif drop > 0:
                # Sub-1 kWh rounding noise. Zero usage, hold the higher
                # baseline so the next interval is not inflated.
                delta    = 0.0
                new_prev = prev

            else:
                delta    = current - prev
                new_prev = current
                last_ok_dt[api_field] = dt

            # Final safety net - nothing may exceed the hardware's capability
            # over the time this increment actually spans.
            if delta > ceiling:
                print(f"    [CLAMP] {dt:%Y-%m-%d %H:%M} {api_field}: "
                      f"{delta:.2f} kWh over {span_h:.2f}h exceeds the "
                      f"{ceiling:.1f} kWh ceiling "
                      f"({battery_modules(day)} battery modules) - clamped.")
                delta = ceiling
                clamped += 1

            row[col_name]          = round(max(0.0, delta), 6)
            prev_values[api_field] = new_prev

        rows.append(row)

    if bad_reads or clamped:
        print(f"    [SUMMARY] {day}: {bad_reads} bad reading(s) held, "
              f"{clamped} value(s) clamped.")

    return rows


def build_daily_row(day: date, hourly_rows: list[dict]) -> dict:
    """
    Build daily summary row by summing the already-converted per-interval rows.
    This ensures the daily sheet always matches the sum of the hourly sheet.
    """
    row = {
        "Billing run": get_billing_run(day),
        "Date":        pd.Timestamp(day),
    }

    hourly_to_daily = {
        "Total Solar Production Energy (kWh)":  "Solar Production Energy (kWh)",
        "Total Load Consumed Energy (kWh)":     "Load Consumed Energy (kWh)",
        "Total Battery Charge Energy (kWh)":    "Battery Charge Energy (kWh)",
        "Total Battery Discharge Energy (kWh)": "Battery Discharge Energy (kWh)",
        "Total Grid Imported Energy (kWh)":     "Grid Imported Energy (kWh)",
        "Total Grid Exported Energy (kWh)":     "Grid Exported Energy (kWh)",
    }

    for hourly_col, daily_col in hourly_to_daily.items():
        total = sum(float(r.get(hourly_col, 0) or 0) for r in hourly_rows)
        row[daily_col] = round(total, 3)

    # Generator column not in hourly data - set to 0
    row["From Generator (kWh)"] = 0.0
    row["Revenue(R)"]           = 0.0
    return row


# --- EXCEL READ / WRITE -------------------------------------------------------

def load_existing_excel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load existing Excel sheets, or return empty DataFrames if file doesn't exist."""
    if EXCEL_FILE.exists():
        xl = pd.ExcelFile(EXCEL_FILE)
        daily  = pd.read_excel(xl, sheet_name=xl.sheet_names[0])
        hourly = pd.read_excel(xl, sheet_name=xl.sheet_names[1])
        daily["Date"]  = pd.to_datetime(daily["Date"])
        hourly["Date"] = pd.to_datetime(hourly["Date"])
        return daily, hourly
    else:
        print(f"  [INFO]  No existing Excel file found - will create from scratch.")
        return pd.DataFrame(), pd.DataFrame()


def save_excel(daily: pd.DataFrame, hourly: pd.DataFrame):
    """Write both sheets back to the Excel file."""
    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
        daily.to_excel(writer,  sheet_name="MIL_Usage_Monthly", index=False)
        hourly.to_excel(writer, sheet_name="MIL_Solar_hourly",  index=False)
    print(f"  [OK]  Saved -> {EXCEL_FILE}")


def get_existing_dates(daily: pd.DataFrame) -> set[date]:
    """Return set of dates already in the daily sheet."""
    if daily.empty or "Date" not in daily.columns:
        return set()
    return set(pd.to_datetime(daily["Date"]).dt.date)


# --- MAIN ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fetch Sigenergy data and update Excel")
    parser.add_argument("--full",  action="store_true", help="Re-fetch all dates from start")
    parser.add_argument("--date",  type=str, default=None, help="Fetch a single date (yyyy-mm-dd)")
    parser.add_argument("--dates", type=str, default=None,
                        help="Fetch several dates, comma separated "
                             "(e.g. 2026-01-15,2026-08-26). Existing rows for "
                             "those dates are replaced.")
    args = parser.parse_args()

    print("[AUTH]  Authenticating with Sigenergy API...")
    token = get_token()
    print("    Token obtained successfully.\n")

    today = date.today()
    if args.dates:
        dates_to_fetch = [date.fromisoformat(x.strip())
                          for x in args.dates.split(",") if x.strip()]
        print(f"  Targeted re-fetch of {len(dates_to_fetch)} date(s): "
              f"{', '.join(str(d) for d in sorted(dates_to_fetch))}")
        print(f"  Existing rows for these dates will be replaced.")
        mins = (len(dates_to_fetch) - 1) * 310 / 60
        print(f"  Rate limit means this takes about {mins:.0f} minutes.\n")
    elif args.date:
        dates_to_fetch = [date.fromisoformat(args.date)]
    else:
        daily_existing, hourly_existing = load_existing_excel()
        existing_dates = get_existing_dates(daily_existing)

        all_dates = [START_DATE + timedelta(days=i)
                     for i in range((today - START_DATE).days + 1)]

        if args.full:
            dates_to_fetch = all_dates
            print(f"  --full flag set: re-fetching all {len(all_dates)} dates.\n")
        else:
            missing_dates = [d for d in all_dates if d not in existing_dates]

            # ALWAYS re-fetch today's date, even if it's already present.
            # Today is necessarily an incomplete day (more hours become
            # available as it progresses), so "already have today" must not
            # mean "skip today" - otherwise the hourly cron job freezes at
            # whatever hour first succeeded and never updates until midnight.
            today_already_present = today in existing_dates
            dates_to_fetch = list(missing_dates)
            if today not in dates_to_fetch:
                dates_to_fetch.append(today)

            if today_already_present:
                print(f"  {len(existing_dates)} dates already in Excel "
                      f"({len(missing_dates)} fully missing). "
                      f"Re-fetching today ({today}) to pick up new hours, "
                      f"plus {len(missing_dates)} missing date(s).\n")
            else:
                print(f"  {len(existing_dates)} dates already in Excel. "
                      f"Fetching {len(dates_to_fetch)} date(s) including today.\n")

    if not dates_to_fetch:
        print("[OK]  Excel is already up to date - nothing to fetch.")
        return

    daily_df, hourly_df = load_existing_excel()
    new_daily_rows  = []
    new_hourly_rows = []

    # API rate limit: 1 request per 5 MINUTES per station (error 1201 if
    # exceeded). We wait 310 seconds between requests to stay safely within it.
    for i, day in enumerate(sorted(dates_to_fetch)):
        print(f"  [{i+1}/{len(dates_to_fetch)}] Fetching {day}...", end=" ")
        data = fetch_day(token, day)

        if data is None:
            print("no data")
            continue

        print(f"({battery_modules(day)} battery modules)")
        hourly_rows = build_hourly_rows(day, data)
        daily_row   = build_daily_row(day, hourly_rows)

        new_daily_rows.append(daily_row)
        new_hourly_rows.extend(hourly_rows)
        print(f"      [OK]  {len(hourly_rows)} interval records")

        if i < len(dates_to_fetch) - 1:
            remaining = len(dates_to_fetch) - i - 1
            print(f"      Waiting 310s before next request ({remaining} remaining)...")
            time.sleep(310)

    if not new_daily_rows:
        print("\n[WARN]  No new data returned from API.")
        return

    new_daily_df  = pd.DataFrame(new_daily_rows)
    new_hourly_df = pd.DataFrame(new_hourly_rows)

    if not daily_df.empty:
        # Remove any existing rows for dates we just re-fetched (handles --full)
        fetched_dates = {r["Date"].date() if hasattr(r["Date"], "date") else r["Date"]
                         for r in new_daily_rows}
        daily_df  = daily_df[~pd.to_datetime(daily_df["Date"]).dt.date.isin(fetched_dates)]
        hourly_df = hourly_df[~pd.to_datetime(hourly_df["Date"]).dt.date.isin(fetched_dates)]

        daily_df  = pd.concat([daily_df,  new_daily_df],  ignore_index=True)
        hourly_df = pd.concat([hourly_df, new_hourly_df], ignore_index=True)
    else:
        daily_df  = new_daily_df
        hourly_df = new_hourly_df

    daily_df  = daily_df.sort_values("Date").reset_index(drop=True)
    hourly_df = hourly_df.sort_values("Date").reset_index(drop=True)

    print(f"\n[DATA]  Summary:")
    print(f"    Daily rows:  {len(daily_df)}")
    print(f"    Hourly rows: {len(hourly_df)}")
    print(f"    Date range:  {daily_df['Date'].min().date()} -> {daily_df['Date'].max().date()}")

    save_excel(daily_df, hourly_df)
    print("\n[OK]  Done. Push to GitHub to update the live app:")
    print('    git add MIL_Battery_readings_EMS.xlsx')
    print('    git commit -m "Update EMS data"')
    print('    git push')


if __name__ == "__main__":
    main()