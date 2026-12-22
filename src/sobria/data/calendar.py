"""French public holidays and calendar features (no external dependency)."""

from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter

FIXED_HOLIDAYS = ((1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25))


def french_holidays(year: int) -> set[date]:
    e = easter(year)
    moving = {e + timedelta(days=1), e + timedelta(days=39), e + timedelta(days=50)}
    return {date(year, m, d) for m, d in FIXED_HOLIDAYS} | moving


def holiday_flags(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-day flags: holiday, bridge day ("pont"), Christmas period."""
    years = range(days.min().year - 1, days.max().year + 2)
    hol = {d for y in years for d in french_holidays(y)}
    d = pd.Series(days.date, index=days)
    is_hol = d.map(lambda x: x in hol)
    prev_hol = d.map(lambda x: (x - timedelta(days=1)) in hol)
    next_hol = d.map(lambda x: (x + timedelta(days=1)) in hol)
    dow = days.day_of_week
    is_bridge = ((dow == 4) & prev_hol.to_numpy()) | ((dow == 0) & next_hol.to_numpy())
    month_day = days.month * 100 + days.day
    christmas = (month_day >= 1222) | (month_day <= 102)
    return pd.DataFrame(
        {
            "is_holiday": is_hol.astype("int8").to_numpy(),
            "is_bridge": is_bridge.astype("int8"),
            "is_christmas_period": christmas.astype("int8"),
        },
        index=days,
    )
