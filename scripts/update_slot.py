"""Select the latest due website update even when GitHub starts a job late."""

import json
import os
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


SHANGHAI = ZoneInfo("Asia/Shanghai")
CHICAGO = ZoneInfo("America/Chicago")
SLOTS = (
    (SHANGHAI, time(2, 17)),
    (CHICAGO, time(16, 12)),  # Regular GC close plus the confirmation buffer.
    (SHANGHAI, time(14, 17)),
    (SHANGHAI, time(20, 17)),
)


def latest_slot(now):
    candidates = []
    for zone, clock in SLOTS:
        local = now.astimezone(zone)
        target = datetime.combine(local.date(), clock, tzinfo=zone)
        if target > local:
            target -= timedelta(days=1)
        candidates.append(target.astimezone(timezone.utc))
    return max(candidates)


def needs_update(status, target):
    # A model run begun before the cutoff cannot confirm the close for this slot.
    fetched = datetime.fromisoformat(status["fetchedAt"])
    return not status["verified"] or fetched < target


if __name__ == "__main__":
    slot = latest_slot(datetime.now(timezone.utc))
    latest = json.loads(Path("public/data/gold_research_latest.json").read_text())
    due = needs_update(latest["priceStatus"], slot)
    publish = due or os.environ.get("FORCE_UPDATE") == "true"
    print(f"Target {slot.astimezone(SHANGHAI).isoformat()}, due={due}, publish={publish}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"target_slot={slot.isoformat()}", file=output)
        print(f"publish={str(publish).lower()}", file=output)
