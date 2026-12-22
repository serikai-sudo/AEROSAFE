"""Seed demo data for the operator screen (all synthetic, ``source="sim"``).

* simulated calibration: two plates, threshold, repeatability;
* part WS-0147 with 4 simulated scans of a growing crack, baseline = the first scan;
* part SP-0210 with one simulated scan and no baseline (shows "оператор не выбрал эталон").

Paths come from the usual settings (``AEROSAFE_DATA_DIR``, ``AEROSAFE_DB_PATH``). Parts that
already exist are left untouched.

    python scripts/seed_demo.py
"""

import logging
from datetime import UTC, datetime

from aerosafe.config import Settings
from aerosafe.contracts.scan import PartInfo
from aerosafe.platform.db import repository
from aerosafe.platform.db.engine import init_db, make_engine, make_session_factory
from aerosafe.server import simulation

logger = logging.getLogger("seed_demo")

GROWING_PART = PartInfo(
    part_id="WS-0147",
    description="Лонжерон крыла, левый, алюминий, толщина 30 мм (синтетика)",
    created_at=datetime(2026, 10, 1, 9, 0, tzinfo=UTC),
)
GROWING_SCAN_DATES = (
    datetime(2026, 10, 3, 16, 21, tzinfo=UTC),
    datetime(2026, 11, 12, 9, 15, tzinfo=UTC),
    datetime(2026, 12, 5, 11, 40, tzinfo=UTC),
    datetime(2026, 12, 21, 14, 2, tzinfo=UTC),
)
NO_BASELINE_PART = PartInfo(
    part_id="SP-0210",
    description="Пластина обшивки, контрольный образец (синтетика)",
    created_at=datetime(2026, 12, 1, 9, 0, tzinfo=UTC),
)
NO_BASELINE_SCAN_DATE = datetime(2026, 12, 15, 9, 20, tzinfo=UTC)


def seed(settings: Settings) -> None:
    simulation.calibrate_speed_and_delay(settings)
    simulation.calibrate_threshold(settings)
    calibration = simulation.calibrate_repeatability(settings)
    logger.info(
        "calibration: %.1f m/s, threshold %.2f, cv %.5f",
        calibration.sound_speed_m_s,
        calibration.detection_threshold,
        calibration.repeatability_cv or 0.0,
    )

    engine = make_engine(settings)
    try:
        init_db(engine)
        factory = make_session_factory(engine)
        with factory() as session:
            for part, dates in (
                (GROWING_PART, GROWING_SCAN_DATES),
                (NO_BASELINE_PART, (NO_BASELINE_SCAN_DATE,)),
            ):
                if repository.get_part(session, part.part_id) is not None:
                    logger.info("part %s already exists, left as is", part.part_id)
                    continue
                repository.create_part(session, part)
                scan_ids: list[str] = []
                for scanned_at in dates:
                    job = simulation.new_scan_job(
                        session, settings, part.part_id, simulation.ScanSimRequest()
                    )
                    job.scanned_at = scanned_at
                    simulation.run_scan_job(job, settings, factory)
                    state = job.state()
                    if state.status != "done" or state.scan_id is None:
                        raise RuntimeError(f"simulated scan failed: {state.error}")
                    scan_ids.append(state.scan_id)
                    logger.info(
                        "%s: scan %s, crack of %d points",
                        part.part_id,
                        state.scan_id,
                        job.crack_points,
                    )
                if part is GROWING_PART:
                    repository.set_baseline(session, part.part_id, scan_ids[0])
                    logger.info("%s: baseline chosen = first scan", part.part_id)
    finally:
        engine.dispose()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed(Settings())


if __name__ == "__main__":
    main()
