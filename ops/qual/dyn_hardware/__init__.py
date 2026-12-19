"""T09 hardware study runners. Importing this package does not touch a device."""

from ops.qual.dyn_hardware.catalog import STUDIES

STUDY_IDS = tuple(study.id for study in STUDIES)
