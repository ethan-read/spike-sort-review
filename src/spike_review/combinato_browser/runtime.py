"""Per-user state, separate from the data and installation directories."""

import os
from pathlib import Path
from platformdirs import user_data_path, user_cache_path

PROJECT_ROOT = Path(
    os.environ.get("SPIKE_REVIEW_HOME")
    or user_data_path("SpikeReview", appauthor=False)
)


def prepare_environment():
    os.environ.setdefault(
        "MPLCONFIGDIR", str(user_cache_path("SpikeReview", appauthor=False) / "mpl")
    )
    from matplotlib import rcParams
    from combinato import options

    rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )
    options["GuiUseThresholdTimeAxis"] = True


def data_folder(workspace=PROJECT_ROOT):
    """Use an agent-configured folder, a remembered location, or the standard home folder."""
    from PyQt5.QtCore import QSettings

    explicit = os.environ.get("SPIKE_REVIEW_DATA")
    if explicit:
        return Path(explicit).expanduser()
    saved = QSettings(
        str(Path(workspace) / "preferences.ini"), QSettings.IniFormat
    ).value("folder")
    if saved and Path(saved).is_dir():
        return Path(saved)
    return Path.home() / "SpikeReviewData"
