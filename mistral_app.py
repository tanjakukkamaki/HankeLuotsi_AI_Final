"""HAMK Mistral-only entry point, using an explicitly selected existing database."""
import os
from pathlib import Path
import runpy

import streamlit as st

from hankeluotsi.application_mode import mistral_only_prototype


ROOT = Path(__file__).resolve().parent
configured_database = os.getenv("HANKELUOTSI_DB_PATH", "").strip()
database = Path(configured_database).resolve() if configured_database else None
if database is None or not database.is_file() or database == ROOT / "hankeluotsi.sqlite3":
    st.error("Set HANKELUOTSI_DB_PATH to the existing isolated test database before starting this prototype. "
        "Määritä HANKELUOTSI_DB_PATH osoittamaan olemassa olevaan erilliseen testitietokantaan ennen käynnistystä.")
    st.stop()

with mistral_only_prototype():
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
