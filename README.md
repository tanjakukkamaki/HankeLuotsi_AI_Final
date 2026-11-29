# HankeLuotsi AI

HankeLuotsi AI is a single-user Streamlit prototype built for the HAMK AI Expert final project. It helps turn a fictional idea into a project plan for human review.

> AI-generated draft. Not a funding eligibility assessment. Verify requirements against the relevant funding programme.

The workflow is **Idea ? Concept ? Checks ? Draft & Review**. Deterministic checks flag missing or inconsistent links. Planning advisories include follow-up timing and ambiguous work-package anchors. AI findings are suggestions with saved evidence. Human approval of the current reviewed draft unlocks Word, PDF and Markdown exports. The preliminary concept PDF is available earlier and is labelled accordingly.

Run `mistral_app.py` for the November 29 stabilization build. It uses Mistral for new generation and Review v7 for new reviews. Saved reviews retain their original prompt versions and content. Finnish and English interface and document settings are independent. SQLite stores projects on the local machine.

## Install on Windows

Use 64-bit Python 3.12 and Git. The exact verification environment used Python 3.12.0 on Windows x64. From the source folder in a fresh PowerShell session, create a new environment and install the pinned wheels. The commands below use PyPI.

~~~powershell
py -3.12 -m venv .venv
if ($LASTEXITCODE) { throw 'Could not create the Python environment.' }
$hankePython = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe' -ErrorAction Stop).Path
& $hankePython -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: --require-hashes --index-url https://pypi.org/simple -r requirements-bootstrap-windows-py312.lock
if ($LASTEXITCODE) { throw 'Could not install the pinned pip wheel.' }
& $hankePython -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: --require-hashes --index-url https://pypi.org/simple -r requirements-windows-py312.lock
if ($LASTEXITCODE) { throw 'Could not install the locked dependencies.' }
& $hankePython -m pip --isolated check
if ($LASTEXITCODE) { throw 'Dependency check failed.' }
~~~

If the Windows Python launcher is unavailable, use the executable from your 64-bit Python 3.12 installation in place of `py -3.12`. The two lock files pin the installer and the 52 runtime/test wheels separately. `requirements.txt` lists the nine direct requirements. `requirements-windows-py312.txt` is the version inventory. For an offline installation, obtain the matching wheels in advance and replace `--index-url https://pypi.org/simple` in both commands with `--no-index --find-links <wheel-directory>`. Keep the hash checks enabled. Wheels and other platform locks are outside this source package.

## Start the local app without a key

Run in the source folder with `$hankePython` defined as above. This initializes or reuses `.local/prototype.sqlite3`. It checks that loopback port 8510 is available before opening the database. Use a different unused port if needed. Keep Streamlit bound to `127.0.0.1`.

~~~powershell
@'
import os
from pathlib import Path
import socket
import subprocess
import sys

from hankeluotsi.repository import ProjectRepository

port = 8510
with socket.socket() as probe:
    probe.bind(("127.0.0.1", port))
database = (Path(".local") / "prototype.sqlite3").resolve()
database.parent.mkdir(exist_ok=True)
ProjectRepository(database)

environment = {
    name: value for name, value in os.environ.items()
    if not name.upper().startswith(("MISTRAL_", "LM_STUDIO_", "CLOUD_API_", "OPENAI_"))
}
environment["HANKELUOTSI_DB_PATH"] = str(database)
raise SystemExit(subprocess.call([
    sys.executable, "-B", "-m", "streamlit", "run", "mistral_app.py",
    "--server.address=127.0.0.1", f"--server.port={port}",
    "--server.headless=true", "--browser.gatherUsageStats=false",
], env=environment))
'@ | & $hankePython -B -
~~~

Open **http://127.0.0.1:8510**. Press Ctrl+C in this terminal to stop this instance. A fresh database starts empty. A keyless session can open saved projects, approve a reviewed draft and export it. Use the fictional fixtures and mocked workflow tests in [TESTING.md](TESTING.md) to reproduce these steps on a new install. The course demonstration database and its exports are kept outside the source package.

## Model and funding settings

[.env.example](.env.example) lists the supported settings. Set variables in the PowerShell session that starts Streamlit. The example file is for reference. The entry point requires `HANKELUOTSI_DB_PATH` to point to an existing SQLite file created for this app and rejects the original root database name.

For optional new generation, configure `MISTRAL_MODEL=mistral-large-4` and supply `MISTRAL_API_KEY` through a local secret mechanism. In that shell set `HANKELUOTSI_DB_PATH` to your initialized database and run the same Streamlit command from the code block directly, with the loopback flags. Generation sends the required fictional source material to Mistral and may incur charges. It requires explicit consent and a generation action in the UI. The legacy `app.py` entry point and LM Studio adapters support earlier environments. The November 29 entry point uses Mistral exclusively.

Built-in funding programme guidance can be compared locally. Clicking **Search Live Funding Calls** or opting into online programme page descriptions sends fixed requests to public funding sources. Leave those controls unused in an offline session. The `HANKELUOTSI_LIVE_FUNDING` flag controls pytest's two live integration tests.

Read [SECURITY.md](SECURITY.md) for the data and trust boundaries, [TESTING.md](TESTING.md) for offline verification and [ATTRIBUTION.md](ATTRIBUTION.md) for credits and licensing.

## Licensing

The [MIT License](LICENSE) covers the original software and documentation.
The [HankeLuotsi AI logo and compass SVGs](assets/LICENSE.md) are excluded
from MIT and have separate terms. Third-party components keep their own
licenses. See [ATTRIBUTION.md](ATTRIBUTION.md) for credits and details.
