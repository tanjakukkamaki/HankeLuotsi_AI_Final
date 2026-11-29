# Testing HankeLuotsi AI

Install the locked Windows/Python 3.12 dependencies using [README.md](README.md). Git must be available for the ignore-rule test, which uses a temporary repository.

## Full offline regression

Run from the source folder. The child process uses a unique temporary database path and pytest workspace. It inherits a limited operating system environment. The default suite's network guard blocks ordinary connections and host resolution. The two explicitly opt-in funding integration tests are expected to skip.

~~~powershell
@'
import os
from pathlib import Path
import subprocess
import sys
import tempfile

allowed = {
    "APPDATA", "COMSPEC", "LOCALAPPDATA", "PATH", "PATHEXT", "SYSTEMDRIVE",
    "SYSTEMROOT", "TEMP", "TMP", "USERNAME", "USERPROFILE", "WINDIR",
}
environment = {name: value for name, value in os.environ.items() if name.upper() in allowed}
scratch = Path(tempfile.mkdtemp(prefix="hankeluotsi-offline-"))
environment.update(
    HANKELUOTSI_DB_PATH=str(scratch / "default.sqlite3"),
    HANKELUOTSI_LIVE_FUNDING="0",
    PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONUTF8="1",
)
raise SystemExit(subprocess.call([
    sys.executable, "-B", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
    "--tb=short", "--basetemp", str(scratch / "pytest"),
], env=environment))
'@ | & ./.venv/Scripts/python.exe -B -
if ($LASTEXITCODE) { throw 'Offline regression tests failed.' }
~~~

Use a disposable source copy for testing before public staging. A few legacy evaluation tests create ignored synthetic files under `.benchmark-private/`. Keep those outputs outside the release inventory.

## Saved workflow and exports

`tests/test_mistral_only.py` and `tests/test_mistral_workflow.py` use AppTest with fictional fixtures and mocked model responses. They cover consent, saving, explicit approval and all three application exports. `tests/test_draft_exporter.py` covers authorization and snapshot integrity. `tests/test_idea_paper_docx.py` and `tests/test_idea_paper_pdf.py` cover document content and layout structure.

To inspect an isolated saved fictional project in the running app:

1. Open the saved idea and verify the concept and draft load without generation.
2. Check deterministic warnings, timing advisories and the saved AI findings separately. Read the full source field when a quote is partial.
3. Open **Draft & Review** on a reviewed record. Confirm the application downloads are unavailable before approval. Acknowledge the approval and use the approve button.
4. Download Word, PDF and Markdown. Check the approval label, disclaimer, development need and original idea. Inspect the Word file in desktop Word Print Layout for native pagination.
5. Reload the project and confirm it is still approved. Use a disposable project for any deletion test.

Mocks establish application behaviour and test recovery paths. Model quality, real provider latency, browser interaction, and desktop Word pagination require their own evidence. AppTest processes widget interactions synchronously. Separate service and process tests cover operation guards.
