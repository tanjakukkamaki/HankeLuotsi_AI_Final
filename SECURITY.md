# Security and responsible AI

HankeLuotsi AI is a local, supervised, single-user prototype. Use fictional project information. Use loopback as described in [README.md](README.md) and keep SQLite databases, downloads, keys and evaluation artifacts private.

## Network and data

- The main entry point reads `MISTRAL_API_KEY` from the process environment. Use a local secret mechanism and keep the value out of source, logs, screenshots and shell history.
- Each new cloud generation requires consent to send the relevant fictional planning material to Mistral. Viewing and approving saved material and exporting documents work locally. UI consent authorizes that action. Account spending limits are managed with the provider.
- Optional funding research requests fixed public endpoints when explicitly invoked. Project text and comparison stay local. Programme guidance and live call evidence have distinct dates and limitations.
- `HANKELUOTSI_LIVE_FUNDING` controls the opt-in integration tests. A keyless app can still run the explicitly selected online funding actions. Use the built-in guidance and leave online funding controls unused during offline work.
- The Mistral adapter uses HTTPS with certificate validation, fixed endpoints, no automatic retries and bounded request settings. Saved or exported project documents are ordinary local files. Apply appropriate filesystem access controls.

## Workflow and evidence

Structured responses are validated. Deterministic findings, planning advisories and AI suggestions are shown separately. A source quotation can be exact while the conclusion drawn from it remains uncertain. Review the proposed content, the full source and official programme terms before relying on it.

Approved application exports use the current human-approved stored snapshot. Approved records are locked through the application. Deletion is a separate confirmed action. The preliminary concept PDF is a separate planning artifact. Editing a downloaded document leaves the stored snapshot and its approval unchanged.

The review evidence catalogue covers selected excerpts. The legacy evaluation runner has a known accounting visibility limitation if settlement writing fails. Default offline tests exercise the workflow without paid requests. See [TESTING.md](TESTING.md).

## Dependency and publication hygiene

Install the pinned wheel hashes for the documented Windows/Python environment. `pip check` checks dependency compatibility. A vulnerability audit uses advisory data dated to its run. Review applicable advisories before publishing or switching dependency versions.

Stage only the release file inventory in a new repository. Keep databases, keys, worktrees, benchmark outputs, screenshots and generated documents in private storage. Report suspected exposures privately to the project owner through the course or maintainer contact channel.
