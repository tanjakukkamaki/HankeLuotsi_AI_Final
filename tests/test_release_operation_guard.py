"""Active-lock visibility, real concurrency and cleanup recovery on temporary data."""
import errno
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Thread

import pytest

from hankeluotsi import draft_workflow as workflow
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.mistral_client import CloudError
from hankeluotsi.repository import ProjectRepository, ProjectState
from test_draft_workflow import Client, fixture


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ready_review(tmp_path):
    repo = ProjectRepository(tmp_path / "guard.sqlite3")
    project = repo.create_project(fixture("project_idea.json"), operation_id="idea")
    repo.save_concept(project.project_id, fixture("concept_paper.json"), operation_id="concept")
    project = repo.save_draft(project.project_id, fixture("application_draft.json"),
        model_type=ApplicationDraft, operation_id="draft")
    return repo, project


def probe(repo, project_id):
    return workflow.is_project_operation_running(repo, project_id)


@pytest.mark.parametrize("failure", ["unlock", "close"])
def test_cleanup_failure_does_not_leave_stale_memory_lock(ready_review, monkeypatch, failure):
    repo, project = ready_review
    with monkeypatch.context() as patcher:
        failed = False
        if failure == "close":
            original = workflow.os.close
            def faulty_close(handle):
                nonlocal failed
                original(handle)
                if not failed:
                    failed = True
                    raise OSError(errno.EIO, "Fictional close report after descriptor release")
            patcher.setattr(workflow.os, "close", faulty_close)
        elif os.name == "nt":
            import msvcrt
            original = msvcrt.locking
            def faulty_unlock(handle, mode, size):
                nonlocal failed
                if mode == msvcrt.LK_UNLCK and not failed:
                    failed = True
                    raise OSError(errno.EIO, "Fictional kernel unlock failure")
                return original(handle, mode, size)
            patcher.setattr(msvcrt, "locking", faulty_unlock)
        else:
            import fcntl
            original = fcntl.flock
            def faulty_unlock(handle, mode):
                nonlocal failed
                if mode == fcntl.LOCK_UN and not failed:
                    failed = True
                    raise OSError(errno.EIO, "Fictional kernel unlock failure")
                return original(handle, mode)
            patcher.setattr(fcntl, "flock", faulty_unlock)
        with pytest.raises((OSError, workflow.WorkflowError)):
            with workflow.project_operation_guard(repo, project.project_id):
                pass
        assert failed
        failed = False
        # A probe cannot claim False merely because it entered the context;
        # successful release is part of the status contract too.
        with pytest.raises(workflow.WorkflowError) as caught:
            probe(repo, project.project_id)
        assert caught.value.code == "operation_lock_unavailable" and failed
    # Closing our descriptor released its kernel lock. A cleanup error must not
    # leave a stale Python lock preventing this explicit later attempt.
    with workflow.project_operation_guard(repo, project.project_id):
        pass
    assert probe(repo, project.project_id) is False


def test_probe_is_nonreentrant_and_never_releases_a_genuine_same_thread_owner(ready_review):
    repo, project = ready_review
    before = repo.database_path.read_bytes()
    assert probe(repo, project.project_id) is False
    with workflow.project_operation_guard(repo, project.project_id):
        assert probe(repo, project.project_id) is True
        with pytest.raises(workflow.WorkflowBusyError):
            with workflow.project_operation_guard(repo, project.project_id):
                pytest.fail("A second owner must not enter")
        assert probe(repo, project.project_id) is True
    assert probe(repo, project.project_id) is False
    assert repo.database_path.read_bytes() == before


def test_running_review_blocks_duplicate_generation_and_remains_active_until_owner_finishes(ready_review):
    repo, project = ready_review
    entered, release = Event(), Event()
    errors, completed = [], []
    def waiting():
        entered.set()
        assert release.wait(8), "Test did not release its own fake model"
    client = Client(effect=waiting)
    service = workflow.WorkflowService(repo, client_factory=lambda provider, consent: client)
    def first():
        try:
            completed.append(service.review_draft(project.project_id, operation_id="first-review"))
        except BaseException as error:
            errors.append(error)
    thread = Thread(target=first)
    thread.start()
    try:
        assert entered.wait(5)
        assert probe(repo, project.project_id) is True
        other = Client()
        second = workflow.WorkflowService(repo, client_factory=lambda provider, consent: other)
        with pytest.raises(workflow.WorkflowBusyError):
            second.review_draft(project.project_id, operation_id="duplicate-review")
        assert not other.calls and len(client.calls) == 1
        assert repo.load_project(project.project_id) == project
        assert probe(repo, project.project_id) is True
    finally:
        release.set()
        thread.join(8)
    assert not thread.is_alive() and not errors and len(completed) == 1
    assert completed[0].state == ProjectState.REVIEWED
    assert probe(repo, project.project_id) is False
    # A rerun with the successfully persisted operation ID is a read-only replay.
    before = repo.load_project(project.project_id)
    assert service.review_draft(project.project_id, operation_id="first-review") == before
    assert len(client.calls) == 1


@pytest.mark.parametrize("failure", [CloudError("timeout"), RuntimeError("Fictional request failure")])
def test_unsuccessful_review_releases_guard_and_preserves_state_for_explicit_retry(ready_review, failure):
    repo, project = ready_review
    def fail():
        raise failure
    bad = Client(effect=fail)
    with pytest.raises(workflow.WorkflowError if not isinstance(failure, CloudError) else CloudError):
        workflow.WorkflowService(repo, client_factory=lambda provider, consent: bad).review_draft(
            project.project_id, operation_id="review-retry")
    assert repo.load_project(project.project_id) == project and len(bad.calls) == 1
    assert probe(repo, project.project_id) is False
    good = Client()
    result = workflow.WorkflowService(repo, client_factory=lambda provider, consent: good).review_draft(
        project.project_id, operation_id="review-retry")
    assert result.state == ProjectState.REVIEWED and len(good.calls) == 1


def test_rerun_style_cancellation_releases_guard_without_swallowing_cancellation(ready_review):
    repo, project = ready_review
    from streamlit.runtime.scriptrunner_utils.exceptions import StopException
    def cancel():
        raise StopException()
    client = Client(effect=cancel)
    with pytest.raises(StopException):
        workflow.WorkflowService(repo, client_factory=lambda provider, consent: client).review_draft(
            project.project_id, operation_id="cancelled-review")
    assert probe(repo, project.project_id) is False
    assert repo.load_project(project.project_id) == project


def test_lock_io_failure_is_not_misreported_as_active_operation(ready_review, monkeypatch):
    repo, project = ready_review
    with monkeypatch.context() as patcher:
        def fail(*args):
            raise OSError(errno.EIO, "Fictional private lock path must not appear")
        if os.name == "nt":
            import msvcrt
            patcher.setattr(msvcrt, "locking", fail)
        else:
            import fcntl
            patcher.setattr(fcntl, "flock", fail)
        with pytest.raises(workflow.WorkflowError) as caught:
            probe(repo, project.project_id)
        assert not isinstance(caught.value, workflow.WorkflowBusyError)
        assert caught.value.code == "operation_lock_unavailable"
        assert "private lock path" not in str(caught.value)
    assert probe(repo, project.project_id) is False


@pytest.mark.parametrize("exit_mode", ["normal", "crash"])
def test_separate_worker_is_visible_and_kernel_lock_recovers_after_its_exit(ready_review, exit_mode):
    repo, project = ready_review
    script = """import os,sys
from pathlib import Path
from types import SimpleNamespace
from hankeluotsi.draft_workflow import project_operation_guard
repository=SimpleNamespace(database_path=Path(sys.argv[1]))
with project_operation_guard(repository,sys.argv[2]):
    print('HELD',flush=True)
    command=sys.stdin.readline().strip()
    if command=='crash':os._exit(0)
"""
    environment = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "COMSPEC", "PATHEXT") if key in os.environ}
    environment.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.Popen([sys.executable, "-B", "-c", script, str(repo.database_path), project.project_id],
        cwd=ROOT, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    output = Queue()
    reader = Thread(target=lambda: output.put(process.stdout.readline()), daemon=True)
    reader.start()
    try:
        assert output.get(timeout=8).strip() == "HELD"
        assert probe(repo, project.project_id) is True
        with pytest.raises(workflow.WorkflowBusyError):
            with workflow.project_operation_guard(repo, project.project_id):
                pytest.fail("The other worker still owns the project")
        assert probe(repo, project.project_id) is True
        process.communicate(exit_mode + "\n", timeout=8)
        assert process.returncode == 0
        assert probe(repo, project.project_id) is False
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=8)
    assert repo.load_project(project.project_id) == project
