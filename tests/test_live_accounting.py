"""A response followed by a checkpoint failure still counts as a request."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hankeluotsi import arcticpaws_live as live
from hankeluotsi.mistral_planning import MistralPlanningClient
from hankeluotsi.model_quality import Reply, Usage
from hankeluotsi.professional_evaluation import BudgetLedger


CASE = json.loads((Path(__file__).parent / "fixtures/arcticpaws_mistral_only_v1.json").read_text(encoding="utf-8"))


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PRIVATE", tmp_path)
    monkeypatch.setattr(live, "LEDGER", tmp_path / "task-budget.jsonl")
    # Configuration is mocked without reading or setting a real credential.
    monkeypatch.setattr(live, "check_configuration", lambda: "mistral-large-4")
    monkeypatch.setattr("hankeluotsi.mistral_planning.check_configuration", lambda: "mistral-large-4")
    completed = Mock()

    class FakeTransport:
        def __init__(self, *args, **kwargs):
            self.last_diagnostic = {}

        def complete(self, *args, **kwargs):
            completed()
            self.last_diagnostic = {"request_attempted": True, "http_status": 200}
            return Reply(text=json.dumps(CASE["concept"]), reported_model="mistral-large-4",
                finish_reason="stop", usage=Usage(prompt_tokens=100, completion_tokens=200, total_tokens=300))

    monkeypatch.setattr(live, "MistralPlanningClient",
        lambda *args, **kwargs: MistralPlanningClient(*args, transport_factory=FakeTransport, **kwargs))
    return tmp_path / "run", completed


def execute(output):
    return live.run(output, execute_cloud=True, fictional_only=True, accept_costs=True)


def test_response_then_settlement_failure_preserves_request_and_reservation(isolated, monkeypatch, capsys):
    output, completed = isolated
    monkeypatch.setattr(BudgetLedger, "settle", Mock(side_effect=OSError("fictional not-to-echo canary")))
    result = execute(output)
    assert completed.call_count == 1
    assert result["paid_attempts"] == result["request_attempts"] == 1
    assert result["possible_request_attempts"] == result["reserved_attempts"] == 1
    assert result["recorded_response_attempts"] == 0
    assert result["status"] == "incomplete" and result["last_saved_state"] == "created"
    assert result["error_code"] == "workflow_or_checkpoint_failed"
    assert result["conservative_budget_charge_eur"] == "1.5368192"
    assert "not-to-echo" not in json.dumps(result) + capsys.readouterr().out
    ledger = [json.loads(line) for line in live.LEDGER.read_text(encoding="utf-8").splitlines()]
    assert len(ledger) == 1 and ledger[0]["kind"] == "reservation"
    assert json.loads((output / "result.json").read_text(encoding="utf-8"))["request_attempts"] == 1
    with pytest.raises(FileExistsError):
        execute(output)
    assert completed.call_count == 1


def test_failure_before_http_distinguishes_reservation_from_known_request(isolated, monkeypatch):
    output, completed = isolated
    write_new = live.write_new

    def fail_reservation_checkpoint(path, data):
        if path.name == "concept-reservation.json":
            raise OSError("fictional checkpoint failure before HTTP")
        return write_new(path, data)

    monkeypatch.setattr(live, "write_new", fail_reservation_checkpoint)
    result = execute(output)
    completed.assert_not_called()
    assert result["paid_attempts"] == result["request_attempts"] == 0
    assert result["possible_request_attempts"] == result["reserved_attempts"] == 1
    assert result["recorded_response_attempts"] == 0 and result["status"] == "incomplete"
    assert result["conservative_budget_charge_eur"] == "1.5368192"


def test_settled_response_then_diagnostic_checkpoint_failure_has_one_request(isolated, monkeypatch):
    output, completed = isolated
    write_new = live.write_new

    def fail_diagnostic_checkpoint(path, data):
        if path.name == "concept-diagnostic.json":
            raise OSError("fictional diagnostic checkpoint failure")
        return write_new(path, data)

    monkeypatch.setattr(live, "write_new", fail_diagnostic_checkpoint)
    result = execute(output)
    assert completed.call_count == 1
    assert result["request_attempts"] == result["paid_attempts"] == result["recorded_response_attempts"] == 1
    assert result["status"] == "incomplete" and result["last_saved_state"] == "created"
    ledger = [json.loads(line) for line in live.LEDGER.read_text(encoding="utf-8").splitlines()]
    assert [event["kind"] for event in ledger] == ["reservation", "settlement"]
    assert result["conservative_budget_charge_eur"] == "0.00098"
