import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hankeluotsi.config import CONCEPT_MAX_TOKENS, DEFAULT_MODEL, get_default_config
from hankeluotsi.llm_client import LLMClient
from hankeluotsi.prompts import build_prompt, prompt_version_for_stage
from hankeluotsi.schemas import ProjectIdea


def test_default_config_uses_local_lm_studio():
    config = get_default_config()

    assert config.base_url == "http://127.0.0.1:1234/v1"
    assert config.default_model == DEFAULT_MODEL
    assert config.stage_to_model == {
        "concept": DEFAULT_MODEL,
        "draft": DEFAULT_MODEL,
        "review": DEFAULT_MODEL,
    }


def test_prompt_version_and_context_are_used_for_each_stage():
    prompt = build_prompt("concept", "Test idea for a digital skills project")

    assert prompt_version_for_stage("concept") == "concept_v2"
    assert "concept_v2" in prompt
    assert "Test idea for a digital skills project" in prompt


def test_generate_success_parses_json_and_validates_pydantic_model():
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                message=SimpleNamespace(
                                    content=json.dumps(
                                        {
                                            "title": "Digital practice labs",
                                            "development_need": "Small arts groups need support with digital practice.",
                                            "target_groups": ["Arts staff and volunteers"],
                                            "expected_change": "Participants will use one new digital tool.",
                                            "geography": "Western Finland",
                                            "partners": ["Fictional arts network"],
                                            "funding_context": "Illustrative local co-operation idea",
                                        }
                                    )
                                ),
                            )
                        ]
                    )
                )
            )
        )
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        client = LLMClient()
        result = client.generate("concept", "Digital skills project idea", response_model=ProjectIdea)

    assert result.model == DEFAULT_MODEL
    assert result.prompt_version == "concept_v2"
    assert result.finish_reason == "stop"
    assert result.truncated is False
    assert result.response_time_seconds >= 0
    assert isinstance(result.data, ProjectIdea)
    assert result.data.title == "Digital practice labs"


def test_generate_records_unknown_finish_reason_after_validating_json():
    payload = {
        "title": "Fictional project",
        "development_need": "Need",
        "target_groups": ["Group A"],
        "expected_change": "Change",
        "geography": "Finland",
    }
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content=json.dumps(payload))
                            )
                        ]
                    )
                )
            )
        )
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        result = LLMClient().generate("concept", "Test idea", response_model=ProjectIdea)

    assert result.finish_reason == "unknown"
    assert result.truncated is False
    assert result.incomplete_output is True
    assert isinstance(result.data, ProjectIdea)


def test_generate_retries_once_and_records_truncation_metadata():
    payload = {
        "title": "Fictional project",
        "development_need": "Need",
        "target_groups": ["Group A"],
        "expected_change": "Change",
        "geography": "Finland",
    }
    truncated_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content=json.dumps(payload)),
            )
        ]
    )
    mock_create = Mock(side_effect=[truncated_response, truncated_response])
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        with pytest.raises(ValueError, match="truncated response") as error:
            LLMClient().generate("concept", "Test idea", response_model=ProjectIdea)

    assert mock_create.call_count == 2
    assert error.value.stage == "concept"
    assert error.value.model == DEFAULT_MODEL
    assert error.value.prompt_version == "concept_v2"
    assert error.value.finish_reason == "length"
    assert error.value.truncated is True
    assert error.value.response_time_seconds >= 0


def test_generate_raises_on_empty_response():
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="  "))]
                    )
                )
            )
        )
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        client = LLMClient()
        with pytest.raises(ValueError, match="empty response"):
            client.generate("concept", "Test idea", response_model=ProjectIdea)


def test_generate_raises_on_malformed_json():
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="{not valid json}"))]
                    )
                )
            )
        )
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        client = LLMClient()
        with pytest.raises(ValueError, match="JSON"):
            client.generate("concept", "Test idea", response_model=ProjectIdea)


def test_generate_rejects_malformed_json_without_response_model():
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                message=SimpleNamespace(content="not json"),
                            )
                        ]
                    )
                )
            )
        )
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        with pytest.raises(ValueError, match="Malformed JSON"):
            LLMClient().generate("concept", "Test idea")


def test_generate_raises_on_schema_validation_error():
    payload = {
        "title": "Fictional project",
        "development_need": "Need",
        "target_groups": [],
        "expected_change": "Change",
        "geography": "Finland",
        "partners": ["Partner A"],
    }
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
                    )
                )
            )
        )
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        client = LLMClient()
        with pytest.raises(ValueError, match="validation"):
            client.generate("concept", "Test idea", response_model=ProjectIdea)


def test_generate_retries_once_on_validation_mismatch():
    first_payload = {
        "title": "bad",
        "development_need": "Need",
        "target_groups": [],
        "expected_change": "Change",
        "geography": "Finland",
    }
    second_payload = {
        "title": "Good project",
        "development_need": "Need",
        "target_groups": ["Group A"],
        "expected_change": "Change",
        "geography": "Finland",
    }

    mock_create = Mock(
        side_effect=[
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(first_payload)))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(second_payload)))]
            ),
        ]
    )
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
    )

    with patch("hankeluotsi.llm_client.OpenAI", return_value=mock_client):
        client = LLMClient()
        result = client.generate("concept", "Test idea", response_model=ProjectIdea)

    assert mock_create.call_count == 2
    assert result.data.title == "Good project"


def test_local_call_uses_timeout_and_json_schema_format():
    mock_create = Mock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "title": "Small project",
                                "development_need": "Need",
                                "target_groups": ["Group A"],
                                "expected_change": "Change",
                                "geography": "Finland",
                            }
                        )
                    )
                )
            ]
        )
    )
    with patch("hankeluotsi.llm_client.OpenAI") as mock_openai:
        mock_openai.return_value = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
        )
        client = LLMClient(timeout_seconds=30)
        client.generate("concept", "Test idea", response_model=ProjectIdea)

    _, kwargs = mock_openai.call_args
    assert kwargs["base_url"] == "http://127.0.0.1:1234/v1"
    assert kwargs["api_key"] == "not-needed"
    assert kwargs["max_retries"] == 0
    assert mock_create.call_args.kwargs["reasoning_effort"] == "none"
    assert mock_create.call_args.kwargs["max_tokens"] == CONCEPT_MAX_TOKENS == 1024
    assert mock_create.call_args.kwargs["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("reasoning_text,reasoning_tokens", [("Thinking", 0), ("", 7)])
def test_concept_rejects_active_reasoning_even_with_valid_complete_json(reasoning_text, reasoning_tokens):
    from hankeluotsi.llm_client import GenerationError

    payload = dict(title="Fictional pilot", development_need="Need", target_groups=["Artists"],
                   expected_change="Test a workflow", geography="Northern Finland")
    create = Mock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content=json.dumps(payload), reasoning_content=reasoning_text))],
        usage=SimpleNamespace(completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens))))
    with patch("hankeluotsi.llm_client.OpenAI", return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)))):
        with pytest.raises(GenerationError, match="thinking remained active") as error:
            LLMClient().generate("concept", "Fictional idea", ProjectIdea, max_attempts=1)
    assert error.value.incomplete_output and error.value.pydantic_valid
    assert create.call_count == 1


@pytest.mark.parametrize("stage", ["draft", "review"])
def test_legacy_benchmark_stages_keep_their_existing_request_budget(stage):
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content='{"example": "data"}'))]))
    with patch("hankeluotsi.llm_client.OpenAI", return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)))):
        LLMClient().generate(stage, "Fictional data", max_attempts=1)
    assert create.call_args.kwargs["max_tokens"] == 512
    assert "reasoning_effort" not in create.call_args.kwargs


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_finnish_concept_wire_request_disables_thinking_and_keeps_a_single_bounded_attempt(finish):
    import httpx2
    from openai import OpenAI
    from hankeluotsi.llm_client import GenerationError
    from hankeluotsi.prompts import concept_generation_input
    from hankeluotsi.schemas import ConceptPaper

    idea = ProjectIdea(title="LuovaAI: kuvitteellinen testi", development_need="Luovat yrittäjät harjoittelevat tekoälyä.",
        target_groups=["Kuvitteelliset käsityöyrittäjät"], expected_change="Osallistujat osoittavat yhden uuden taidon.",
        geography="Kuvitteellinen Pohjois-Suomi")
    payload = dict(background_need="Kuvitteelliset yrittäjät tarvitsevat ohjattua harjoittelua.",
        objectives=[dict(id="O1", description="Osallistujat osoittavat uuden taidon.")],
        target_groups=["Kuvitteelliset käsityöyrittäjät"],
        preliminary_activities=[dict(id="A1", description="Ohjattu työpaja.", objective_ids=["O1"])],
        expected_results=[dict(id="R1", description="Osallistujat tuottavat harjoitustekstin.", activity_ids=["A1"])],
        proposed_indicators=[dict(id="I1", description="Hyväksyttyjen näyttöjen määrä.", result_ids=["R1"],
            measurement_method="Kouluttajan tarkistuslista työpajan lopussa.")], assumptions=[], open_questions=["Kuka ohjaa työpajan?"])
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        assert request.url.path == "/v1/chat/completions"
        assert body["max_tokens"] == 1024 and body["reasoning_effort"] == "none"
        assert "text fields in Finnish" in body["messages"][1]["content"]
        assert "exactly one objective (O1)" in body["messages"][1]["content"]
        assert "one short sentence" in body["messages"][1]["content"]
        assert "Do not translate keys or IDs" in body["messages"][1]["content"]
        schema = body["response_format"]["json_schema"]["schema"]
        assert "background_need" in schema["properties"] and "objectives" in schema["properties"]
        return httpx2.Response(200, json={"model": "qwen3.5-4b", "choices": [{
            "finish_reason": finish, "message": {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 600, "completion_tokens": 1024 if finish == "length" else 700,
                "total_tokens": 1624 if finish == "length" else 1300, "completion_tokens_details": {"reasoning_tokens": 0}}})

    with OpenAI(api_key="not-needed", base_url="http://127.0.0.1:1234/v1", max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(respond), trust_env=False)) as sdk:
        with patch.object(LLMClient, "_openai_client", return_value=sdk):
            if finish == "length":
                # Even complete, schema-valid JSON must be rejected after truncation.
                with pytest.raises(GenerationError, match="max_tokens=1024") as error:
                    LLMClient().generate("concept", concept_generation_input(idea, "fi"), ConceptPaper, max_attempts=1)
                assert error.value.truncated and error.value.pydantic_valid
                assert "completion_tokens=1024" in str(error.value) and "reasoning_tokens=0" in str(error.value)
            else:
                result = LLMClient().generate("concept", concept_generation_input(idea, "fi"), ConceptPaper, max_attempts=1)
                assert result.data.model_dump() == ConceptPaper.model_validate(payload).model_dump()
                assert result.finish_reason == "stop" and not result.incomplete_output
    assert len(calls) == 1


def test_truncation_diagnostics_do_not_echo_untrusted_usage_fields():
    from hankeluotsi.llm_client import GenerationError

    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="length", message=SimpleNamespace(content='{"example":"data"}'))],
        usage=SimpleNamespace(completion_tokens="untrusted-counter-value",
            completion_tokens_details=SimpleNamespace(reasoning_tokens=-1))))
    with patch("hankeluotsi.llm_client.OpenAI", return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)))):
        with pytest.raises(GenerationError) as error:
            LLMClient().generate("concept", "Kuvitteellinen testi", max_attempts=1)
    assert "max_tokens=1024" in str(error.value)
    assert "untrusted-counter-value" not in str(error.value)
    assert "completion_tokens=" not in str(error.value) and "reasoning_tokens=" not in str(error.value)
