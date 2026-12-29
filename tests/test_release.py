import json
from types import SimpleNamespace

import numpy as np
import pytest
import requests

from run import ExampleProposer, demo
from sr_cert import Task, solve, split
from sr_cert.llm import ChatClient, LLMResponseError
from sr_cert.propose import parse_proposal_json


def test_split_and_demo():
    fit, validation, holdout = split(4000)
    assert tuple(map(len, (fit, validation, holdout))) == (2560, 640, 800)
    assert np.array_equal(np.sort(np.concatenate([fit, validation, holdout])), np.arange(4000))
    result = demo()
    assert result["decision"] == "certify_function"
    assert result["holdout_rho"] <= 1 and result["tokens"] == 0


def test_holdout_changes_decision_not_proposal():
    values = np.random.default_rng(42).uniform(-2, 2, 128)
    task = Task.from_arrays("quartic", {"x": values}, 2 * values**4 - values + 1)
    prompts = []

    class Capture(ExampleProposer):
        def chat(self, messages, archive, tag, deadline):
            prompts.append(messages)
            return super().chat(messages, archive, tag, deadline)

    settings = dict(client=Capture(), rounds=1, table_kind="none", use_prior_transforms=False)
    original, accepted = solve(task, **settings)
    task.y[task.cert] += 1
    changed, rejected = solve(task, **settings)
    assert prompts[0] == prompts[1] and changed == original
    assert accepted["function_verdict"] == "certify_function"
    assert rejected["function_verdict"] == "abstain: failed held-out cert check"


def test_proposal_language():
    task = Task.from_arrays("linear", {"x": np.arange(10)}, np.arange(10))
    reply = {"terms": [{"term": "sin(k1*x)", "params": {"k1": [1, 3]}}, {"term": "x.dtype"}],
             "transforms": [{"expr": "y + x", "inverse": "z - x"}]}
    proposal = parse_proposal_json(json.dumps(reply), task, "test")
    assert len(proposal.terms) == len(proposal.transforms) == len(proposal.parse_errors) == 1


def test_budget_and_transport(monkeypatch):
    monkeypatch.setenv("SR_CERT_CHAT_URL", "https://example.invalid/chat")
    monkeypatch.setenv("SR_CERT_API_KEY", "test")
    calls = []

    def respond(url, **options):
        calls.append(options["json"])
        body = {"choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(requests, "post", respond)
    client = ChatClient("example", "high", 8000)
    client.encoding = SimpleNamespace(encode=lambda text, **options: [1])
    client.budget = 8260
    assert client.chat([])[1]["total_tokens"] == 12
    with pytest.raises(LLMResponseError, match="token_budget_exhausted"):
        client.chat([])
    assert len(calls) == 1 and calls[0]["max_tokens"] == 8000
