"""Optional chat transport for a single search or grading job."""

import json
import math
import os
import time


class LLMResponseError(RuntimeError):
    """A paid response that cannot be used and must not trigger another request."""
    def __init__(self, reason, usage=None, finish_reason=None, details=None):
        super().__init__(reason)
        self.reason = reason
        self.usage = dict(usage or {})
        self.finish_reason = finish_reason
        self.details = list(details or [])


class ChatClient:
    def __init__(self, model, effort, output_limit, budget=None):
        self.url = os.environ.get("SR_CERT_CHAT_URL")
        self.key = os.environ.get("SR_CERT_API_KEY")
        if not self.url or not self.key:
            raise ValueError("Set SR_CERT_CHAT_URL and SR_CERT_API_KEY for online calls")
        self.model = model
        self.effort = effort
        self.output_limit = output_limit
        self.budget = budget
        self.spent = 0
        if budget is not None:
            import tiktoken

            self.encoding = tiktoken.get_encoding("o200k_base")

    def chat(self, messages, archive=None, tag=None, deadline=None):
        import requests

        if self.budget is not None:
            text = json.dumps({"messages": messages}, ensure_ascii=False, separators=(",", ":"))
            estimate = math.ceil(1.1 * len(self.encoding.encode(text, disallowed_special=()))) + 256
            if self.spent + estimate + self.output_limit > self.budget:
                raise LLMResponseError("token_budget_exhausted")
        timeout = min(180, deadline - time.monotonic()) if deadline is not None else 180
        if timeout <= 0:
            raise LLMResponseError("deadline_reached")
        payload = {"model": self.model, "messages": messages, "reasoning_effort": self.effort,
                   "max_tokens": self.output_limit}
        response = requests.post(self.url, json=payload, timeout=timeout, allow_redirects=False,
                                 headers={"Authorization": f"Bearer {self.key}"})
        response.raise_for_status()
        raw = response.json()
        usage = raw["usage"]
        if "total_tokens" not in usage:
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        self.spent += usage["total_tokens"]
        choice = raw["choices"][0]
        text = choice["message"].get("content")
        if not isinstance(text, str) or not text.strip() or choice.get("finish_reason") == "length":
            raise LLMResponseError("incomplete_response", usage, choice.get("finish_reason"))
        return text, usage
