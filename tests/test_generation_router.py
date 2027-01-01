from types import SimpleNamespace

from src.generation import router


def test_groq_request_uses_one_bounded_attempt(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
            )

    class FakeGroq:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(router, "Groq", FakeGroq)
    monkeypatch.setattr(router.settings, "groq_api_key", "test-key")
    monkeypatch.setattr(router.settings, "generation_timeout_seconds", 7.5)

    assert router._generate_with_groq([{"role": "user", "content": "hello"}]) == "answer"
    assert captured["client"]["timeout"] == 7.5
    assert captured["client"]["max_retries"] == 0
