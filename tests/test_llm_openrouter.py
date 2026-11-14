"""Checks the OpenRouter/Llama integration against a local fake OpenAI-compatible
server (so it runs offline). It verifies the request we send: URL, API key header,
model id, messages; and the fallback when a model is unavailable."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from src import config, llm
from src.graph import ask, build_graph

SEEN = []          # requests received by the fake server


class FakeOpenRouter(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"),
                     "title": self.headers.get("X-Title"), "body": body})
        if body["model"] == "removed/model:free":                      # simulate a rotated-away model
            self.send_response(404); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "No endpoints found", "code": 404}}).encode())
            return
        is_classify = "You route questions" in body["messages"][0]["content"]
        text = "stats" if is_classify else "Scripted Llama answer: the claim is Approved."
        out = {"id": "gen-1", "object": "chat.completion", "created": 0, "model": body["model"],
               "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(out).encode())


@pytest.fixture()
def fake_openrouter(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOpenRouter)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    SEEN.clear()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    monkeypatch.setattr(config, "OPENROUTER_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
    monkeypatch.setattr(config, "OPENROUTER_FALLBACK_MODELS", ["openrouter/free"])
    llm.get_llm.cache_clear()
    yield
    llm.get_llm.cache_clear()
    server.shutdown()


def test_request_shape(fake_openrouter):
    out = llm.call_llm(llm.get_llm(), "SYSTEM RULES", "USER QUESTION")
    assert "Scripted Llama answer" in out
    req = SEEN[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer sk-or-test-key"
    assert req["title"] == config.OPENROUTER_APP_NAME
    assert req["body"]["model"] == "meta-llama/llama-3.3-70b-instruct:free"
    assert [m["role"] for m in req["body"]["messages"]] == ["system", "user"]
    assert req["body"]["messages"][0]["content"] == "SYSTEM RULES"
    assert req["body"]["temperature"] == 0


def test_llm_name_reports_model(fake_openrouter):
    assert llm.llm_name() == "openrouter:meta-llama/llama-3.3-70b-instruct:free"


def test_falls_back_when_model_is_removed(fake_openrouter, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "removed/model:free")
    llm.get_llm.cache_clear()
    out = llm.call_llm(llm.get_llm(), "s", "u")
    assert "Scripted Llama answer" in out
    assert [r["body"]["model"] for r in SEEN] == ["removed/model:free", "openrouter/free"]


def test_all_models_failing_raises(fake_openrouter, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "removed/model:free")
    monkeypatch.setattr(config, "OPENROUTER_FALLBACK_MODELS", [])
    llm.get_llm.cache_clear()
    with pytest.raises(RuntimeError, match="all OpenRouter models failed"):
        llm.call_llm(llm.get_llm(), "s", "u")


def test_full_workflow_with_llama_answer(fake_openrouter):
    r = ask("What is the status of claim CLM300210?", graph=build_graph(llm.get_llm()))
    assert "Scripted Llama answer" in r["answer"] and "Sources:" in r["answer"]
    assert "LLM answer" in " ".join(r["trace"])
    sent = SEEN[-1]["body"]["messages"][1]["content"]
    assert "CLM300210" in sent and "DATABASE FACTS" in sent          # context really reached the model


def test_workflow_survives_llama_outage(fake_openrouter, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "removed/model:free")
    monkeypatch.setattr(config, "OPENROUTER_FALLBACK_MODELS", [])
    llm.get_llm.cache_clear()
    r = ask("What is the status of claim CLM300210?", graph=build_graph(llm.get_llm()))
    assert "status: Approved" in r["answer"] and "llm_failed" in r["warnings"]


def test_auto_mode_prefers_openrouter_then_none(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "auto")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    llm.get_llm.cache_clear()
    assert llm.llm_name().startswith("openrouter:")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    llm.get_llm.cache_clear()
    assert llm.llm_name() == "none (template answers)"
    llm.get_llm.cache_clear()
