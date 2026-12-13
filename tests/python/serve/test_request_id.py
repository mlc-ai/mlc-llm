"""Tests for the engine request ids used by the OpenAI-compatible server."""

import asyncio

import fastapi
import pytest
from fastapi.testclient import TestClient

from mlc_llm.protocol import openai_api_protocol
from mlc_llm.protocol.generation_config import GenerationConfig
from mlc_llm.serve import engine, engine_base
from mlc_llm.serve.entrypoints import microserving_entrypoints, openai_entrypoints
from mlc_llm.serve.server import ServerContext

# test category "unittest"
pytestmark = [pytest.mark.unittest]


class RecordingEngine:
    """Stand-in for AsyncMLCEngine that records the request id of every call."""

    def __init__(self):
        self.request_ids = []

    async def _handle_chat_completion(self, request, request_id, **kwargs):
        self.request_ids.append(request_id)
        yield openai_api_protocol.ChatCompletionStreamResponse(
            id=request_id,
            choices=[
                openai_api_protocol.ChatCompletionStreamResponseChoice(
                    finish_reason="stop",
                    delta=openai_api_protocol.ChatCompletionMessage(role="assistant", content="a"),
                )
            ],
            model=request.model,
            system_fingerprint="",
        )

    async def _handle_completion(self, request, request_id, **kwargs):
        self.request_ids.append(request_id)
        yield openai_api_protocol.CompletionResponse(
            id=request_id,
            choices=[openai_api_protocol.CompletionResponseChoice(finish_reason="stop", text="a")],
            model=request.model,
        )

    def terminate(self):
        pass


@pytest.fixture
def server():
    app = fastapi.FastAPI()
    app.include_router(openai_entrypoints.app)
    app.include_router(microserving_entrypoints.app)
    recording_engine = RecordingEngine()
    with ServerContext() as server_context:
        server_context.add_model("model", recording_engine)
        yield TestClient(app), recording_engine


@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/completions", {"prompt": "hi"}),
    ],
)
def test_same_user_gets_distinct_request_ids(server, path, body):
    client, recording_engine = server
    body = {"model": "model", "user": "user-1234", **body}
    response_ids = [client.post(path, json=body).json()["id"] for _ in range(2)]

    assert len(set(recording_engine.request_ids)) == 2
    assert "user-1234" not in recording_engine.request_ids
    assert response_ids == recording_engine.request_ids


def test_microserving_keeps_router_request_id(server):
    client, recording_engine = server
    # The router serves microserving requests with debug config enabled.
    ServerContext.current().enable_debug = True
    body = {
        "model": "model",
        "prompt": [1, 2, 3],
        "user": "router-request-0",
        "begin": 0,
        "debug_config": {},
    }
    client.post("/microserving/start_generate", json=body)

    assert recording_engine.request_ids == ["router-request-0"]


def test_duplicate_request_id_keeps_running_request(monkeypatch):
    monkeypatch.setattr(engine, "TextStreamer", lambda tokenizer: None)
    aborted = []
    async_engine = object.__new__(engine.AsyncMLCEngine)
    async_engine._terminated = False
    async_engine.tokenizer = None
    async_engine.state = engine_base.EngineState(enable_tracing=False)
    async_engine._ffi = {
        "create_request": lambda request_id, data, config: request_id,
        "add_request": lambda request: None,
        "abort_request": aborted.append,
        "exit_background_loop": lambda: None,
    }

    async def run():
        first = async_engine._generate("first", GenerationConfig(), "request-0")
        first_output = asyncio.ensure_future(first.__anext__())
        await asyncio.sleep(0)

        second = async_engine._generate("second", GenerationConfig(), "request-0")
        with pytest.raises(RuntimeError, match="already exists"):
            await second.__anext__()

        assert aborted == []
        stream, _ = async_engine.state.async_streamers["request-0"]
        output = engine_base.CallbackStreamOutput(
            delta_text="a",
            delta_logprob_json_strs=None,
            finish_reason="stop",
            request_final_usage_json_str=None,
        )
        stream.push([output])
        assert await asyncio.wait_for(first_output, timeout=5) == [output]
        await first.aclose()

    asyncio.run(run())
