# SPDX-License-Identifier: Apache-2.0
"""Core's API server over the whole-file model on the CPU, with the frontend.

The parts are core's own and in the order of ``build_and_serve``: the argument
parser, ``AsyncLLM`` with its engine core in a second process, ``build_app``
(which loads the endpoint plugins that ``VLLM_PLUGINS`` names and that pass
core's task gate), ``init_app_state`` and the app's lifespan. Only the executor
is a stand-in (``support.whole_file_engine``) and requests reach the app
without a socket; the frontend's gRPC listener has a real port."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any
from unittest import mock

from support import whole_file_engine as e

MODEL = "parakeet"
PREFIX = "/plugins/riva/v1"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _on_the_cpu(config: Any) -> None:
    """Core's parser builds each default, and no platform names a device."""
    config.device_type = "cpu"


def parse_args(model_dir: Path, *extra: str) -> Any:
    from vllm.config import DeviceConfig
    from vllm.entrypoints.common.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE

    with mock.patch.object(DeviceConfig, "__post_init__", _on_the_cpu):
        parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            str(model_dir),
            "--served-model-name",
            MODEL,
            "--config-format",
            "parakeet_unified",
            "--tokenizer-mode",
            "parakeet_unified",
            "--hf-overrides",
            json.dumps({"architectures": [WHOLE_FILE_ARCHITECTURE]}),
            *extra,
        ]
    )
    validate_parsed_serve_args(args)
    return args


class Server:
    """A started server; its event loop runs on a thread of its own."""

    def __init__(
        self, model_dir: Path, frontend: dict[str, Any] | None = None, **settings: Any
    ) -> None:
        self.args = parse_args(model_dir)
        self.address = f"127.0.0.1:{free_port()}"
        config = e.build_config(model_dir, async_scheduling=True, **settings)
        config.model_config.served_model_name = MODEL
        config.shutdown_timeout = 10
        config.additional_config = {
            "riva_frontend": {"grpc_bind": self.address, **(frontend or {})}
        }
        self.config = config
        self.app: Any = None
        self.engine: Any = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        try:
            self.run(self._start(), timeout=300)
        except BaseException:
            self.close()
            raise

    def run(self, work: Coroutine[Any, Any, Any], timeout: float = 120) -> Any:
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(timeout)

    async def _start(self) -> None:
        from vllm.entrypoints.launchers.api_server.app_state import init_app_state
        from vllm.entrypoints.launchers.app import build_app
        from vllm.v1.engine.async_llm import AsyncLLM

        self.engine = AsyncLLM.from_vllm_config(self.config, disable_log_stats=True)
        self.tasks = await self.engine.get_supported_tasks()
        app = build_app(self.args, self.tasks, self.engine.model_config)
        self._lifespan = app.router.lifespan_context(app)
        await init_app_state(self.engine, app.state, self.args, self.tasks)
        await self._lifespan.__aenter__()
        self.app = app

    @property
    def plugins(self) -> list[str]:
        return [plugin.name for plugin in self.app.state.endpoint_plugins]

    def close(self) -> None:
        async def end() -> None:
            if self.app is not None:
                await self._lifespan.__aexit__(None, None, None)

        try:
            self.run(end())
        finally:
            if self.engine is not None:
                self.engine.shutdown(timeout=10)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)

    # ---------------------------------------------------------- requests

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        import httpx

        async def send() -> Any:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://server", timeout=120
            ) as client:
                return await client.request(method, path, **kwargs)

        return self.run(send())

    def websocket(self, path: str) -> list[dict[str, Any]]:
        """Connect, send nothing and return what the server sent until it
        closed."""
        path, _, query = path.partition("?")
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": query.encode(),
            "headers": [(b"host", b"server")],
            "client": ("127.0.0.1", 1),
            "server": ("server", 80),
            "subprotocols": [],
        }
        sent: list[dict[str, Any]] = []

        async def exchange() -> None:
            inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            inbox.put_nowait({"type": "websocket.connect"})

            async def send(message: dict[str, Any]) -> None:
                sent.append(message)

            await asyncio.wait_for(self.app(scope, inbox.get, send), 30)

        self.run(exchange())
        return sent


__all__ = ["MODEL", "PREFIX", "Server", "free_port", "parse_args"]
