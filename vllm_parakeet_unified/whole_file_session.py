# SPDX-License-Identifier: Apache-2.0
"""The session factory of the whole-file mode: files only.

The frontend serves nothing without a session factory. This one names the
served locales and refuses every live stream. It declares no
``supports_transcribe_file``, so the frontend runs both of its file entries on
core's transcription service, which returns text without word times.
"""

from __future__ import annotations

from typing import Any

from vllm_nemotron_asr_streaming.locales import default_locale
from vllm_nemotron_asr_streaming.session.errors import SessionRefused

NO_LIVE_STREAMS = (
    "a live stream is not supported for this model: the server transcribes "
    "whole files; serve the model without the architectures override for live "
    "streams"
)


class WholeFileSessionFactory:
    """The frontend's view of a server that transcribes files."""

    def __init__(self, hf_config: Any) -> None:
        locales = dict(hf_config.prompt_dictionary)
        self.locales: frozenset[str] = frozenset(locales)
        self.default_locale: str | None = default_locale(locales)

    async def open(self, *, locale: str, **options: Any) -> Any:
        """Refuse the stream: no request reaches the engine."""
        del locale, options
        raise SessionRefused("live_stream", NO_LIVE_STREAMS)

    async def drain(self, deadline: float) -> list[BaseException]:
        """Nothing to wait for: no session exists."""
        del deadline
        return []

    def teardown_all(self) -> set[Any]:
        return set()
