"""Telegram control plane.

Chosen over a web dashboard because the requirement was "works when my computer
is off". A phone always has Telegram, it needs no inbound port on the VM, no
TLS certificate and no authentication of its own, and it reaches India
reliably.

Talks to the Bot API over plain HTTP rather than pulling in a bot framework:
the surface used here is two endpoints, and a dependency that ships its own
event loop would fight the agent's.

Only ``telegram_chat_id`` may issue commands. Anyone can find a bot by its
username, so without that check ``/halt`` would be a stranger's button.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import httpx
import structlog

log = structlog.get_logger(__name__)

API = "https://api.telegram.org"
CommandHandler = Callable[[list[str]], Awaitable[str]]


class TelegramControl:
    def __init__(self, token: str, chat_id: str, timeout: float = 30.0) -> None:
        self._token = token
        self._chat_id = str(chat_id)
        self._client = httpx.AsyncClient(base_url=f"{API}/bot{token}", timeout=timeout + 10)
        self._handlers: dict[str, CommandHandler] = {}
        self._offset: int | None = None
        self._poll_timeout = int(timeout)
        self.enabled = bool(token and chat_id)

    def command(self, name: str) -> Callable[[CommandHandler], CommandHandler]:
        def register(fn: CommandHandler) -> CommandHandler:
            self._handlers[name] = fn
            return fn

        return register

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_me(self) -> dict:
        """Verify the bot token. Raises if Telegram rejects it."""
        resp = await self._client.get("/getMe")
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram rejected the token: {payload}")
        return payload["result"]

    async def send(self, text: str, markdown: bool = True) -> None:
        """Best effort. A failed notification must never take the agent down."""
        if not self.enabled:
            log.info("telegram.disabled", preview=text[:120])
            return
        for chunk in _split(text):
            try:
                await self._client.post(
                    "/sendMessage",
                    json={
                        "chat_id": self._chat_id,
                        "text": chunk,
                        "parse_mode": "Markdown" if markdown else None,
                        "disable_web_page_preview": True,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("telegram.send_failed", error=str(exc))
                return

    async def poll_forever(self) -> None:
        if not self.enabled:
            return
        while True:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("telegram.poll_failed", error=str(exc))
                await asyncio.sleep(5)

    async def _poll_once(self) -> None:
        params: dict[str, object] = {"timeout": self._poll_timeout}
        if self._offset is not None:
            params["offset"] = self._offset
        resp = await self._client.get("/getUpdates", params=params)
        resp.raise_for_status()
        for update in resp.json().get("result", []):
            self._offset = update["update_id"] + 1
            await self._dispatch(update)

    async def _dispatch(self, update: dict) -> None:
        message = update.get("message") or update.get("edited_message") or {}
        text = (message.get("text") or "").strip()
        sender_chat = str(message.get("chat", {}).get("id", ""))
        if not text.startswith("/"):
            return
        if sender_chat != self._chat_id:
            log.warning("telegram.unauthorised", chat_id=sender_chat)
            return

        parts = text.split()
        # Group chats deliver commands as /halt@botname.
        name = parts[0].lstrip("/").split("@")[0].lower()
        handler = self._handlers.get(name)
        if handler is None:
            await self.send(
                f"Unknown command `{name}`. Try: "
                + ", ".join(f"`/{k}`" for k in sorted(self._handlers))
            )
            return
        try:
            reply = await handler(parts[1:])
        except Exception as exc:  # noqa: BLE001
            log.exception("telegram.handler_failed", command=name)
            reply = f"`{name}` failed: {exc}"
        if reply:
            await self.send(reply)


# Telegram rejects messages over 4096 characters.
_LIMIT = 3_900


def _split(text: str) -> list[str]:
    if len(text) <= _LIMIT:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines(keepends=True):
        if size + len(line) > _LIMIT and current:
            chunks.append("".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line)
    if current:
        chunks.append("".join(current))
    return chunks
