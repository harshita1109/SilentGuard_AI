from __future__ import annotations

from typing import Any

from fastapi import WebSocket

from backend.app.core.logging import get_logger

logger = get_logger(__name__)


class ConnectionManager:
    """Manages WebSocket connections for real-time anomaly detection."""

    def __init__(self) -> None:
        self.active_connections: dict[str, WebSocket] = {}
        self._connection_counter: int = 0

    async def connect(self, websocket: WebSocket, client_id: str | None = None) -> str:
        await websocket.accept()
        if client_id is None:
            client_id = f"client_{self._connection_counter}"
            self._connection_counter += 1

        self.active_connections[client_id] = websocket
        logger.info("WebSocket connected: %s (total: %d)", client_id, len(self.active_connections))
        return client_id

    def disconnect(self, client_id: str) -> None:
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(
                "WebSocket disconnected: %s (total: %d)", client_id, len(self.active_connections)
            )

    async def send_message(self, message: dict[str, Any], client_id: str) -> bool:
        if client_id not in self.active_connections:
            return False

        try:
            await self.active_connections[client_id].send_json(message)
            return True
        except Exception as e:
            logger.error("Failed to send message to %s: %s", client_id, e)
            return False

    async def broadcast(self, message: dict[str, Any]) -> int:
        """Send message to all connected clients."""
        sent_count = 0
        for client_id in list(self.active_connections.keys()):
            if await self.send_message(message, client_id):
                sent_count += 1
        return sent_count

    @property
    def connection_count(self) -> int:
        return len(self.active_connections)

    @property
    def connection_ids(self) -> list[str]:
        return list(self.active_connections.keys())


ws_manager = ConnectionManager()
