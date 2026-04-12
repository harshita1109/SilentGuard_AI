from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.websocket_manager import ConnectionManager


class TestConnectionManager:
    @pytest.fixture
    def manager(self) -> ConnectionManager:
        return ConnectionManager()

    @pytest.fixture
    def mock_websocket(self) -> MagicMock:
        ws = MagicMock()
        ws.accept = AsyncMock()
        ws.send_json = AsyncMock()
        ws.close = AsyncMock()
        return ws

    @pytest.mark.asyncio
    async def test_connect(self, manager: ConnectionManager, mock_websocket: MagicMock) -> None:
        client_id = await manager.connect(mock_websocket, "test_client")
        assert client_id == "test_client"
        assert manager.connection_count == 1

    @pytest.mark.asyncio
    async def test_disconnect(self, manager: ConnectionManager, mock_websocket: MagicMock) -> None:
        await manager.connect(mock_websocket, "test_client")
        assert manager.connection_count == 1

        manager.disconnect("test_client")
        assert manager.connection_count == 0

    @pytest.mark.asyncio
    async def test_send_message_success(
        self, manager: ConnectionManager, mock_websocket: MagicMock
    ) -> None:
        await manager.connect(mock_websocket, "test_client")
        result = await manager.send_message({"status": "ok"}, "test_client")
        assert result is True
        mock_websocket.send_json.assert_called_once_with({"status": "ok"})

    @pytest.mark.asyncio
    async def test_send_message_unknown_client(self, manager: ConnectionManager) -> None:
        result = await manager.send_message({"status": "ok"}, "unknown_client")
        assert result is False

    @pytest.mark.asyncio
    async def test_broadcast(self, manager: ConnectionManager, mock_websocket: MagicMock) -> None:
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_json = AsyncMock()
        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_json = AsyncMock()

        await manager.connect(ws1, "client1")
        await manager.connect(ws2, "client2")

        count = await manager.broadcast({"message": "hello"})
        assert count == 2

    def test_connection_ids(self, manager: ConnectionManager) -> None:
        assert manager.connection_ids == []
