from fastapi import WebSocket


class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}

    @property
    def connection_count(self) -> int:
        return len(self.active_connections)

    @property
    def connection_ids(self) -> list[str]:
        return list(self.active_connections.keys())

    async def connect(self, websocket: WebSocket, client_id: str) -> str:
        await websocket.accept()
        self.active_connections[client_id] = websocket
        return client_id

    def disconnect(self, client_id: str) -> None:
        self.active_connections.pop(client_id, None)

    async def send_message(self, message: dict, client_id: str) -> bool:
        ws = self.active_connections.get(client_id)
        if ws:
            await ws.send_json(message)
            return True
        return False

    async def broadcast(self, message: dict) -> int:
        for ws in self.active_connections.values():
            await ws.send_json(message)
        return len(self.active_connections)
