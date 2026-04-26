from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.src.core.websocket_manager import ConnectionManager

router = APIRouter()
ws_manager = ConnectionManager()


def set_monitor_service(service) -> None:
    pass


@router.websocket("/ws/monitor")
async def websocket_endpoint(websocket: WebSocket):
    client_id = websocket.query_params.get("client_id", "default")
    await ws_manager.connect(websocket, client_id)
    try:
        while True:
            await websocket.receive_json()
            await websocket.send_json({"status": "received"})
    except WebSocketDisconnect:
        ws_manager.disconnect(client_id)
