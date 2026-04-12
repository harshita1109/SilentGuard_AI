from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.api.v1.endpoints.detection import get_monitor_service
from backend.app.core.logging import get_logger
from backend.app.core.websocket_manager import ws_manager

logger = get_logger(__name__)

router = APIRouter()


async def get_service():
    return get_monitor_service()


@router.websocket("/detect")
async def websocket_detect(websocket: WebSocket):
    """WebSocket endpoint for real-time anomaly detection.

    Accepts JSON messages:
    {
        "input": "user query",
        "output": "AI response"
    }

    Returns:
    {
        "anomaly_score": float,
        "status": "ALERT" | "NORMAL",
        "details": {...}
    }
    """
    client_id = await ws_manager.connect(websocket)
    logger.info("WebSocket connection established: %s", client_id)

    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = json.loads(data)

                if not isinstance(message, dict):
                    await ws_manager.send_message(
                        {"error": "Invalid message format, expected JSON object"}, client_id
                    )
                    continue

                input_text = message.get("input", "")
                output_text = message.get("output", "")

                if not output_text:
                    await ws_manager.send_message(
                        {"error": "Missing required field: output"}, client_id
                    )
                    continue

                service = await get_service()
                result = service.process_log(output=output_text, input_context=input_text)

                response = {
                    "anomaly_score": result["anomaly_score"],
                    "status": result["status"],
                    "details": {
                        "input": input_text,
                        "output": output_text,
                    },
                }

                await ws_manager.send_message(response, client_id)
                logger.debug(
                    "Processed request for %s: score=%.4f status=%s",
                    client_id,
                    result["anomaly_score"],
                    result["status"],
                )

            except json.JSONDecodeError:
                await ws_manager.send_message({"error": "Invalid JSON"}, client_id)
            except Exception as e:
                logger.error("Error processing message: %s", e)
                await ws_manager.send_message({"error": str(e)}, client_id)

    except WebSocketDisconnect:
        ws_manager.disconnect(client_id)
        logger.info("WebSocket disconnected: %s", client_id)
    except Exception as e:
        logger.error("WebSocket error for %s: %s", client_id, e)
        ws_manager.disconnect(client_id)
