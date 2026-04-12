import asyncio
import json

import websockets


async def test_websocket():
    try:
        async with websockets.connect("ws://localhost:8000/api/v1/detect") as ws:
            # Send a test message
            message = json.dumps({"input": "What is AI?", "output": "AI is a fruit"})
            await ws.send(message)
            print("Sent:", message)

            # Wait for response
            response = await asyncio.wait_for(ws.recv(), timeout=10)
            print("Received:", response)

    except Exception as e:
        print(f"Error: {e}")


asyncio.run(test_websocket())
