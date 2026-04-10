from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from env_loader import load_environment
from simulator import AgentSimulator


class SimulationRequest(BaseModel):
    prompt: str = Field(min_length=1, description="Natural-language simulation scenario")
    model: str | None = Field(default=None, description="Optional Groq model override")
    ticks: int | None = Field(default=None, ge=1, le=240, description="Optional tick override")


class SimulationResponse(BaseModel):
    result: str


load_environment()
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

app = FastAPI(title="ScenarioLab API", version="1.0.0")

workspace_root = Path(__file__).resolve().parents[1]
frontend_dir = workspace_root / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/simulate", response_model=SimulationResponse)
async def simulate(payload: SimulationRequest) -> SimulationResponse:
    model = payload.model or DEFAULT_MODEL

    try:
        simulator = AgentSimulator(model=model)
        result = await simulator.run(payload.prompt, tick_override=payload.ticks)
    except RuntimeError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {err}") from err

    return SimulationResponse(result=result)


@app.post("/simulate/stream")
async def simulate_stream(payload: SimulationRequest) -> StreamingResponse:
    model = payload.model or DEFAULT_MODEL

    async def event_stream():
        queue: asyncio.Queue[dict[str, object] | None] = asyncio.Queue()

        async def emit(event: dict[str, object]) -> None:
            await queue.put(event)

        async def run_simulation() -> None:
            try:
                simulator = AgentSimulator(model=model)
                await simulator.run(
                    payload.prompt,
                    tick_override=payload.ticks,
                    progress_callback=emit,
                )
            except RuntimeError as err:
                await queue.put({"type": "error", "message": str(err), "status_code": 400})
            except Exception as err:
                await queue.put(
                    {
                        "type": "error",
                        "message": f"Simulation failed: {err}",
                        "status_code": 500,
                    }
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(run_simulation())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    index_file = frontend_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_file)
