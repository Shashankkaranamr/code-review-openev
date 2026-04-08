from typing import Optional
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from env.code_review_env import CodeReviewEnv
from models.schemas import Action

app = FastAPI(title="OpenEnv Code Review Server")

# Single-process benchmark server instance.
env = CodeReviewEnv()


class ResetRequest(BaseModel):
    task_id: Optional[str] = "easy_001"


@app.post("/reset")
async def reset(request: Optional[ResetRequest] = None):
    task_id = request.task_id if (request and request.task_id) else "easy_001"
    try:
        obs = env.reset(task_id)
        return {"observation": obs.model_dump(), "done": False}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/step")
async def step(action: Action):
    try:
        obs, reward, done, info = env.step(action)
        return {
            "observation": obs.model_dump(),
            "reward": reward,
            "done": done,
            "info": info,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/state")
async def state():
    return env.state()


@app.get("/health")
async def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
