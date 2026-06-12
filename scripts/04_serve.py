"""Launch the FastAPI service (warms up the system on startup)."""
import _bootstrap  # noqa: F401

import uvicorn

from jobrec.config import CFG

if __name__ == "__main__":
    uvicorn.run("jobrec.serve.api:app", host=CFG.serve["host"],
                port=CFG.serve["port"], reload=False)
