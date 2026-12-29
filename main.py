from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anyio import to_thread
from fastapi import FastAPI

from routes.chat_router import router as chat_router
from routes.conversation_router import router as conversation_router
from routes.huggingface_router import router as huggingface_router
from routes.image_router import router as image_router
from routes.inference_router import OpenAIError, openai_error_handler, router as inference_router
from routes.library_router import router as library_router
from routes.model_download_router import router as model_download_router
from routes.runtime_router import router as runtime_router
from routes.saved_image_router import router as saved_image_router
from routes.sd_runtime_router import router as sd_runtime_router
from routes.server_router import router as server_router
from routes.system_router import router as system_router
from routes.tool_router import router as tool_router
from services.database import database
from services.hardware import hardware_service
from services.image_generation import image_generation_service
from services.inference_proxy import inference_proxy
from services.llama_servers import llama_server_service


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Now rather than on first use, so a database the app can't use stops it here.
    await to_thread.run_sync(database.open)
    hardware_service.preload()
    yield
    await inference_proxy.aclose()
    # First, so that no chat model it paused is started again.
    image_generation_service.shutdown()
    # A model left running would hold on to GPU memory after the app has gone.
    await to_thread.run_sync(llama_server_service.stop_all)
    await to_thread.run_sync(image_generation_service.wait_until_idle)
    database.close()


app = FastAPI(
    title="LocalAI",
    description=(
        "Find models on Hugging Face, see what this machine can run, download them, "
        "manage the runtimes that run them, and run them. Running models are served "
        "with an OpenAI-compatible API at /v1, which makes images too, and at /chat in "
        "conversations the app keeps."
    ),
    lifespan=lifespan,
)
app.add_exception_handler(OpenAIError, openai_error_handler)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(huggingface_router, prefix="/models", tags=["Hugging Face"])
app.include_router(model_download_router, prefix="/downloads", tags=["Model downloads"])
app.include_router(library_router, prefix="/library", tags=["Library"])
app.include_router(system_router, prefix="/system", tags=["System"])
app.include_router(runtime_router, prefix="/runtimes/llama.cpp", tags=["Runtimes"])
app.include_router(sd_runtime_router, prefix="/runtimes/stable-diffusion.cpp", tags=["Runtimes"])
app.include_router(server_router, prefix="/servers", tags=["Servers"])
app.include_router(inference_router, prefix="/v1", tags=["Inference"])
app.include_router(image_router, prefix="/v1", tags=["Images"])
app.include_router(chat_router, prefix="/chat", tags=["Conversations"])
app.include_router(tool_router, prefix="/tools", tags=["Conversations"])
app.include_router(conversation_router, prefix="/conversations", tags=["Conversations"])
app.include_router(saved_image_router, prefix="/images", tags=["Conversations"])


if __name__ == "__main__":
    import uvicorn

    # A client streaming a reply mustn't keep the app from stopping.
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, timeout_graceful_shutdown=5)
