# app/main.py

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routes import homepage, generate, health
from app.startup import load_models_on_startup


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    """
    app = FastAPI(
        title="CIFAR-10 Model API",
        version="1.0",
        description="EBM + Diffusion + GAN Unified Image Generation API"
    )

    # ----------------------------------------------------
    # Static Files (for favicon.ico)
    # ----------------------------------------------------
    app.mount("/static", StaticFiles(directory="app/static"), name="static")

    # Serve favicon.ico explicitly
    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        return FileResponse("app/static/favicon.ico")

    # ----------------------------------------------------
    # Routers
    # ----------------------------------------------------
    app.include_router(homepage.router)
    app.include_router(generate.router)
    app.include_router(health.router)

    # ----------------------------------------------------
    # Startup: Load ML models
    # ----------------------------------------------------
    app.add_event_handler("startup", load_models_on_startup)

    return app


from fastapi.responses import FileResponse
app = create_app()
