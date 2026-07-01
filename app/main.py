from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="Algo Trading API")

app.include_router(router)