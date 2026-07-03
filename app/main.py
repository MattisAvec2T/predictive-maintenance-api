from contextlib import asynccontextmanager

from app.config import create_app
from app.error_handler import add_error_handlers
from app.routes.health import health_router
from app.routes.models import models_router
from app.routes.predict import predict_router
from app.services.model_service import model_service


@asynccontextmanager
async def lifespan(app):
    try:
        model_service.load()
    except FileNotFoundError:
        pass  # modèles absents au démarrage (avant entraînement via scripts/train.py)
    yield


app = create_app(lifespan=lifespan)

add_error_handlers(app)

app.include_router(health_router)
app.include_router(predict_router)
app.include_router(models_router)
