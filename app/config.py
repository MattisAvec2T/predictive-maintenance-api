from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


def create_app(lifespan=None) -> FastAPI:
    app = FastAPI(
        title="API Maintenance Prédictive Industrielle",
        description=(
            "Service d'inférence pour la prédiction de panne dans les 24h "
            "(failure_within_24h) à partir des capteurs machine. "
            "Voir /docs pour la documentation interactive."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app
