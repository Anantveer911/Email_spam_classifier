import os
from flask import Flask
from flask_session import Session


def create_app() -> Flask:
    app = Flask(__name__)

    # Config
    app.secret_key = 'email-spam-classifier-super-secret-key-2024-xyz789abc123def456ghi789jkl012mno345pqr678stu901vwx234yz567'
    app.config['SESSION_TYPE'] = 'filesystem'

    # Initialize extensions
    Session(app)

    # Register blueprints
    from .routes.main import main_bp
    from .routes.auth import auth_bp
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)

    # Load ML models once at startup
    from .services.ml_service import load_models
    load_models()

    return app


