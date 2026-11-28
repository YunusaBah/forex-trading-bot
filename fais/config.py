from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "production")
    data_dir: str = os.getenv("FAIS_DATA_DIR", "data")
    database_path: str = os.getenv("FAIS_DATABASE_PATH", "data/fais.sqlite3")
    database_url: str | None = os.getenv("DATABASE_URL")
    model_dir: str = os.getenv("FAIS_MODEL_DIR", os.path.join(os.getenv("FAIS_DATA_DIR", "data"), "models"))
    twelve_data_api_key: str | None = os.getenv("TWELVE_DATA_API_KEY")
    oanda_api_token: str | None = os.getenv("OANDA_API_TOKEN")
    oanda_env: str = os.getenv("OANDA_ENV", "practice")
    max_risk_per_trade: float = float(os.getenv("MAX_RISK_PER_TRADE", "0.005"))
    max_daily_loss: float = float(os.getenv("MAX_DAILY_LOSS", "0.02"))
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "3"))

settings = Settings()
