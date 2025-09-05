from pathlib import Path
from pydantic_settings import BaseSettings # Используем pydantic-settings для удобного управления настройками

# Определяем базовый путь проекта.
# Path(__file__) -> путь к текущему файлу (config.py)
# .parent -> /core
# .parent -> /app
# .parent -> /backend (корневая папка нашего бэкенд-приложения)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    """
    Настройки приложения.
    Значения могут быть переопределены переменными окружения.
    Например, DATA_PATH="your/custom/path" в .env файле.
    """
    APP_NAME: str = "MOEX SBER Predictor API"
    API_V1_STR: str = "/api/v1" # Префикс для API эндпоинтов

    # Пути к данным и моделям относительно BASE_DIR
    # Эти пути будут использоваться внутри Docker-контейнера,
    # где структура папок соответствует тому, как мы их скопировали в Dockerfile.
    DATA_PATH: Path = BASE_DIR / "data" / "sber_data.db"
    MODELS_PATH: Path = BASE_DIR / "models"

    # Имена файлов моделей (можете добавить сюда sber_gmm.pkl, если будете использовать)
    XGB_MODEL_NAME: str = "sber_xgb.pkl"
    GMM_MODEL_NAME: str = "sber_gmm.pkl" # Добавил для полноты, даже если пока не используем

    # Для SQLAlchemy, если бы мы использовали более сложную БД (пример, можно удалить)
    # SQLALCHEMY_DATABASE_URL: str = "sqlite:///./sber_data.db"

    # Настройки для Uvicorn (могут быть полезны, если запускать программно)
    # HOST: str = "0.0.0.0"
    # PORT: int = 5000
    # RELOAD: bool = True # В режиме разработки

    class Config:
        # Если вы создадите .env файл в BASE_DIR, настройки из него будут загружены
        env_file = BASE_DIR / ".env"
        env_file_encoding = 'utf-8'
        extra = "ignore" # Игнорировать лишние переменные окружения

# Создаем экземпляр настроек, который будем импортировать в других модулях
settings = Settings()

# Для проверки можно добавить:
if __name__ == "__main__":
    print(f"Base Directory: {BASE_DIR}")
    print(f"Data Path: {settings.DATA_PATH}")
    print(f"Models Path: {settings.MODELS_PATH}")
    print(f"XGB Model Name: {settings.XGB_MODEL_NAME}")
    print(f"GMM Model Name: {settings.GMM_MODEL_NAME}")
    print(f"Data Path exists: {settings.DATA_PATH.exists()}") # Проверит, видит ли Python файл по этому пути
                                                             # Это будет работать корректно при локальном запуске,
                                                             # если структура папок соответствует.
                                                             # В Docker это будет работать после копирования файлов.