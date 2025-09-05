import joblib
from fastapi import HTTPException
from pathlib import Path
import logging

# Импортируем наш объект настроек
from app.core.config import settings

# Настройка логирования
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Глобальные переменные для хранения загруженных моделей
xgb_model = None
gmm_model = None


def load_model(model_name: str):
    """Загружает .pkl модель из указанного пути."""
    model_path = settings.MODELS_PATH / model_name
    if not model_path.exists():
        logger.error(f"Файл модели не найден: {model_path}")
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    try:
        model = joblib.load(model_path)
        logger.info(f"Модель '{model_name}' успешно загружена из {model_path}")
        return model
    except Exception as e:
        logger.error(f"Ошибка при загрузке модели '{model_name}' из {model_path}: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка загрузки модели: {model_name}. {e}")


def get_xgb_model():
    """Возвращает загруженную XGBoost модель."""
    if xgb_model is None:
        logger.error("XGBoost модель не была загружена.")
        # В реальном приложении, если модель не загрузилась при старте,
        # это должно быть обработано более строго, возможно, приложение не должно стартовать.
        # Здесь мы вызываем HTTPException, если пытаемся получить доступ к незагруженной модели.
        raise HTTPException(status_code=503, detail="XGBoost модель недоступна.")
    return xgb_model


def get_gmm_model():
    """Возвращает загруженную GMM модель."""
    if gmm_model is None:
        logger.warning("GMM модель не была загружена или не используется.")
        # Можно не выбрасывать исключение, если GMM опциональна,
        # а просто вернуть None или уведомить пользователя.
        # Для консистентности с XGB, если она предполагается обязательной, можно выбрасывать исключение:
        # raise HTTPException(status_code=503, detail="GMM модель недоступна.")
        return None  # Если GMM опциональна
    return gmm_model


def startup_load_models():
    """
    Функция для загрузки всех моделей при старте приложения.
    Эта функция будет вызываться в событии 'startup' FastAPI.
    """
    global xgb_model, gmm_model
    logger.info("Загрузка моделей при старте приложения...")
    try:
        xgb_model = load_model(settings.XGB_MODEL_NAME)
    except FileNotFoundError:
        logger.error(
            f"Критическая ошибка: XGB модель '{settings.XGB_MODEL_NAME}' не найдена. Приложение может работать некорректно.")
        # Можно решить остановить приложение, если XGB модель критична
    except HTTPException as e:
        logger.error(f"Критическая ошибка при загрузке XGB модели: {e.detail}")

    try:
        # Загружаем GMM модель. Если она опциональна и может отсутствовать,
        # нужно обрабатывать FileNotFoundError соответствующим образом.
        gmm_model_path = settings.MODELS_PATH / settings.GMM_MODEL_NAME
        if gmm_model_path.exists():
            gmm_model = load_model(settings.GMM_MODEL_NAME)
        else:
            logger.warning(f"Файл GMM модели '{settings.GMM_MODEL_NAME}' не найден. GMM не будет использоваться.")
            gmm_model = None  # Явно указываем, что модель не загружена
    except FileNotFoundError:  # Этот блок может быть избыточен из-за проверки exists() выше, но для надежности
        logger.warning(f"GMM модель '{settings.GMM_MODEL_NAME}' не найдена. GMM не будет использоваться.")
        gmm_model = None
    except HTTPException as e:
        logger.error(f"Ошибка при загрузке GMM модели: {e.detail}. GMM не будет использоваться.")
        gmm_model = None

    if xgb_model:
        logger.info("XGB модель готова к использованию.")
    if gmm_model:
        logger.info("GMM модель готова к использованию.")
    elif settings.MODELS_PATH / settings.GMM_MODEL_NAME:  # Если файл GMM ожидался, но не загрузился
        if (settings.MODELS_PATH / settings.GMM_MODEL_NAME).exists():  # Если файл существует, но была ошибка загрузки
            logger.warning("GMM модель не была успешно загружена, хотя файл существует.")
        else:  # Если файл GMM просто отсутствует
            pass  # Уже залогировали выше


# Пример использования (для отладки этого модуля):
if __name__ == "__main__":

    print(f"Тестирование загрузчика моделей. Путь к моделям: {settings.MODELS_PATH}")
    startup_load_models()

    retrieved_xgb = get_xgb_model()
    print(f"XGB модель получена: {type(retrieved_xgb)}")

    retrieved_gmm = get_gmm_model()
    if retrieved_gmm:
        print(f"GMM модель получена: {type(retrieved_gmm)}")
    else:
        print("GMM модель не загружена (как и ожидалось, если файла нет или она опциональна).")