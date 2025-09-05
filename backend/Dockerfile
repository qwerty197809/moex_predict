# Указываем базовый образ Python
FROM python:3.12-slim

# Устанавливаем рабочую директорию внутри контейнера
WORKDIR /app

# Копируем файл с зависимостями в рабочую директорию
COPY requirements.txt .

# Устанавливаем зависимости
# Используем --no-cache-dir для уменьшения размера образа
# Используем --default-timeout=100 для предотвращения таймаутов на медленных соединениях (опционально)
RUN pip install --no-cache-dir --default-timeout=100 -r requirements.txt

# Копируем все содержимое папки app (где лежит код FastAPI) в рабочую директорию /app в контейнере
COPY ./app /app/app

# Копируем папки с моделями и данными
COPY ./models /app/models
COPY ./data /app/data

# Указываем команду для запуска приложения
# Uvicorn будет слушать на всех интерфейсах (0.0.0.0) на порту 5000
# app.main:app - указывает на экземпляр app в файле app/main.py
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5000"]