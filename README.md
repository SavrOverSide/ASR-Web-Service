# 🎙️ ASR Service - Офлайн развёртывание

## 📦 Содержимое для переноса на флешку

```
USB_DRIVE/
├── asr-service-image.tar.gz   # Docker образ (~700 MB сжатый)
├── huggingface_cache/         # Модели pyannote/speechbrain (~6.5 GB)
│   └── hub/
├── docker-compose.yml
├── .env                       # HuggingFace токен
├── speakers.json              # База спикеров (опционально)
└── README.md                  # Эта инструкция
```

## 🚀 Развёртывание на новом компьютере

### Требования
- Docker 20.10+ установлен
- 8 GB RAM минимум
- 10 GB свободного места

### Шаг 1: Скопировать с флешки

```bash
# Скопировать папку с флешки в удобное место
cp -r /media/USB_DRIVE/asr-service ~/asr-service
cd ~/asr-service
```

### Шаг 2: Загрузить Docker образ

```bash
# Загрузить образ из файла (~1 минута)
gunzip -c asr-service-image.tar.gz | docker load

# Переименовать образ (важно!)
docker tag 171225-asr-service:latest asr-service:latest
```

### Шаг 3: Подготовить папку кэша

```bash
# Переименовать папку hub в huggingface_cache
mv huggingface_cache/hub/* huggingface_cache/ 2>/dev/null || true

# Или если hub внутри:
# mkdir -p huggingface_cache/hub
# (кэш уже должен быть там)
```

### Шаг 4: Запустить сервис

```bash
docker-compose up -d
```

### Шаг 5: Проверить

```bash
# Логи
docker-compose logs -f

# Должно показать:
# INFO: Uvicorn running on http://0.0.0.0:8000
```

---

## 🌐 Доступ к сервису

Откройте в браузере:
```
http://localhost:8000
```

С другого компьютера в сети:
```
http://IP_СЕРВЕРА:8000
```

---

## 📋 Быстрые команды

```bash
# Запуск
docker-compose up -d

# Остановка
docker-compose down

# Логи
docker-compose logs -f

# Статус
docker ps
```

---

## ⚠️ Возможные проблемы

### "image not found"
```bash
docker tag 171225-asr-service:latest asr-service:latest
```

### "permission denied" для volumes
```bash
chmod -R 755 huggingface_cache/
chmod 644 speakers.json 2>/dev/null || true
```

### Модели не найдены
Проверьте структуру папки кэша:
```bash
ls -la huggingface_cache/hub/
# Должны быть папки models--pyannote--*, models--speechbrain--*
```


