# RAG Cast

RAG (Retrieval-Augmented Generation) система с использованием Ollama и SL AI Search для работы с книгами.

## Особенности

- **SL AI Search**: Гибридный поиск (семантический + лексический BM25)
- **Ollama**: Локальные LLM модели для генерации ответов и эмбеддингов
- **ChromaDB**: Векторная база данных
- **FB2 парсер**: Автоматическая обработка FB2 файлов

## Установка

### 1. Зависимости

```bash
micromamba run -n deep pip install -r requirements.txt
```

### 2. Ollama модели

```bash
ollama pull gemma3:12b        # Для генерации ответов
ollama pull nomic-embed-text  # Для эмбеддингов
```

## Использование

### Инициализация базы данных

Поместите FB2 файлы в папку `data/` и запустите:

```bash
micromamba run -n deep python init_db.py
```

### Выполнение запросов

```bash
# Простой запрос
micromamba run -n deep python rag_cli.py "Что такое учение дона Хуана?"

# С параметрами
micromamba run -n deep python rag_cli.py "ваш вопрос" --top-k 10 --model gemma3:12b --verbose
```

**Параметры:**
- `--top-k` - количество документов (по умолчанию: 5)
- `--model` - модель для генерации (по умолчанию: gemma3:12b)
- `--embedding-model` - модель для эмбеддингов (по умолчанию: nomic-embed-text)
- `--verbose` - подробный вывод
- `--no-sources` - скрыть источники

### Тестирование

```bash
micromamba run -n deep python test_rag.py
```

## Структура проекта

```
rag_cast/
├── data/              # FB2 файлы
├── src/              # Исходный код
│   ├── fb2_parser.py      # Парсер FB2
│   ├── chunking.py        # Разбиение на чанки
│   ├── vector_db.py       # Векторная БД
│   ├── sl_ai_search.py    # SL AI Search
│   └── rag_pipeline.py    # RAG pipeline
├── init_db.py        # Инициализация БД
├── rag_cli.py        # CLI скрипт
├── test_rag.py       # Тесты
└── requirements.txt  # Зависимости
```

## Пример использования в коде

```python
from src.vector_db import VectorDB
from src.sl_ai_search import SLAISearch
from src.rag_pipeline import RAGPipeline

# Инициализация
vector_db = VectorDB(db_path="./chroma_db", collection_name="rag_cast")
sl_search = SLAISearch(vector_db)
sl_search.build_lexical_index()  # Загружает из БД
rag = RAGPipeline(vector_db, sl_search, llm_model="gemma3:12b")

# Запрос
result = rag.query("Что такое учение дона Хуана?", top_k=5)
print(result['answer'])
```

## Требования

- Python 3.9+
- Ollama установлен и запущен
- Модели Ollama загружены

## Примечания

- Первая инициализация БД может занять время (генерация эмбеддингов)
- Рекомендуется GPU для ускорения Ollama
