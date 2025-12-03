#!/usr/bin/env python3
"""
Скрипт для инициализации базы данных
Загружает FB2 файлы, создает чанки и добавляет их в векторную БД
"""
import os
import sys

# Добавляем путь к src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.fb2_parser import load_all_fb2_files
from src.chunking import create_chunks_from_books
from src.vector_db import VectorDB
from src.sl_ai_search import SLAISearch


def main():
    """Основная функция инициализации БД"""
    print("=" * 60)
    print("Инициализация RAG Cast базы данных")
    print("=" * 60)
    
    # Пути
    data_dir = "./data"
    db_path = "./chroma_db"
    
    # Проверяем наличие папки data
    if not os.path.exists(data_dir):
        print(f"✗ Ошибка: папка {data_dir} не найдена!")
        return
    
    # Шаг 1: Загрузка FB2 файлов
    print("\n[Шаг 1] Загрузка FB2 файлов...")
    books = load_all_fb2_files(data_dir)
    
    if not books:
        print("✗ Не найдено FB2 файлов для загрузки!")
        return
    
    print(f"✓ Загружено {len(books)} книг")
    
    # Шаг 2: Создание чанков
    print("\n[Шаг 2] Создание чанков из текстов...")
    chunks = create_chunks_from_books(books, chunk_size=500, overlap=50)
    print(f"✓ Создано {len(chunks)} чанков")
    
    # Шаг 3: Инициализация векторной БД
    print("\n[Шаг 3] Инициализация векторной базы данных...")
    vector_db = VectorDB(db_path=db_path, collection_name="rag_cast")
    
    # Проверяем, есть ли уже данные в БД
    info = vector_db.get_collection_info()
    if info['total_chunks'] > 0:
        response = input(f"В БД уже есть {info['total_chunks']} чанков. Перезаписать? (y/n): ")
        if response.lower() != 'y':
            print("Отменено.")
            return
        # Удаляем коллекцию и создаем заново
        vector_db.client.delete_collection("rag_cast")
        vector_db.collection = vector_db.client.create_collection(
            name="rag_cast",
            metadata={"description": "RAG Cast - коллекция книг Карлоса Кастанеды"}
        )
    
    # Шаг 4: Добавление чанков в векторную БД
    print("\n[Шаг 4] Добавление чанков в векторную БД...")
    print("Это может занять некоторое время...")
    vector_db.add_chunks(chunks, batch_size=50)
    
    # Шаг 5: Построение лексического индекса для SL AI Search
    print("\n[Шаг 5] Построение лексического индекса...")
    sl_search = SLAISearch(vector_db)
    sl_search.build_lexical_index(chunks)
    
    # Сохраняем информацию о БД
    final_info = vector_db.get_collection_info()
    print("\n" + "=" * 60)
    print("✓ База данных успешно инициализирована!")
    print(f"  - Всего чанков: {final_info['total_chunks']}")
    print(f"  - Путь к БД: {final_info['db_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()

