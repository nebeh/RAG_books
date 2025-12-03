#!/usr/bin/env python3
"""
Скрипт для тестирования RAG системы
"""
import os
import sys

# Добавляем путь к src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.vector_db import VectorDB
from src.sl_ai_search import SLAISearch
from src.rag_pipeline import RAGPipeline


def test_vector_db():
    """Тестирует векторную БД"""
    print("\n" + "=" * 60)
    print("Тест 1: Векторная база данных")
    print("=" * 60)
    
    vector_db = VectorDB(db_path="./chroma_db", collection_name="rag_cast")
    info = vector_db.get_collection_info()
    
    print(f"✓ Коллекция: {info['collection_name']}")
    print(f"✓ Всего чанков: {info['total_chunks']}")
    
    if info['total_chunks'] == 0:
        print("⚠ БД пуста! Запустите init_db.py сначала.")
        return False
    
    # Тестовый поиск
    print("\nТестовый поиск: 'дон Хуан'")
    results = vector_db.search("дон Хуан", top_k=3)
    
    if results:
        print(f"✓ Найдено {len(results)} результатов:")
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['id']} (distance: {result['distance']:.4f})")
            print(f"     {result['text'][:100]}...")
    else:
        print("✗ Результаты не найдены")
        return False
    
    return True


def test_sl_search():
    """Тестирует SL AI Search"""
    print("\n" + "=" * 60)
    print("Тест 2: SL AI Search (гибридный поиск)")
    print("=" * 60)
    
    vector_db = VectorDB(db_path="./chroma_db", collection_name="rag_cast")
    sl_search = SLAISearch(vector_db)
    
    # Перестраиваем индекс из БД
    if sl_search.doc_count == 0:
        print("Построение лексического индекса из БД...")
        sl_search.build_lexical_index()
    
    # Проверяем наличие лексического индекса
    if sl_search.doc_count == 0:
        print("⚠ Не удалось построить лексический индекс!")
        return False
    
    print(f"✓ Лексический индекс: {sl_search.doc_count} документов")
    
    # Тестовый гибридный поиск
    query = "учение дона Хуана"
    print(f"\nГибридный поиск: '{query}'")
    results = sl_search.hybrid_search(query, top_k=3)
    
    if results:
        print(f"✓ Найдено {len(results)} результатов:")
        for i, result in enumerate(results, 1):
            print(f"\n  {i}. {result['id']}")
            print(f"     Combined Score: {result['combined_score']:.4f}")
            print(f"     Semantic Score: {result['semantic_score']:.4f}")
            print(f"     Lexical Score: {result['lexical_score']:.4f}")
            print(f"     {result['text'][:150]}...")
    else:
        print("✗ Результаты не найдены")
        return False
    
    return True


def test_rag_pipeline():
    """Тестирует полный RAG pipeline"""
    print("\n" + "=" * 60)
    print("Тест 3: RAG Pipeline (полный цикл)")
    print("=" * 60)
    
    vector_db = VectorDB(db_path="./chroma_db", collection_name="rag_cast")
    sl_search = SLAISearch(vector_db)
    
    # Перестраиваем индекс из БД
    if sl_search.doc_count == 0:
        print("Построение лексического индекса из БД...")
        sl_search.build_lexical_index()
    
    if sl_search.doc_count == 0:
        print("⚠ Не удалось построить лексический индекс!")
        return False
    
    # Создаем RAG pipeline
    rag = RAGPipeline(
        vector_db=vector_db,
        sl_search=sl_search,
        llm_model="gemma3:12b",
        embedding_model="nomic-embed-text"
    )
    
    # Тестовые запросы
    test_queries = [
        "Что такое учение дона Хуана?",
        "Кто такой нагваль?",
        "Что означает путь воина?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Запрос: {query}")
        print('='*60)
        
        try:
            result = rag.query(query, top_k=3)
            
            print(f"\n📝 Ответ:")
            print(result['answer'])
            
            print(f"\n📚 Источники ({result['retrieved_count']}):")
            for i, source in enumerate(result['sources'], 1):
                print(f"  {i}. {source['book_title']} (score: {source['score']:.4f})")
                print(f"     {source['preview']}")
        
        except Exception as e:
            print(f"✗ Ошибка: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    return True


def main():
    """Основная функция тестирования"""
    print("=" * 60)
    print("Тестирование RAG Cast системы")
    print("=" * 60)
    
    # Проверяем наличие БД
    if not os.path.exists("./chroma_db"):
        print("✗ База данных не найдена! Запустите init_db.py сначала.")
        return
    
    # Запускаем тесты
    tests = [
        ("Векторная БД", test_vector_db),
        ("SL AI Search", test_sl_search),
        ("RAG Pipeline", test_rag_pipeline),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ Ошибка в тесте '{test_name}': {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Итоги
    print("\n" + "=" * 60)
    print("Итоги тестирования:")
    print("=" * 60)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {test_name}")
    
    all_passed = all(result for _, result in results)
    if all_passed:
        print("\n✓ Все тесты пройдены успешно!")
    else:
        print("\n✗ Некоторые тесты не пройдены.")


if __name__ == "__main__":
    main()

