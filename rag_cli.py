#!/usr/bin/env python3
"""
CLI скрипт для выполнения запросов к RAG системе
Использование: python rag_cli.py "ваш запрос"
"""
import os
import sys
import argparse

# Добавляем путь к src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.vector_db import VectorDB
from src.sl_ai_search import SLAISearch
from src.rag_pipeline import RAGPipeline


def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(
        description='RAG Cast - Система вопросов и ответов на основе книг Карлоса Кастанеды',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python rag_cli.py "Что такое учение дона Хуана?"
  python rag_cli.py "Кто такой нагваль?" --top-k 10
  python rag_cli.py "Что означает путь воина?" --model gemma3:12b
        """
    )
    
    parser.add_argument(
        'query',
        type=str,
        help='Ваш вопрос к системе'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Количество документов для извлечения (по умолчанию: 5)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='gemma3:12b',
        help='Модель Ollama для генерации ответов (по умолчанию: gemma3:12b)'
    )
    
    parser.add_argument(
        '--embedding-model',
        type=str,
        default='nomic-embed-text',
        help='Модель Ollama для эмбеддингов (по умолчанию: nomic-embed-text)'
    )
    
    parser.add_argument(
        '--db-path',
        type=str,
        default='./chroma_db',
        help='Путь к базе данных (по умолчанию: ./chroma_db)'
    )
    
    parser.add_argument(
        '--collection',
        type=str,
        default='rag_cast',
        help='Имя коллекции в БД (по умолчанию: rag_cast)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Подробный вывод (показывает источники и контекст)'
    )
    
    parser.add_argument(
        '--no-sources',
        action='store_true',
        help='Не показывать источники'
    )
    
    args = parser.parse_args()
    
    # Проверяем наличие БД
    if not os.path.exists(args.db_path):
        print(f"✗ Ошибка: База данных не найдена по пути {args.db_path}")
        print("  Запустите сначала: python init_db.py")
        sys.exit(1)
    
    # Инициализируем компоненты
    if args.verbose:
        print("Инициализация системы...")
    
    try:
        vector_db = VectorDB(db_path=args.db_path, collection_name=args.collection)
        sl_search = SLAISearch(vector_db)
        
        # Перестраиваем индекс из БД
        if sl_search.doc_count == 0:
            if args.verbose:
                print("Построение лексического индекса из БД...")
            sl_search.build_lexical_index()
        
        if sl_search.doc_count == 0:
            print("✗ Ошибка: Не удалось построить лексический индекс!")
            print("  Запустите сначала: python init_db.py")
            sys.exit(1)
        
        # Создаем RAG pipeline
        rag = RAGPipeline(
            vector_db=vector_db,
            sl_search=sl_search,
            llm_model=args.model,
            embedding_model=args.embedding_model
        )
        
        if args.verbose:
            info = vector_db.get_collection_info()
            print(f"✓ Система готова! В БД {info['total_chunks']} чанков.")
            print(f"✓ Используется модель: {args.model}")
            print(f"✓ Используется модель эмбеддингов: {args.embedding_model}")
            print(f"\nВыполнение запроса: '{args.query}'...\n")
        
        # Выполняем запрос
        result = rag.query(args.query, top_k=args.top_k)
        
        # Выводим результат
        print("=" * 80)
        print("ОТВЕТ:")
        print("=" * 80)
        print(result['answer'])
        print()
        
        # Выводим источники, если не отключено
        if not args.no_sources and result['sources']:
            print("=" * 80)
            print(f"ИСТОЧНИКИ ({result['retrieved_count']}):")
            print("=" * 80)
            for i, source in enumerate(result['sources'], 1):
                print(f"\n{i}. {source['book_title']}")
                if source['book_author']:
                    print(f"   Автор: {source['book_author']}")
                print(f"   Релевантность: {source['score']:.4f}")
                if args.verbose:
                    print(f"   Отрывок: {source['preview']}")
        
        if args.verbose and result.get('context'):
            print("\n" + "=" * 80)
            print("КОНТЕКСТ (для отладки):")
            print("=" * 80)
            print(result['context'][:500] + "..." if len(result['context']) > 500 else result['context'])
    
    except KeyboardInterrupt:
        print("\n\nПрервано пользователем.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Ошибка: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

