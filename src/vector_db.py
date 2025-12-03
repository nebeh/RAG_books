"""
Модуль для работы с векторной базой данных (ChromaDB)
"""
import os
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
import ollama


class VectorDB:
    """Класс для работы с векторной БД"""
    
    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "rag_cast"):
        """
        Инициализирует векторную БД
        
        Args:
            db_path: Путь к директории с БД
            collection_name: Имя коллекции
        """
        self.db_path = db_path
        self.collection_name = collection_name
        
        # Создаем клиент ChromaDB
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Получаем или создаем коллекцию
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"✓ Загружена существующая коллекция: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "RAG Cast - коллекция книг Карлоса Кастанеды"}
            )
            print(f"✓ Создана новая коллекция: {collection_name}")
    
    def get_embeddings(self, texts: List[str], model: str = "nomic-embed-text") -> List[List[float]]:
        """
        Получает эмбеддинги для текстов через Ollama
        
        Args:
            texts: Список текстов
            model: Название модели Ollama для эмбеддингов
            
        Returns:
            Список векторов эмбеддингов
        """
        embeddings = []
        
        for text in texts:
            try:
                response = ollama.embeddings(model=model, prompt=text)
                embedding = response['embedding']
                embeddings.append(embedding)
            except Exception as e:
                print(f"Ошибка при получении эмбеддинга: {e}")
                # Возвращаем нулевой вектор в случае ошибки
                embeddings.append([0.0] * 768)  # Размер зависит от модели
        
        return embeddings
    
    def add_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """
        Добавляет чанки в векторную БД
        
        Args:
            chunks: Список словарей с чанками
            batch_size: Размер батча для обработки
        """
        print(f"Добавление {len(chunks)} чанков в БД...")
        
        ids = []
        texts = []
        metadatas = []
        
        for chunk in chunks:
            ids.append(chunk['id'])
            texts.append(chunk['text'])
            metadatas.append({
                'book_title': chunk['book_title'],
                'book_author': chunk['book_author'],
                'book_file': chunk['book_file'],
                'chunk_index': str(chunk['chunk_index']),
                'total_chunks': str(chunk['total_chunks'])
            })
        
        # Обрабатываем батчами
        for i in range(0, len(texts), batch_size):
            batch_ids = ids[i:i+batch_size]
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size]
            
            print(f"Обработка батча {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
            
            # Получаем эмбеддинги
            batch_embeddings = self.get_embeddings(batch_texts)
            
            # Добавляем в коллекцию
            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_texts,
                metadatas=batch_metadatas
            )
        
        print(f"✓ Успешно добавлено {len(chunks)} чанков в БД")
    
    def search(self, query: str, top_k: int = 5, model: str = "nomic-embed-text") -> List[Dict]:
        """
        Выполняет семантический поиск по запросу
        
        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            model: Модель для эмбеддингов
            
        Returns:
            Список словарей с результатами поиска
        """
        # Получаем эмбеддинг запроса
        query_embedding = self.get_embeddings([query], model=model)[0]
        
        # Выполняем поиск
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        # Форматируем результаты
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i] if 'distances' in results else None
                })
        
        return formatted_results
    
    def get_all_documents(self) -> List[Dict]:
        """
        Получает все документы из коллекции
        
        Returns:
            Список словарей с id, text и metadata
        """
        count = self.collection.count()
        if count == 0:
            return []
        
        # Получаем все документы батчами
        all_docs = []
        batch_size = 100
        
        for i in range(0, count, batch_size):
            results = self.collection.get(
                limit=batch_size,
                offset=i
            )
            
            for j in range(len(results['ids'])):
                all_docs.append({
                    'id': results['ids'][j],
                    'text': results['documents'][j],
                    'metadata': results['metadatas'][j] if results['metadatas'] else {}
                })
        
        return all_docs
    
    def get_collection_info(self) -> Dict:
        """Возвращает информацию о коллекции"""
        count = self.collection.count()
        return {
            'collection_name': self.collection_name,
            'total_chunks': count,
            'db_path': self.db_path
        }

