"""
Основной RAG pipeline с интеграцией Ollama
"""
from typing import List, Dict, Optional
import ollama
from .vector_db import VectorDB
from .sl_ai_search import SLAISearch


class RAGPipeline:
    """Основной класс для RAG системы"""
    
    def __init__(
        self,
        vector_db: VectorDB,
        sl_search: SLAISearch,
        llm_model: str = "llama3.2",
        embedding_model: str = "nomic-embed-text"
    ):
        """
        Инициализирует RAG pipeline
        
        Args:
            vector_db: Экземпляр VectorDB
            sl_search: Экземпляр SLAISearch
            llm_model: Модель Ollama для генерации ответов
            embedding_model: Модель Ollama для эмбеддингов
        """
        self.vector_db = vector_db
        self.sl_search = sl_search
        self.llm_model = llm_model
        self.embedding_model = embedding_model
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Извлекает релевантные документы используя SL AI Search
        
        Args:
            query: Поисковый запрос
            top_k: Количество документов для извлечения
            
        Returns:
            Список релевантных документов
        """
        results = self.sl_search.hybrid_search(query, top_k=top_k)
        return results
    
    def generate_context(self, retrieved_docs: List[Dict]) -> str:
        """
        Формирует контекст из извлеченных документов
        
        Args:
            retrieved_docs: Список извлеченных документов
            
        Returns:
            Строка с контекстом
        """
        context_parts = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            book_title = doc.get('metadata', {}).get('book_title', 'Неизвестная книга')
            text = doc['text']
            context_parts.append(f"[Документ {i} из книги '{book_title}']\n{text}\n")
        
        return "\n---\n\n".join(context_parts)
    
    def generate_answer(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Генерирует ответ используя Ollama
        
        Args:
            query: Пользовательский запрос
            context: Контекст из извлеченных документов
            system_prompt: Системный промпт (опционально)
            
        Returns:
            Сгенерированный ответ
        """
        if system_prompt is None:
            system_prompt = """Ты - помощник, который отвечает на вопросы на основе предоставленного контекста из книг Карлоса Кастанеды.
Используй только информацию из контекста. Если в контексте нет ответа, честно скажи об этом.
Отвечай на русском языке, подробно и структурированно."""
        
        prompt = f"""Контекст:
{context}

Вопрос: {query}

Ответ:"""
        
        try:
            response = ollama.generate(
                model=self.llm_model,
                prompt=prompt,
                system=system_prompt,
                options={
                    'temperature': 0.7,
                    'top_p': 0.9,
                }
            )
            
            return response['response']
        except Exception as e:
            return f"Ошибка при генерации ответа: {e}"
    
    def query(self, user_query: str, top_k: int = 5) -> Dict:
        """
        Выполняет полный RAG pipeline: извлечение + генерация
        
        Args:
            user_query: Пользовательский запрос
            top_k: Количество документов для извлечения
            
        Returns:
            Словарь с результатами: ответ, контекст, источники
        """
        # Шаг 1: Извлечение релевантных документов
        print(f"🔍 Поиск релевантных документов для запроса: '{user_query}'...")
        retrieved_docs = self.retrieve(user_query, top_k=top_k)
        
        if not retrieved_docs:
            return {
                'answer': 'Не удалось найти релевантные документы для вашего запроса.',
                'context': '',
                'sources': []
            }
        
        print(f"✓ Найдено {len(retrieved_docs)} релевантных документов")
        
        # Шаг 2: Формирование контекста
        context = self.generate_context(retrieved_docs)
        
        # Шаг 3: Генерация ответа
        print(f"🤖 Генерация ответа с использованием модели {self.llm_model}...")
        answer = self.generate_answer(user_query, context)
        
        # Формируем список источников
        sources = []
        for doc in retrieved_docs:
            sources.append({
                'book_title': doc.get('metadata', {}).get('book_title', 'Неизвестная книга'),
                'book_author': doc.get('metadata', {}).get('book_author', ''),
                'score': doc.get('combined_score', 0.0),
                'preview': doc['text'][:200] + '...' if len(doc['text']) > 200 else doc['text']
            })
        
        return {
            'answer': answer,
            'context': context,
            'sources': sources,
            'retrieved_count': len(retrieved_docs)
        }

