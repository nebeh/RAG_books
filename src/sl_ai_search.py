"""
SL AI Search - Semantic Layer AI Search
Гибридный подход, комбинирующий семантический и лексический поиск
"""
from typing import List, Dict
import re
from collections import Counter
import math


class SLAISearch:
    """
    Semantic Layer AI Search - гибридный поиск
    Комбинирует векторный семантический поиск с лексическим поиском
    """
    
    def __init__(self, vector_db, semantic_weight: float = 0.7, lexical_weight: float = 0.3):
        """
        Инициализирует SL AI Search
        
        Args:
            vector_db: Экземпляр VectorDB для семантического поиска
            semantic_weight: Вес семантического поиска (0-1)
            lexical_weight: Вес лексического поиска (0-1)
        """
        self.vector_db = vector_db
        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight
        
        # Словарь для индексации (TF-IDF)
        self.documents = {}  # id -> text
        self.term_freq = {}  # id -> {term: count}
        self.idf = {}  # term -> idf value
        self.doc_count = 0
    
    def build_lexical_index(self, chunks: List[Dict] = None):
        """
        Строит лексический индекс для BM25/TF-IDF поиска
        
        Args:
            chunks: Список чанков для индексации (опционально, если None - загружает из БД)
        """
        print("Построение лексического индекса...")
        
        # Если чанки не предоставлены, загружаем из БД
        if chunks is None:
            all_docs = self.vector_db.get_all_documents()
            chunks = [
                {
                    'id': doc['id'],
                    'text': doc['text']
                }
                for doc in all_docs
            ]
        
        if not chunks:
            print("⚠ Нет документов для индексации")
            return
        
        # Сохраняем документы
        for chunk in chunks:
            self.documents[chunk['id']] = chunk['text']
            self.term_freq[chunk['id']] = self._tokenize(chunk['text'])
        
        self.doc_count = len(self.documents)
        
        # Вычисляем IDF
        doc_freq = Counter()  # Сколько документов содержат терм
        for doc_id, terms in self.term_freq.items():
            unique_terms = set(terms)
            for term in unique_terms:
                doc_freq[term] += 1
        
        # Вычисляем IDF для каждого термина
        for term, df in doc_freq.items():
            self.idf[term] = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1.0)
        
        print(f"✓ Лексический индекс построен для {self.doc_count} документов")
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Токенизирует текст (простая версия для русского языка)
        
        Args:
            text: Исходный текст
            
        Returns:
            Список токенов
        """
        # Приводим к нижнему регистру и разбиваем на слова
        text_lower = text.lower()
        # Удаляем знаки препинания и разбиваем
        words = re.findall(r'\b[а-яёa-z]+\b', text_lower)
        return words
    
    def _bm25_score(self, query: str, doc_id: str, k1: float = 1.5, b: float = 0.75) -> float:
        """
        Вычисляет BM25 score для документа
        
        Args:
            query: Поисковый запрос
            doc_id: ID документа
            k1: Параметр насыщения частоты термина
            b: Параметр длины документа
            
        Returns:
            BM25 score
        """
        if doc_id not in self.documents:
            return 0.0
        
        query_terms = self._tokenize(query)
        doc_terms = self.term_freq[doc_id]
        doc_length = len(doc_terms)
        avg_doc_length = sum(len(terms) for terms in self.term_freq.values()) / self.doc_count
        
        score = 0.0
        term_counts = Counter(doc_terms)
        
        for term in query_terms:
            if term in term_counts and term in self.idf:
                tf = term_counts[term]
                idf = self.idf[term]
                
                # Формула BM25
                numerator = idf * tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_length / avg_doc_length))
                score += numerator / denominator
        
        return score
    
    def lexical_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Выполняет лексический поиск (BM25)
        
        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            
        Returns:
            Список результатов с лексическими оценками
        """
        scores = []
        
        for doc_id in self.documents.keys():
            score = self._bm25_score(query, doc_id)
            if score > 0:
                scores.append({
                    'id': doc_id,
                    'text': self.documents[doc_id],
                    'lexical_score': score
                })
        
        # Сортируем по убыванию score
        scores.sort(key=lambda x: x['lexical_score'], reverse=True)
        
        return scores[:top_k]
    
    def hybrid_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Выполняет гибридный поиск (SL AI Search)
        Комбинирует семантический и лексический поиск
        
        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            
        Returns:
            Список результатов с комбинированными оценками
        """
        # Семантический поиск
        semantic_results = self.vector_db.search(query, top_k=top_k * 2)
        
        # Лексический поиск
        lexical_results = self.lexical_search(query, top_k=top_k * 2)
        
        # Нормализуем и комбинируем результаты
        combined_scores = {}
        
        # Нормализуем семантические результаты (distance -> score)
        if semantic_results:
            max_distance = max(r['distance'] for r in semantic_results if r['distance'] is not None) or 1.0
            min_distance = min(r['distance'] for r in semantic_results if r['distance'] is not None) or 0.0
            
            for result in semantic_results:
                doc_id = result['id']
                # Преобразуем distance в score (меньше distance = больше score)
                if result['distance'] is not None:
                    if max_distance > min_distance:
                        normalized_score = 1.0 - (result['distance'] - min_distance) / (max_distance - min_distance)
                    else:
                        normalized_score = 1.0
                else:
                    normalized_score = 0.5
                
                combined_scores[doc_id] = {
                    'id': doc_id,
                    'text': result['text'],
                    'metadata': result.get('metadata', {}),
                    'semantic_score': normalized_score,
                    'lexical_score': 0.0
                }
        
        # Нормализуем лексические результаты
        if lexical_results:
            max_lexical = max(r['lexical_score'] for r in lexical_results) if lexical_results else 1.0
            min_lexical = min(r['lexical_score'] for r in lexical_results) if lexical_results else 0.0
            
            for result in lexical_results:
                doc_id = result['id']
                
                if doc_id not in combined_scores:
                    combined_scores[doc_id] = {
                        'id': doc_id,
                        'text': result['text'],
                        'metadata': {},
                        'semantic_score': 0.0,
                        'lexical_score': 0.0
                    }
                
                # Нормализуем лексический score
                if max_lexical > min_lexical:
                    normalized_lexical = (result['lexical_score'] - min_lexical) / (max_lexical - min_lexical)
                else:
                    normalized_lexical = 1.0
                
                combined_scores[doc_id]['lexical_score'] = normalized_lexical
        
        # Комбинируем оценки
        final_results = []
        for doc_id, data in combined_scores.items():
            combined_score = (
                self.semantic_weight * data['semantic_score'] +
                self.lexical_weight * data['lexical_score']
            )
            
            final_results.append({
                'id': data['id'],
                'text': data['text'],
                'metadata': data.get('metadata', {}),
                'semantic_score': data['semantic_score'],
                'lexical_score': data['lexical_score'],
                'combined_score': combined_score
            })
        
        # Сортируем по комбинированному score
        final_results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return final_results[:top_k]

