"""
Модуль для разбиения текста на чанки для векторного поиска
"""
from typing import List, Dict
import re


def split_text_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Разбивает текст на чанки с перекрытием
    
    Args:
        text: Исходный текст
        chunk_size: Размер чанка в символах
        overlap: Размер перекрытия между чанками
        
    Returns:
        Список текстовых чанков
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Если не последний чанк, пытаемся разбить по предложению
        if end < len(text):
            # Ищем конец предложения в последних 100 символах
            chunk_text = text[start:end]
            last_period = max(
                chunk_text.rfind('.'),
                chunk_text.rfind('!'),
                chunk_text.rfind('?'),
                chunk_text.rfind('\n')
            )
            
            if last_period > chunk_size * 0.7:  # Если нашли разумное место разрыва
                end = start + last_period + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
    
    return chunks


def create_chunks_from_books(books: List[Dict], chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Создает чанки из списка книг
    
    Args:
        books: Список словарей с данными книг
        chunk_size: Размер чанка
        overlap: Размер перекрытия
        
    Returns:
        Список чанков с метаданными
    """
    all_chunks = []
    
    for book_idx, book in enumerate(books):
        chunks = split_text_into_chunks(book['text'], chunk_size, overlap)
        
        for chunk_idx, chunk_text in enumerate(chunks):
            chunk_data = {
                'id': f"{book['file_name']}_chunk_{chunk_idx}",
                'text': chunk_text,
                'book_title': book['metadata']['title'],
                'book_author': book['metadata']['author'],
                'book_file': book['file_name'],
                'chunk_index': chunk_idx,
                'total_chunks': len(chunks)
            }
            all_chunks.append(chunk_data)
    
    return all_chunks

