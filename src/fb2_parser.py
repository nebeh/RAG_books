"""
Парсер FB2 файлов для извлечения текстового содержимого
"""
import os
from typing import List, Dict
from bs4 import BeautifulSoup
import chardet


def detect_encoding(file_path: str) -> str:
    """Определяет кодировку файла"""
    with open(file_path, 'rb') as f:
        raw_data = f.read()
        result = chardet.detect(raw_data)
        return result.get('encoding', 'windows-1251')


def parse_fb2(file_path: str) -> Dict[str, any]:
    """
    Парсит FB2 файл и извлекает метаданные и текст
    
    Args:
        file_path: Путь к FB2 файлу
        
    Returns:
        Словарь с метаданными и текстом книги
    """
    encoding = detect_encoding(file_path)
    
    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
        content = f.read()
    
    soup = BeautifulSoup(content, 'xml')
    
    # Извлекаем метаданные
    title_info = soup.find('title-info')
    metadata = {
        'title': '',
        'author': '',
        'genre': '',
        'lang': ''
    }
    
    if title_info:
        title_elem = title_info.find('book-title')
        if title_elem:
            metadata['title'] = title_elem.get_text(strip=True)
        
        author_elem = title_info.find('author')
        if author_elem:
            first_name = author_elem.find('first-name')
            last_name = author_elem.find('last-name')
            first = first_name.get_text(strip=True) if first_name else ''
            last = last_name.get_text(strip=True) if last_name else ''
            metadata['author'] = f"{first} {last}".strip()
        
        genre_elem = title_info.find('genre')
        if genre_elem:
            metadata['genre'] = genre_elem.get_text(strip=True)
        
        lang_elem = title_info.find('lang')
        if lang_elem:
            metadata['lang'] = lang_elem.get_text(strip=True)
    
    # Извлекаем текст из body
    body = soup.find('body')
    text_parts = []
    
    if body:
        # Извлекаем все параграфы
        paragraphs = body.find_all('p')
        for p in paragraphs:
            text = p.get_text(separator=' ', strip=True)
            if text:
                text_parts.append(text)
    
    full_text = '\n'.join(text_parts)
    
    return {
        'file_path': file_path,
        'file_name': os.path.basename(file_path),
        'metadata': metadata,
        'text': full_text,
        'text_length': len(full_text)
    }


def load_all_fb2_files(data_dir: str) -> List[Dict[str, any]]:
    """
    Загружает все FB2 файлы из директории
    
    Args:
        data_dir: Путь к директории с FB2 файлами
        
    Returns:
        Список словарей с данными книг
    """
    books = []
    
    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith('.fb2'):
            file_path = os.path.join(data_dir, filename)
            try:
                book_data = parse_fb2(file_path)
                books.append(book_data)
                print(f"✓ Загружен: {book_data['metadata']['title']} ({book_data['text_length']} символов)")
            except Exception as e:
                print(f"✗ Ошибка при загрузке {filename}: {e}")
    
    return books

