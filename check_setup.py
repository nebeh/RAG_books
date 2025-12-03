#!/usr/bin/env python3
"""
Скрипт для проверки установки и готовности системы
"""
import sys
import subprocess


def check_python_version():
    """Проверяет версию Python"""
    print("Проверка версии Python...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 9:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Требуется Python 3.9+, установлена {version.major}.{version.minor}.{version.micro}")
        return False


def check_import(module_name, package_name=None):
    """Проверяет возможность импорта модуля"""
    if package_name is None:
        package_name = module_name
    
    try:
        __import__(module_name)
        print(f"✓ {package_name}")
        return True
    except ImportError:
        print(f"✗ {package_name} не установлен")
        return False


def check_ollama():
    """Проверяет наличие Ollama и моделей"""
    print("\nПроверка Ollama...")
    
    try:
        result = subprocess.run(
            ['ollama', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print(f"✓ Ollama установлен: {result.stdout.strip()}")
        else:
            print("✗ Ollama не найден или не работает")
            return False
    except FileNotFoundError:
        print("✗ Ollama не установлен")
        print("  Установите: curl -fsSL https://ollama.com/install.sh | sh")
        return False
    except Exception as e:
        print(f"✗ Ошибка при проверке Ollama: {e}")
        return False
    
    # Проверяем наличие моделей
    print("\nПроверка моделей Ollama...")
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        models = result.stdout
        has_llm = 'llama3.2' in models or 'llama' in models.lower()
        has_embed = 'nomic-embed-text' in models or 'nomic' in models.lower()
        
        if has_llm:
            print("✓ Модель для генерации найдена")
        else:
            print("⚠ Модель для генерации не найдена (рекомендуется: llama3.2)")
            print("  Установите: ollama pull llama3.2")
        
        if has_embed:
            print("✓ Модель для эмбеддингов найдена")
        else:
            print("⚠ Модель для эмбеддингов не найдена (рекомендуется: nomic-embed-text)")
            print("  Установите: ollama pull nomic-embed-text")
        
        return True
    except Exception as e:
        print(f"⚠ Не удалось проверить модели: {e}")
        return True  # Не критично


def check_data_dir():
    """Проверяет наличие папки data с FB2 файлами"""
    import os
    print("\nПроверка данных...")
    
    data_dir = "./data"
    if not os.path.exists(data_dir):
        print(f"✗ Папка {data_dir} не найдена")
        return False
    
    fb2_files = [f for f in os.listdir(data_dir) if f.endswith('.fb2')]
    
    if fb2_files:
        print(f"✓ Найдено {len(fb2_files)} FB2 файлов")
        return True
    else:
        print(f"⚠ Папка {data_dir} существует, но FB2 файлы не найдены")
        return False


def main():
    """Основная функция проверки"""
    print("=" * 60)
    print("Проверка установки RAG Cast")
    print("=" * 60)
    
    checks = [
        ("Python версия", check_python_version),
        ("Зависимости", lambda: all([
            check_import('chromadb', 'chromadb'),
            check_import('bs4', 'beautifulsoup4'),
            check_import('lxml', 'lxml'),
            check_import('ollama', 'ollama'),
            check_import('numpy', 'numpy'),
        ])),
        ("Ollama", check_ollama),
        ("Данные", check_data_dir),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n[{name}]")
        result = check_func()
        results.append((name, result))
    
    # Итоги
    print("\n" + "=" * 60)
    print("Итоги проверки:")
    print("=" * 60)
    
    all_passed = True
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n✓ Все проверки пройдены! Система готова к работе.")
        print("\nСледующие шаги:")
        print("  1. Запустите: python init_db.py")
        print("  2. Затем: python test_rag.py")
    else:
        print("\n✗ Некоторые проверки не пройдены. Исправьте ошибки и повторите.")


if __name__ == "__main__":
    main()

