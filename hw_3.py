import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. Визначте DataFrame з тривимірними векторами слів ---

def load_embeddings(file_name):
    """Завантажує модель word embeddings з pickle файлу."""
    print(f"Завантаження моделі з файлу: {file_name}...")
    try:
        with open(file_name, 'rb') as f:
            # Передбачаємо, що файл містить словник {слово: вектор}
            embeddings = pickle.load(f)
        return embeddings
    except Exception as e:
        print(f"Помилка при завантаженні файлу: {e}")
        return None

# Завантаження моделі
embeddings = load_embeddings('word_embeddings_subset.p')

# Фільтрація та створення DataFrame
if embeddings:
    data = {}
    for word, vector in embeddings.items():
        if len(vector) >= 3:
            # Беремо перші 3 компоненти для 3D
            data[word] = vector[:3] 
        else:
            continue
            
    # Створення DataFrame
    embeddings_df = pd.DataFrame.from_dict(data, orient='index', columns=['x', 'y', 'z'])
    embeddings_df.index.name = 'word'
    
    print("\n✅ DataFrame з 3D-векторами створено. Перші 20 слів:")
    #print(embeddings_df.head())
    words = list(embeddings.keys())
    for i in range (20):
        print(f"{i+1}. {words[i]}")
    print("-" * 50)
else:
    # Використання тестових даних, якщо файл не завантажено
    print("\n⚠️ Використання тестових даних, оскільки файл не завантажено.")
    embeddings_df = pd.DataFrame({
        'word': ['король', 'чоловік', 'жінка', 'королева', 'яблуко', 'apple', 'orange', 'man', 'woman', 'king', 'queen', 'day', 'house', 'car'],
        'x': [1.0, 0.8, -0.6, 0.2, 5.0, 5.1, 4.9, 0.7, -0.7, 1.1, 0.1, 8.0, 3.0, 3.1],
        'y': [2.0, 1.5, -1.0, 1.5, 3.0, 3.1, 2.9, 1.4, -1.1, 2.1, 1.4, 7.5, 4.0, 4.1],
        'z': [3.0, 1.8, -1.2, 0.6, 2.0, 2.1, 1.9, 1.7, -1.3, 3.1, 0.7, 6.0, 5.0, 5.1]
    }).set_index('word')


# --- 2. Визначте функції для пошуку найближчого слова ---

def find_closest_word(target_vector, embeddings_df):
    """
    Знаходить найближче слово в DataFrame до заданого вектора, 
    використовуючи Косинусну Схожість.
    """
    
    all_vectors = embeddings_df.values
    similarities = cosine_similarity(target_vector.reshape(1, -1), all_vectors)[0]
    similarity_series = pd.Series(similarities, index=embeddings_df.index)
    
    # Виключаємо цільове слово, якщо воно є в індексі
    # Використовуємо .index[0] лише якщо індекс не порожній
    if not similarity_series.empty:
        # Можливо, потрібно перевірити, чи схожість не 1.0, але найпростіше знайти idxmax
        closest_word = similarity_series.idxmax()
        max_similarity = similarity_series.max()
        return closest_word, max_similarity
    
    return None, 0

# Приклади використання:
if 'король' in embeddings_df.index:
    # Приклад 1: Знайти найближче до слова "король"
    king_vector = embeddings_df.loc['король'].values
    closest, similarity = find_closest_word(king_vector, embeddings_df)
    print(f"Найближче до 'король' (схожість {similarity:.3f}): {closest}")
    
    # Приклад 2: Векторна арифметика 
    if all(word in embeddings_df.index for word in ['чоловік', 'жінка', 'королева']):
        man_vec = embeddings_df.loc['чоловік'].values
        woman_vec = embeddings_df.loc['жінка'].values
        
        # Спроба знайти "королева" через аналогію "король - чоловік + жінка"
        target_vec = king_vector - man_vec + woman_vec 
        
        closest_analogy, similarity_analogy = find_closest_word(target_vec, embeddings_df)
        print(f"Аналогія (король - чоловік + жінка) -> Найближче слово (схожість {similarity_analogy:.3f}): {closest_analogy}")
    print("-" * 50)

# --- 3. Обчисліть векторний добуток для знаходження ортогонального слова ---

def find_closest_to_dot_product(word1, word2, embeddings_df):
    """Обчислює векторний добуток (Cross Product) та знаходить найближче слово до результату."""
    if word1 not in embeddings_df.index or word2 not in embeddings_df.index:
        return f"Слово '{word1}' або '{word2}' відсутнє в моделі.", 0
    
    vec1 = embeddings_df.loc[word1].values
    vec2 = embeddings_df.loc[word2].values
    
    # Обчислення векторного добутку (Cross Product) - визначено лише для 3D
    dot_product_vec = np.cross(vec1, vec2)
    
    # Знаходимо найближче слово до отриманого вектора
    closest, similarity = find_closest_word(dot_product_vec, embeddings_df)
    
    return closest, similarity

# Приклади для векторного добутку (Cross Product)
pair1 = ('apple', 'orange')
pair2 = ('king', 'queen')

closest1, sim1 = find_closest_to_dot_product(pair1[0], pair1[1], embeddings_df)
closest2, sim2 = find_closest_to_dot_product(pair2[0], pair2[1], embeddings_df)

print(f"Векторний добуток для {pair1}: Найближче слово '{closest1}' (схожість {sim1:.3f})")
print(f"Векторний добуток для {pair2}: Найближче слово '{closest2}' (схожість {sim2:.3f})")
print("\nІнтерпретація: Векторний добуток (Cross Product) дає вектор, ортогональний обом вхідним. У 3D-просторі слів цей вектор може не мати чіткої семантичної інтерпретації, оскільки він просто вказує напрямок, 'перпендикулярний' площині слів.")
print("-" * 50)


# --- 4. Напишіть функції визначення кута між словами (Виправлено) ---

def get_angle_between_words(word1, word2, embeddings_df):
    """Обчислює кут (у градусах) між векторами двох слів."""
    if word1 not in embeddings_df.index or word2 not in embeddings_df.index:
        # Повертаємо None для обох значень, якщо слово відсутнє
        return None, None
    
    vec1 = embeddings_df.loc[word1].values
    vec2 = embeddings_df.loc[word2].values
    
    # 1. Обчислення косинусної схожості (cos(theta))
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    # Перевірка на нульову норму (уникнення ділення на нуль)
    if norm1 == 0 or norm2 == 0:
        return 0, 0
        
    cos_theta = dot_product / (norm1 * norm2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0) 
    
    # 2. Обчислення кута та перетворення в градуси
    angle_rad = np.arccos(cos_theta)
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg, cos_theta

# Тестування функції:
word_pairs = [('China', 'Iraq'), ('king', 'queen'), ('country', 'China'), ('city', 'town'), ('non_existent_word', 'apple')]

print("Кути між векторами слів:")
for w1, w2 in word_pairs:
    # Отримуємо кут та косинусну схожість
    angle, cos_sim = get_angle_between_words(w1, w2, embeddings_df)
    
    # !!! ВИПРАВЛЕННЯ ПОМИЛКИ: Перевіряємо, чи cos_sim не є None
    if cos_sim is not None:
        if cos_sim >= 0.9:
             interpretation = "Дуже схожі (Близькі синоніми або сильно пов'язані концепти)"
        elif cos_sim > 0.5:
             interpretation = "Схожі (Пов'язані концепти)"
        elif cos_sim > 0:
             interpretation = "Слабо схожі"
        elif cos_sim < 0:
             interpretation = "Несхожі/Протилежні"
        else:
            interpretation = "Ортогональні (Нейтрально)"
            
        print(f"Кут між '{w1}' та '{w2}': {angle:.2f}° (Схожість: {cos_sim:.3f}) -> {interpretation}")
    else:
        # Обробка випадку, коли слово не знайдено
        print(f"Кут між '{w1}' та '{w2}': Помилка: Одне зі слів відсутнє в моделі.")

print("-" * 50)