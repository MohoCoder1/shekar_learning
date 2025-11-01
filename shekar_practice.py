from shekar.embeddings import WordEmbedder

MODEL_NAME = "fasttext-d100"

MY_WORD = "کتاب"
TEST_WORD_LIST = ["دفتر", "میز", "کامپیوتر", "مدرسه", "قلم"  , "بازی" , "آتش" , "اکسیژن" , "حلوا"]

embedder = WordEmbedder(model=MODEL_NAME)

embedding = embedder(MY_WORD)

print(embedding.shape)

similar_words = embedder.most_similar(MY_WORD, top_n=5)

for word, score in similar_words:
    print(f'Word: {word} , Similarity score: {score}')

for item in TEST_WORD_LIST:
    print(
        f'The current word is {item} , and cosine similarity with {MY_WORD} is equal {embedder.similarity(MY_WORD, item)}')
