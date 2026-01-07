import os
import re
import numpy as np
import pandas as pd
import requests
import tarfile
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
import nltk

# 下载NLTK所需资源
nltk.download('punkt')
nltk.download('stopwords')


# ===================== 1. 数据集下载与加载 =====================
def download_imdb_dataset():
    """下载并解压IMDB电影评论数据集"""
    url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
    save_path = "aclImdb_v1.tar.gz"

    # 下载数据集
    if not os.path.exists(save_path):
        print("正在下载IMDB数据集...")
        response = requests.get(url, stream=True)
        with open(save_path, 'wb') as f:
            f.write(response.content)

    # 解压数据集
    if not os.path.exists("aclImdb"):
        print("正在解压数据集...")
        with tarfile.open(save_path, 'r:gz') as tar:
            tar.extractall()

    # 转换为DataFrame格式
    def load_reviews_from_dir(dir_path, sentiment):
        reviews = []
        for filename in os.listdir(dir_path):
            if filename.endswith(".txt"):
                with open(os.path.join(dir_path, filename), 'r', encoding='utf-8') as f:
                    reviews.append({
                        'review': f.read(),
                        'sentiment': sentiment
                    })
        return reviews

    # 加载训练集和测试集
    train_pos = load_reviews_from_dir("aclImdb/train/pos", "positive")
    train_neg = load_reviews_from_dir("aclImdb/train/neg", "negative")
    test_pos = load_reviews_from_dir("aclImdb/test/pos", "positive")
    test_neg = load_reviews_from_dir("aclImdb/test/neg", "negative")

    # 合并为DataFrame
    train_df = pd.DataFrame(train_pos + train_neg)
    test_df = pd.DataFrame(test_pos + test_neg)

    # 打乱数据
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

    return train_df, test_df


# 加载数据集（首次运行会自动下载）
train_df, test_df = download_imdb_dataset()
print(f"训练集大小: {len(train_df)}, 测试集大小: {len(test_df)}")
print(f"情感分布:\n{train_df['sentiment'].value_counts()}")


# ===================== 2. 文本预处理函数 =====================
def preprocess_text(text):
    """
    文本预处理：移除HTML标签、特殊字符、停用词，转换为小写
    """
    # 1. 移除HTML标签（如<br />）
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text()

    # 2. 移除标点符号、数字和特殊字符（只保留字母和空格）
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # 3. 转换为小写
    text = text.lower()

    # 4. 分词
    tokens = word_tokenize(text)

    # 5. 移除停用词
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words and len(token) > 2]

    # 6. 重新拼接为文本
    return ' '.join(tokens)


# 应用预处理（耗时较长，约1-2分钟）
print("正在预处理文本数据...")
train_df['cleaned_review'] = train_df['review'].apply(preprocess_text)
test_df['cleaned_review'] = test_df['review'].apply(preprocess_text)

# 转换情感标签为数值（positive=1, negative=0）
train_df['label'] = train_df['sentiment'].map({'positive': 1, 'negative': 0})
test_df['label'] = test_df['sentiment'].map({'positive': 1, 'negative': 0})

# ===================== 3. TF-IDF + 线性模型（基线模型） =====================
# 3.1 构建TF-IDF向量
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,  # 只保留Top5000高频词
    ngram_range=(1, 2)  # 考虑单字和双字组合
)
print("正在构建TF-IDF向量...")
X_train_tfidf = tfidf_vectorizer.fit_transform(train_df['cleaned_review'])
X_test_tfidf = tfidf_vectorizer.transform(test_df['cleaned_review'])

# 提取标签
y_train = train_df['label'].values
y_test = test_df['label'].values

# 3.2 训练逻辑回归模型
print("\n=== 训练逻辑回归模型 ===")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, y_train)

# 3.3 训练多项式朴素贝叶斯模型
print("\n=== 训练多项式朴素贝叶斯模型 ===")
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)


# 3.4 模型评估
def evaluate_model(model, X_test, y_test, model_name):
    """评估模型性能"""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{model_name} 评估结果:")
    print(f"准确率(Accuracy): {accuracy:.4f}")
    print(f"精确率(Precision): {precision:.4f}")
    print(f"召回率(Recall): {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))


# 评估逻辑回归
evaluate_model(lr_model, X_test_tfidf, y_test, "逻辑回归")

# 评估朴素贝叶斯
evaluate_model(nb_model, X_test_tfidf, y_test, "多项式朴素贝叶斯")


# ===================== 4. 深度学习（GloVe + LSTM）进阶模型 =====================
def load_glove_embeddings(embedding_dim=100):
    """加载GloVe预训练词嵌入（若未下载则自动下载）"""
    glove_url = f"https://nlp.stanford.edu/data/glove.6B.{embedding_dim}d.txt"
    glove_path = f"glove.6B.{embedding_dim}d.txt"

    if not os.path.exists(glove_path):
        print(f"正在下载GloVe {embedding_dim}d 词嵌入...")
        response = requests.get(glove_url)
        with open(glove_path, 'wb') as f:
            f.write(response.content)

    # 构建词嵌入字典
    embeddings_index = {}
    with open(glove_path, encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = coefs
    return embeddings_index


# 4.1 配置参数
MAX_SEQUENCE_LENGTH = 200  # 每条评论最大长度
MAX_NUM_WORDS = 10000  # 词汇表大小
EMBEDDING_DIM = 100  # 词嵌入维度

# 4.2 文本序列化
tokenizer = Tokenizer(num_words=MAX_NUM_WORDS)
tokenizer.fit_on_texts(train_df['cleaned_review'])

# 转换为序列并填充
X_train_seq = tokenizer.texts_to_sequences(train_df['cleaned_review'])
X_test_seq = tokenizer.texts_to_sequences(test_df['cleaned_review'])
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_SEQUENCE_LENGTH)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_SEQUENCE_LENGTH)

# 4.3 构建GloVe嵌入矩阵
print("\n正在加载GloVe词嵌入...")
embeddings_index = load_glove_embeddings(EMBEDDING_DIM)
word_index = tokenizer.word_index
num_words = min(MAX_NUM_WORDS, len(word_index) + 1)

# 初始化嵌入矩阵
embedding_matrix = np.zeros((num_words, EMBEDDING_DIM))
for word, i in word_index.items():
    if i >= MAX_NUM_WORDS:
        continue
    embedding_vector = embeddings_index.get(word)
    if embedding_vector is not None:
        embedding_matrix[i] = embedding_vector

# 4.4 构建LSTM模型
print("\n构建LSTM模型...")
lstm_model = Sequential([
    # 嵌入层（使用GloVe预训练权重）
    Embedding(
        input_dim=num_words,
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix],
        input_length=MAX_SEQUENCE_LENGTH,
        trainable=False  # 冻结预训练权重
    ),
    Dropout(0.2),  # 防止过拟合
    LSTM(128),  # LSTM层
    Dropout(0.2),
    Dense(1, activation='sigmoid')  # 二分类输出层
])

# 编译模型
lstm_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 训练模型（建议使用GPU，CPU训练约30-60分钟）
print("\n训练LSTM模型...")
history = lstm_model.fit(
    X_train_pad, y_train,
    batch_size=128,
    epochs=5,
    validation_split=0.1,  # 用10%训练数据做验证
    shuffle=True,
    verbose=1
)

# 4.5 评估LSTM模型
print("\n=== LSTM模型评估结果 ===")
y_pred_lstm = (lstm_model.predict(X_test_pad) > 0.5).astype(int).flatten()
accuracy = accuracy_score(y_test, y_pred_lstm)
precision = precision_score(y_test, y_pred_lstm)
recall = recall_score(y_test, y_pred_lstm)
f1 = f1_score(y_test, y_pred_lstm)

print(f"准确率(Accuracy): {accuracy:.4f}")
print(f"精确率(Precision): {precision:.4f}")
print(f"召回率(Recall): {recall:.4f}")
print(f"F1分数: {f1:.4f}")
print("\n分类报告:")
print(classification_report(y_test, y_pred_lstm, target_names=['Negative', 'Positive']))

# ===================== 5. 模型对比总结 =====================
print("\n=== 模型性能对比 ===")
print(f"逻辑回归 (TF-IDF): 准确率 {accuracy_score(y_test, lr_model.predict(X_test_tfidf)):.4f}")
print(f"朴素贝叶斯 (TF-IDF): 准确率 {accuracy_score(y_test, nb_model.predict(X_test_tfidf)):.4f}")
print(f"LSTM (GloVe): 准确率 {accuracy:.4f}")