import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


import os
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=SyntaxWarning)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

DATA_PATH = 'spotify-2023.csv'
LEARNING_RATE = 0.001
EPOCHS = 50 
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

try:
    df = pd.read_csv(DATA_PATH, encoding='latin1')
except FileNotFoundError:
    print(f"ERRO: Arquivo '{DATA_PATH}' não encontrado.")
    exit()


df['streams'] = df['streams'].astype(str).str.replace(',', '').str.replace('.', '', regex=False).str.extract(r'(\d+)')
df['streams'] = pd.to_numeric(df['streams'], errors='coerce')

df = df.dropna(subset=['streams'])

perc_cols = ['danceability_%', 'valence_%', 'energy_%', 'acousticness_%', 'instrumentalness_%', 'liveness_%', 'speechiness_%']
for col in perc_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace('%', ''), errors='coerce')

if 'streams' not in df.columns:
    raise ValueError('Coluna "streams" não encontrada no dataset!')

print("Realizando engenharia de features...")

df['artist(s)_name'] = df['artist(s)_name'].astype(str)
df['artist_count'] = df['artist(s)_name'].str.split(',').str.len()

df['key'] = df['key'].fillna('Unknown')
df['mode'] = df['mode'].fillna('Unknown')

df = pd.get_dummies(df, columns=['key', 'mode'], drop_first=True)
print(f"Novas colunas categóricas adicionadas.")

Q3 = df['streams'].quantile(0.75)
print(f"Definindo 'sucesso' como streams > {Q3:.0f} (Top 25%)")

df['target'] = df['streams'].apply(lambda x: 1 if x > Q3 else 0)
y = df['target']

print("\nBalanceamento das classes (0 = Não-Hit, 1 = Super-Hit):")
print(y.value_counts(normalize=True))


X = df.select_dtypes(include=[np.number])
cols_to_drop = ['target', 'streams']
X = X.drop(columns=[col for col in cols_to_drop if col in X.columns])

if X.empty:
      raise ValueError('Nenhuma feature numérica foi encontrada no DataFrame. Verifique as colunas.')

print(f"\nNúmero total de features para o modelo: {X.shape[1]}")

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y) # Adicionado stratify=y


print("\n=======================================================")
print("🌳 Treinando modelo Baseline (Random Forest)...")
print("=======================================================")

rf_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1, max_depth=10)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)

print("\n✅ Desempenho do Random Forest (nos dados de Teste):")
print(f"   Acurácia: {acc_rf * 100:.2f}%")




def build_mlp(input_dim, activation='relu', lr=LEARNING_RATE):
    model = Sequential()
    model.add(Dense(128, activation=activation, input_dim=input_dim))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation=activation))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation=activation))
    model.add(Dense(1, activation='sigmoid'))

    optimizer = Adam(learning_rate=lr)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

activations = ['relu', 'tanh']
histories = {}

print("\n=======================================================")
print("🧠 Iniciando Treinamento dos Modelos MLP (TensorFlow)...")
print("=======================================================")

for act in activations:
  
    print("\n-------------------------------------------")
    print(f"🧬 Treinando modelo com ativação: {act}")
    print("-------------------------------------------")
    model = build_mlp(X_train.shape[1], activation=act)
    
    total = len(y_train)
    pos = np.sum(y_train == 1)
    neg = np.sum(y_train == 0)

    weight_for_0 = (1 / neg) * (total / 2.0)
    weight_for_1 = (1 / pos) * (total / 2.0)
    class_weight = {0: weight_for_0, 1: weight_for_1}

    print(f"Weights: 0->{weight_for_0:.2f}, 1->{weight_for_1:.2f}")

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        class_weight=class_weight, # Usando os pesos
        verbose=1
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    
    print("\n✅ Desempenho Final do MLP (nos dados de Teste):")
    print(f"   Perda (Loss): {loss:.4f}")
    print(f"   Acurácia: {acc * 100:.2f}%")

    histories[act] = history

    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='Treino')
    plt.plot(history.history['val_loss'], label='Validação')
    plt.title(f'Função de ativação: {act} - Perda')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history['accuracy'], label='Treino')
    plt.plot(history.history['val_accuracy'], label='Validação')
    plt.title(f'Função de ativação: {act} - Acurácia')
    plt.xlabel('Épocas')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f'performance_{act}.png')
    plt.close()


print("\n=======================================================")
print("🏁 Treinamento concluído para todas as ativações.")
print(f"Acurácia do Random Forest: {acc_rf * 100:.2f}%")
print("Gráficos salvos no diretório do projeto.")
print("=======================================================")