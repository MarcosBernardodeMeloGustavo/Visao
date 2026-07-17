# Importação de bibliotecas nativas do Python para manipulação de dados, arquivos e tempo
import json
import math as m
import os
import sqlite3
import time
from collections import Counter
# Importações para a separação de objetos fundidos (Watershed)
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
# Importação do OpenCV (cv2) para processamento de imagens e visão computacional
import cv2
# Importação do NumPy para cálculos matemáticos avançados e manipulação de matrizes (imagens são matrizes)
import numpy as np
# Importação do TensorFlow e Keras para criar, treinar e usar a Inteligência Artificial (Rede Neural)
import tensorflow as tf
import keras

# Definição das classes/categorias que a Inteligência Artificial vai aprender a reconhecer.
# Formato: (ID em string, nome_interno, "Nome legível para humanos")
CLASSES_OBJETOS = [
    ("1", "ficha_branca_5", "Ficha branca numerada 5"),
    ("2", "ficha_vermelha_10", "Ficha vermelha numerada 10"),
    ("3", "ficha_verde_20", "Ficha verde numerada 20"),
    ("4", "ficha_azul_50", "Ficha azul numerada 50"),
    ("5", "ficha_preta_100", "Ficha preta numerada 100"),
    ("6", "dama_branca", "Peca branca solida"),
    ("7", "dama_preta", "Peca preta solida"),
]

# Configurações globais e parâmetros da Inteligência Artificial (Hiperparâmetros)
IMG_SIZE = 120  # Tamanho em pixels (80x80) para o qual todas as imagens serão redimensionadas
NUM_CLASSES = len(CLASSES_OBJETOS)  # Quantidade total de categorias diferentes
EPOCAS = 30  # Quantas vezes a IA vai ver todo o banco de imagens durante o treinamento
BATCH_SIZE = 16  # Quantas imagens a IA processa por vez antes de atualizar seu aprendizado
MIN_AMOSTRAS_POR_CLASSE = 10  # Mínimo de fotos necessárias de uma classe para permitir o treinamento
VALIDATION_SPLIT = 0.2  # Porcentagem (20%) das imagens separadas apenas para testar a IA (não usadas no treino)

# Metadados usados exclusivamente para criar a interface gráfica (cores, textos e badges)
# que exibe o resultado final das contagens na tela.
METADADOS_RESULTADO = {
    "ficha_branca_5": {
        "linhas": ["PECAS BRANCAS NUMERADAS"],
        "badge": "5",
        "badge_bg": (243, 243, 243),  # Cor de fundo (Formato BGR - Azul, Verde, Vermelho)
        "badge_fg": (88, 94, 108),  # Cor do texto
        "badge_borda": (201, 201, 201),
    },
    "ficha_vermelha_10": {
        "linhas": ["PECAS VERMELHAS", "NUMERADAS"],
        "badge": "10",
        "badge_bg": (88, 89, 230),
        "badge_fg": (255, 255, 255),
        "badge_borda": (74, 76, 210),
    },
    "ficha_verde_20": {
        "linhas": ["PECAS VERDES NUMERADAS"],
        "badge": "20",
        "badge_bg": (84, 172, 72),
        "badge_fg": (255, 255, 255),
        "badge_borda": (69, 148, 59),
    },
    "ficha_azul_50": {
        "linhas": ["PECAS AZUIS NUMERADAS"],
        "badge": "50",
        "badge_bg": (205, 133, 59),
        "badge_fg": (255, 255, 255),
        "badge_borda": (178, 111, 46),
    },
    "ficha_preta_100": {
        "linhas": ["PECAS PRETAS NUMERADAS"],
        "badge": "100",
        "badge_bg": (40, 44, 51),
        "badge_fg": (255, 255, 255),
        "badge_borda": (20, 22, 26),
    },
    "dama_branca": {
        "linhas": ["PECAS BRANCAS SOLIDAS"],
        "badge": "",
        "badge_bg": (245, 245, 245),
        "badge_fg": (255, 255, 255),
        "badge_borda": (201, 201, 201),
    },
    "dama_preta": {
        "linhas": ["PECAS PRETAS SOLIDAS"],
        "badge": "",
        "badge_bg": (35, 37, 41),
        "badge_fg": (255, 255, 255),
        "badge_borda": (18, 20, 23),
    },
}


# Classe principal que gerencia tudo: câmera, pastas, banco de dados, IA e detecção
class Analise:
    def __init__(
            self,
            pasta_destino=None,
            pasta_recortes=None,
            pasta_debug=None,
            carregar_modelo=True,
    ):
        # 1. Definições de caminhos - Descobre onde este arquivo de código está salvo
        # para criar as pastas de fotos, recortes e o banco de dados no mesmo local.
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.pasta_destino = pasta_destino or os.path.join(self.base_dir, "Fotos")
        self.pasta_recortes = pasta_recortes or os.path.join(self.base_dir, "recortes")
        self.pasta_debug = pasta_debug or self.pasta_recortes
        self.pasta_dataset = os.path.join(self.base_dir, "dataset")
        self.caminho_modelo = os.path.join(self.base_dir, "modelo_objetos.keras")
        self.caminho_banco = os.path.join(self.base_dir, "banco_objetos.db")

        # 2. Criação de pastas - Se as pastas não existirem, o programa as cria automaticamente
        os.makedirs(self.pasta_destino, exist_ok=True)
        os.makedirs(self.pasta_recortes, exist_ok=True)
        os.makedirs(self.pasta_debug, exist_ok=True)
        os.makedirs(self.pasta_dataset, exist_ok=True)
        # Cria uma subpasta para cada classe dentro do dataset (para organizar as fotos de treino)
        for _, classe, _ in CLASSES_OBJETOS:
            os.makedirs(os.path.join(self.pasta_dataset, classe), exist_ok=True)

        # 3. Inicialização da câmera (UMA VEZ SÓ) - '0' geralmente é a webcam principal
        self.imagem = cv2.VideoCapture(1)  # Alterar aqui a camera a ser usada, zero é a camera padrão do pc
        # Força a resolução (se a câmera não suportar 1920x1080, ela usará a máxima possível)
        # self.imagem.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        # self.imagem.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        # 4. Variáveis de estado - Guardam informações temporárias enquanto o programa roda
        self.caminho_foto = ""
        self.background = None
        self.time = None
        self.contagem = 0
        self.ruido_base = 0
        self.modelo = None

        # Dicionários para facilitar a conversão entre o número da classe na IA e o nome legível
        self.indice_para_classe = {i: classe for i, (_, classe, _) in enumerate(CLASSES_OBJETOS)}
        self.classe_para_indice = {classe: i for i, classe in self.indice_para_classe.items()}

        # Descobre o número da última foto recortada para não sobrescrever arquivos antigos
        self.indice_recorte = self._descobrir_proximo_indice(self.pasta_recortes)

        # 5. Inicializações finais
        self.inicializar_banco()
        if carregar_modelo:
            self.carregar_modelo()

    def separar_blob_fundido(self, mascara_blob):
        """
        Separa objetos redondos que se fundiram em um único contorno (blob)
        usando a transformada de distância e o algoritmo Watershed.
        """
        # Distância de cada pixel branco até a borda mais próxima (fundo preto)
        dist = ndimage.distance_transform_edt(mascara_blob)

        # Encontra os "centros" de cada peça dentro do blob (picos de distância)
        # O min_distance=15 impede a criação de múltiplos centros falsos em uma mesma peça
        coords = peak_local_max(dist, min_distance=15, labels=mascara_blob)

        # Tratamento de segurança: se por acaso não encontrar nenhum pico coerente, retorna vazio
        if len(coords) == 0:
            return np.zeros(dist.shape, dtype=int)

        marcadores = np.zeros(dist.shape, dtype=int)
        for i, (y, x) in enumerate(coords):
            marcadores[y, x] = i + 1

        # Separa o blob em N regiões independentes, uma por peça
        labels = watershed(-dist, marcadores, mask=mascara_blob)
        return labels  # Cada peça isolada assume um valor numérico diferente (1, 2, 3...)

    # Cria as tabelas no banco de dados SQLite caso ainda não existam
    def inicializar_banco(self):
        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()
            # Tabela que guarda as fotos que vão treinar a Inteligência Artificial
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_imagens
                (
                    id
                    INTEGER
                    PRIMARY
                    KEY
                    AUTOINCREMENT,
                    classe
                    TEXT
                    NOT
                    NULL,
                    caminho_imagem
                    TEXT
                    NOT
                    NULL
                    UNIQUE,
                    origem_captura
                    TEXT,
                    criado_em
                    TEXT
                    NOT
                    NULL
                )
                """
            )
            # Tabela que guarda o histórico geral de análises feitas (a foto tirada e o json do resultado)
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS analises
                (
                    id
                    INTEGER
                    PRIMARY
                    KEY
                    AUTOINCREMENT,
                    caminho_foto
                    TEXT
                    NOT
                    NULL,
                    contagem_json
                    TEXT
                    NOT
                    NULL,
                    criado_em
                    TEXT
                    NOT
                    NULL
                )
                """
            )
            # Tabela que guarda cada objeto individual recortado na análise
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS analise_itens
                (
                    id
                    INTEGER
                    PRIMARY
                    KEY
                    AUTOINCREMENT,
                    analise_id
                    INTEGER
                    NOT
                    NULL,
                    caminho_recorte
                    TEXT
                    NOT
                    NULL,
                    classe_prevista
                    TEXT
                    NOT
                    NULL,
                    FOREIGN
                    KEY
                (
                    analise_id
                ) REFERENCES analises
                (
                    id
                )
                    )
                """
            )
            conexao.commit()

    # Carrega o modelo de Inteligência Artificial treinado (.keras) para a memória
    def carregar_modelo(self, forcar=False):
        if not os.path.exists(self.caminho_modelo):
            self.modelo = None
            print("Modelo TensorFlow ainda nao treinado. Rodando sem IA.")
            return

        try:
            self.modelo = keras.models.load_model(self.caminho_modelo)
        except Exception as erro:
            self.modelo = None
            print(f"Nao foi possivel carregar o modelo TensorFlow: {erro}")
            return

        print("Modelo TensorFlow carregado.")

    # Lê a pasta de recortes para encontrar o maior número (ex: objeto_0042.png)
    # e retornar o próximo (43) para manter a sequência correta.
    def _descobrir_proximo_indice(self, pasta):
        maior_indice = -1

        if not os.path.exists(pasta):
            return 0

        for nome in os.listdir(pasta):
            if not nome.startswith("objeto_") or not nome.endswith(".png"):
                continue

            # Pega só a parte do número do nome do arquivo (tira "objeto_" e ".png")
            trecho = nome[7:-4]
            if trecho.isdigit():
                maior_indice = max(maior_indice, int(trecho))

        return maior_indice + 1

    # Gera o nome do arquivo para o próximo objeto recortado
    def _proximo_caminho_recorte(self):
        caminho = os.path.join(
            self.pasta_recortes,
            f"objeto_{self.indice_recorte:04d}.png",
        )
        self.indice_recorte += 1
        return caminho

    # Função que processa os frames contínuos da câmera para realçar bordas (usado para análise de movimento/fundo)
    def processamento(self, frame):
        # Define que o frame de trabalho é a tela inteira da câmera
        self.frame = frame.copy()

        # Converte a tela inteira para escala de cinza e aplica o filtro
        self.Cinza = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        self.blur = cv2.GaussianBlur(self.Cinza, (7, 7), 0)  # Borra levemente para tirar ruídos (sujeiras)
        self.bordas = cv2.Canny(self.blur, 20, 80)  # Destaca apenas os contornos das coisas na imagem

        # Engrossa (dilate) e afina (erode) as bordas para fechar buracos nos contornos
        self.bordas = cv2.dilate(self.bordas, None, iterations=2)
        self.bordas = cv2.erode(self.bordas, None, iterations=1)

    # Prepara uma imagem recortada para ser lida e prevista pela IA
    def preparar_imagem_para_modelo(self, caminho_imagem):
        imagem = cv2.imread(caminho_imagem)

        if imagem is None:
            return None

        # Redimensiona para o tamanho padrão (80x80) e muda formato de cor
        imagem = cv2.resize(imagem, (IMG_SIZE, IMG_SIZE))
        imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
        # Normaliza as cores (pixels de 0 a 255 viram decimais de 0 a 1), isso ajuda a IA a processar melhor
        imagem = imagem.astype("float32") / 255.0

        # Adiciona uma dimensão extra porque a IA espera um "lote" (batch) de imagens, mesmo sendo só uma
        return np.expand_dims(imagem, axis=0)

    # Similar ao método acima, mas prepara imagens para a fase de TREINAMENTO da IA
    def _preparar_imagem_treino(self, caminho_imagem):
        imagem = cv2.imread(caminho_imagem)

        if imagem is None:
            return None

        imagem = cv2.resize(imagem, (IMG_SIZE, IMG_SIZE))
        imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
        return imagem.astype("float32") / 255.0

    # Retorna apenas a classe identificada pela IA
    def classificar_recorte(self, caminho_recorte):
        classe, _ = self.classificar_recorte_com_confianca(caminho_recorte)
        return classe

    # Retorna a classe e a porcentagem de certeza (confiança) que a IA tem da resposta
    def classificar_recorte_com_confianca(self, caminho_recorte):
        if self.modelo is None:
            if os.path.exists(self.caminho_modelo):
                self.carregar_modelo()
            else:
                return "sem_modelo", 0.0

        if self.modelo is None:
            return "sem_modelo", 0.0

        tensor = self.preparar_imagem_para_modelo(caminho_recorte)

        if tensor is None:
            return "erro_recorte", 0.0

        # Manda a imagem para a IA e pega as probabilidades de ser cada uma das classes
        probabilidades = self.modelo.predict(tensor, verbose=0)[0]
        # Pega a classe que teve a maior pontuação de probabilidade
        indice_previsto = int(np.argmax(probabilidades))
        confianca = float(probabilidades[indice_previsto])
        classe = self.indice_para_classe[indice_previsto]

        print(f"Classe: {classe} | Confianca: {confianca:.1%}")
        return classe, confianca

    # Busca no banco de dados todas as imagens para treinar a IA e as carrega na memória
    def carregar_dataset_para_treino(self):
        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()
            cursor.execute(
                """
                SELECT caminho_imagem, classe
                FROM dataset_imagens
                ORDER BY id
                """
            )
            registros = cursor.fetchall()

        X = []  # Vai guardar as imagens em si (as matrizes)
        y = []  # Vai guardar a qual classe cada imagem pertence (os gabaritos)

        for caminho_imagem, classe in registros:
            if not os.path.exists(caminho_imagem):
                continue

            if classe not in self.classe_para_indice:
                continue

            imagem = self._preparar_imagem_treino(caminho_imagem)

            if imagem is None:
                continue

            X.append(imagem)
            y.append(self.classe_para_indice[classe])

        if len(X) == 0:
            return None, None

        X = np.array(X, dtype="float32")
        # Converte os gabaritos em um formato que a IA entende melhor (One-Hot Encoding)
        y = keras.utils.to_categorical(y, NUM_CLASSES)

        return X, y

    # Atalho para carregar o dataset
    def obter_dados_treinamento(self):
        return self.carregar_dataset_para_treino()

    # Retorna quantas fotos de treinamento existem para cada classe no banco de dados
    def obter_contagens_dataset(self):
        contagens = Counter({classe: 0 for _, classe, _ in CLASSES_OBJETOS})

        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()
            cursor.execute(
                """
                SELECT classe, COUNT(*)
                FROM dataset_imagens
                GROUP BY classe
                """
            )
            registros = cursor.fetchall()

        for classe, quantidade in registros:
            contagens[classe] = quantidade

        return contagens

    # Define a estrutura ("cérebro") da Inteligência Artificial (uma Rede Neural Convolucional - CNN)
    def _construir_modelo(self):
        modelo = keras.Sequential([
            # Define o tamanho da imagem de entrada (80x80 e 3 canais de cor RGB)
            keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

            # --- INÍCIO DO DATA AUGMENTATION ---
            # Estas camadas só ficam ativas durante o treino.
            # Elas vão girar, inverter e dar zoom nas suas fotos automaticamente.
            # Isso aumenta artificialmente a quantidade de dados e ensina a IA a reconhecer
            # objetos em ângulos diferentes (ajudando a evitar decoreba).
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.2),  # Gira a imagem em até 20%
            keras.layers.RandomZoom(0.2),  # Aplica zoom in/out de até 20%
            # --- FIM DO DATA AUGMENTATION ---

            # As camadas Conv2D e MaxPooling2D extraem características visuais
            # como bordas, cores, formatos e texturas da imagem.
            keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            keras.layers.MaxPooling2D((2, 2)),

            keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            keras.layers.MaxPooling2D((2, 2)),

            keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            keras.layers.MaxPooling2D((2, 2)),

            # Achatamento da imagem para passar para a parte de classificação
            keras.layers.Flatten(),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.5),
            # Ajuda a evitar o Overfitting (desliga 50% dos neurônios no treino para evitar que a rede "decore" a imagem exata)

            # Camada final de decisão (uma saída para cada classe possível)
            keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ])

        # Compila o modelo definindo a estratégia de aprendizado (otimizador) e como calcular os erros (loss)
        modelo.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        return modelo

    # Puxa os dados, cria a IA e realiza o processo de treinamento automaticamente
    def atualizar_modelo_automaticamente(self):
        contagens = self.obter_contagens_dataset()
        classes_com_dados = {
            classe: quantidade
            for classe, quantidade in contagens.items()
            if quantidade > 0 and classe in self.classe_para_indice
        }

        # Só treina se pelo menos duas classes diferentes tiverem imagens
        if len(classes_com_dados) < 2:
            print("Ainda nao ha pelo menos 2 classes com dados para treinar o modelo TensorFlow.")
            return False

        # Verifica se todas as classes têm a quantidade mínima exigida de fotos para treinar bem
        classes_abaixo_minimo = {
            classe: quantidade
            for classe, quantidade in classes_com_dados.items()
            if quantidade < MIN_AMOSTRAS_POR_CLASSE
        }

        if classes_abaixo_minimo:
            print(
                "Aguardando mais amostras antes do treino. "
                f"Minimo por classe: {MIN_AMOSTRAS_POR_CLASSE}."
            )
            for classe, quantidade in sorted(classes_abaixo_minimo.items()):
                print(f"{classe}: {quantidade}/{MIN_AMOSTRAS_POR_CLASSE}")
            return False

        X, y = self.carregar_dataset_para_treino()

        if X is None or y is None or len(X) == 0:
            print("Nenhuma imagem valida foi encontrada no dataset para treino.")
            return False

        tf.random.set_seed(42)
        self.modelo = self._construir_modelo()

        # Callbacks são regras que agem durante o treinamento
        callbacks = [
            # EarlyStopping: Se a IA parar de melhorar por 6 épocas seguidas, encerra o treino mais cedo para economizar tempo
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=6,
                restore_best_weights=True,
                verbose=1,
            ),
            # ReduceLROnPlateau: Se a IA parar de aprender (ficar empacada), diminui a velocidade de aprendizado pela metade
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                verbose=1,
            ),
        ]

        # Inicia de fato o treinamento da rede neural
        historico = self.modelo.fit(
            X,
            y,
            epochs=EPOCAS,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,  # Usa 20% das fotos só pra checar a eficiência sem decorar
            shuffle=True,  # Embaralha as imagens a cada época
            callbacks=callbacks,
            verbose=1,
        )

        # Salva o "cérebro" treinado no disco para usar depois sem precisar retreinar
        self.modelo.save(self.caminho_modelo)

        print(f"Modelo TensorFlow atualizado com {len(X)} amostras.")
        print(f"Modelo TensorFlow salvo em: {self.caminho_modelo}")
        print(f"Classes com dados: {', '.join(sorted(classes_com_dados))}")
        return True

    # O coração da detecção: Pega uma foto inteira e tenta encontrar, recortar e classificar os objetos nela.
    def analisar_foto(self, caminho_foto):
        if not os.path.exists(caminho_foto):
            print("Erro: o arquivo de imagem nao foi encontrado.")
            return Counter()

        # TENTATIVA 1: Tenta procurar as peças baseando-se em um fundo rosa (usando cores HSV)
        recortes = self.detectar_objetos_por_fundo_rosa(caminho_foto)

        # TENTATIVA 2: Se não encontrar fundo rosa, tenta procurar pelas bordas redondas das peças
        if len(recortes) == 0:
            print("Nenhum objeto por fundo rosa. Tentando contornos...")
            recortes = self.detectar_objetos_redondos(caminho_foto)

        # TENTATIVA 3: Se as bordas falharem, tenta usar um algoritmo matemático (Hough) para encontrar círculos
        if len(recortes) == 0:
            print("Nenhum objeto por contorno. Tentando HoughCircles...")
            recortes = self.detectar_circulos_hough(caminho_foto)

        resultados = []

        # Pega a lista de recortes encontrados e manda cada um para a IA analisar
        for recorte in recortes:
            # 1. Classificação padrão pela Inteligência Artificial (sua função original)
            classe, confianca = self.classificar_recorte_com_confianca(recorte)

            # 2. Coleta das dimensões físicas diretamente do arquivo de imagem recortada
            img_crop = cv2.imread(recorte)
            if img_crop is not None:
                altura_obj, largura_obj = img_crop.shape[:2]
            else:
                altura_obj, largura_obj = 0, 0

            # 3. Execução do gatilho de desempate físico (tamanho) - resolve confusão dentro da mesma cor
            classe, confianca = self.validar_desempate_fisico(classe, confianca, largura_obj, altura_obj)

            # 4. Execução do gatilho de auditoria de cor - resolve/sinaliza confusão entre cores diferentes
            classe, confianca = self.validar_cor_dominante(classe, confianca, recorte)

            resultados.append(
                {
                    "recorte": recorte,
                    "classe": classe,
                    "confianca": confianca,
                }
            )
            print(f"Recorte salvo: {recorte}")
            print(f"Classe final: {classe} | Confianca: {confianca:.1%}\n")

        # Conta a quantidade total de cada classe encontrada
        contagem = Counter(item["classe"] for item in resultados)

        print("Resultado final:")
        if contagem:
            for classe, quantidade in contagem.items():
                print(f"{classe}: {quantidade}")
        else:
            print("Nenhum objeto detectado.")

        # Salva os resultados no banco de dados e abre o painel visual
        self.salvar_resultado_banco(contagem, resultados, caminho_foto)
        self.exibir_janela_resultado(contagem)
        return contagem

    def validar_desempate_fisico(self, classe_ia, confianca_ia, largura, altura):
        """
        Atua como um auditor independente: se a IA classificar um objeto como
        peça branca ou preta com confiança abaixo de 90% (0.90), aplica a prova real física
        baseada na área em pixels (largura * altura) para desempatar entre
        a Ficha (maior) e a Dama (menor).
        """
        LIMIAR_CONFIANCA = 0.90  # Qualquer certeza abaixo de 90% aciona a prova real
        area = largura * altura

        # 1. DESEMPATE PARA PEÇAS BRANCAS (Damas reais ~3900px | Fichas reais ~7400px)
        if confianca_ia < LIMIAR_CONFIANCA and classe_ia in ["ficha_branca_5", "dama_branca"]:
            LIMITE_AREA_BRANCA = 5500

            print(f"\n  [!] AUDITORIA (PEÇA BRANCA): IA em dúvida ({classe_ia} com {confianca_ia:.1%})")
            print(f"  [!] Prova Real: Medidas do recorte {largura}x{altura} (Área: {area}px)")

            if area < LIMITE_AREA_BRANCA:
                classe_corrigida = "dama_branca"
            else:
                classe_corrigida = "ficha_branca_5"

            print(f"  [!] Decisão Física: Reclassificado definitivamente para -> {classe_corrigida}")
            return classe_corrigida, 1.0  # Confiança assume 100% por ser baseada em lei física

        # 2. DESEMPATE PARA PEÇAS PRETAS (Mesmo tamanho físico das brancas)
        elif confianca_ia < LIMIAR_CONFIANCA and classe_ia in ["ficha_preta_100", "dama_preta"]:
            # Usamos o mesmo limite de 5500px, pois fisicamente as peças pretas têm o mesmo diâmetro das brancas
            LIMITE_AREA_PRETA = 5500

            print(f"\n  [!] AUDITORIA (PEÇA PRETA): IA em dúvida ({classe_ia} com {confianca_ia:.1%})")
            print(f"  [!] Prova Real: Medidas do recorte {largura}x{altura} (Área: {area}px)")

            if area < LIMITE_AREA_PRETA:
                classe_corrigida = "dama_preta"
            else:
                classe_corrigida = "ficha_preta_100"

            print(f"  [!] Decisão Física: Reclassificado definitivamente para -> {classe_corrigida}")
            return classe_corrigida, 1.0  # Confiança assume 100% por ser baseada em lei física

        # Caso contrário, mantém a resposta original da IA intacta
        return classe_ia, confianca_ia

    def validar_cor_dominante(self, classe_ia, confianca_ia, caminho_recorte):
        """
        Segunda camada de auditoria, complementar ao desempate físico por tamanho.
        A auditoria por área (validar_desempate_fisico) só resolve confusão DENTRO da
        mesma cor (ex: ficha_branca_5 vs dama_branca), porque usa tamanho do recorte,
        e fichas de cores diferentes têm o mesmo tamanho físico.
        Esta função cobre o caso que faltava: confusão ENTRE cores diferentes (ex: a IA
        prever ficha_verde_20 quando a peça é na verdade branca ou preta), usando:
        - Saturação (S) para detectar que a peça é neutra (branca/preta), não colorida.
        - Valor/Brilho (V) para decidir entre branca (V alto) e preta (V baixo).
        - Área do recorte (mesma lógica de validar_desempate_fisico) para decidir
          entre Ficha (grande) e Dama (pequena) dentro da cor já identificada.
        Calibrado com amostras reais: fichas brancas medidas em S=18-27, V=224-233,
        bem diferente da faixa de qualquer ficha colorida (S>60 tipicamente).
        """
        LIMIAR_CONFIANCA_COR = 0.60  # Só audita quando a IA já está em dúvida
        LIMIAR_SATURACAO_NEUTRO = 40  # Abaixo disso, é branco/preto; acima, é cor viva
        LIMIAR_VALOR_BRANCO = 130  # Acima disso é branco; abaixo é preto (V medido: brancas ~224-233)
        LIMITE_AREA = 5500  # Mesmo limiar já calibrado em validar_desempate_fisico

        if confianca_ia >= LIMIAR_CONFIANCA_COR:
            return classe_ia, confianca_ia

        imagem = cv2.imread(caminho_recorte)
        if imagem is None:
            return classe_ia, confianca_ia

        hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
        altura_recorte, largura_recorte = hsv.shape[:2]

        # Amostra só o miolo do recorte (30%-70%), evitando pegar a margem de fundo rosa
        y1, y2 = int(altura_recorte * 0.30), int(altura_recorte * 0.70)
        x1, x2 = int(largura_recorte * 0.30), int(largura_recorte * 0.70)
        centro = hsv[y1:y2, x1:x2]

        if centro.size == 0:
            return classe_ia, confianca_ia

        saturacao_media = float(np.median(centro[:, :, 1]))
        valor_medio = float(np.median(centro[:, :, 2]))

        classes_coloridas = ("ficha_vermelha_10", "ficha_verde_20", "ficha_azul_50")

        # A IA previu uma classe COLORIDA, mas a saturação medida é de objeto NEUTRO (branco/preto)
        if classe_ia in classes_coloridas and saturacao_media < LIMIAR_SATURACAO_NEUTRO:
            area = largura_recorte * altura_recorte
            cor_base = "branca" if valor_medio >= LIMIAR_VALOR_BRANCO else "preta"

            if cor_base == "branca":
                classe_corrigida = "dama_branca" if area < LIMITE_AREA else "ficha_branca_5"
            else:
                classe_corrigida = "dama_preta" if area < LIMITE_AREA else "ficha_preta_100"

            print(f"\n  [!] AUDITORIA DE COR: IA previu {classe_ia} ({confianca_ia:.1%}), "
                  f"mas saturacao medida ({saturacao_media:.0f}) e tipica de peca neutra.")
            print(f"  [!] Prova de Cor: Valor(V)={valor_medio:.0f} -> {cor_base} | "
                  f"Area={area}px -> {'dama' if area < LIMITE_AREA else 'ficha'}")
            print(f"  [!] Decisao de Cor: Reclassificado definitivamente para -> {classe_corrigida}")
            return classe_corrigida, 1.0  # Confiança assume 100% por ser baseada em medição física de cor

        return classe_ia, confianca_ia

    # "Desenha" a janelinha visual bonita no final que mostra as quantidades de cada peça detectada
    def criar_painel_resultado(self, contagem):
        painel = np.zeros((355, 291, 3), dtype=np.uint8)

        # Cria um degradê para o fundo da janela
        for y in range(painel.shape[0]):
            mistura = y / float(painel.shape[0] - 1)
            cor_esquerda = np.array([247, 248, 247], dtype=np.float32)
            cor_direita = np.array([228, 222, 215], dtype=np.float32)
            cor = cor_esquerda * (1.0 - mistura) + cor_direita * mistura
            painel[y, :, :] = cor.astype(np.uint8)

        # Desenha uma borda
        cv2.rectangle(painel, (0, 0), (290, 354), (214, 210, 204), 1)

        # Itera sobre todas as classes cadastradas e desenha as bolinhas coloridas e textos baseados nos metadados
        y = 32
        for _, classe, _ in CLASSES_OBJETOS:
            meta = METADADOS_RESULTADO[classe]
            quantidade = int(contagem.get(classe, 0))

            centro = (31, y)
            # Desenha o círculo colorido (o 'badge' do objeto)
            cv2.circle(painel, centro, 13, meta["badge_bg"], -1, lineType=cv2.LINE_AA)
            cv2.circle(painel, centro, 13, meta["badge_borda"], 1, lineType=cv2.LINE_AA)

            # Escreve o número (ex: 50, 100) dentro da bolinha, se houver
            if meta["badge"]:
                deslocamento_x = -8 if len(meta["badge"]) >= 3 else -6
                cv2.putText(
                    painel,
                    meta["badge"],
                    (centro[0] + deslocamento_x, centro[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    meta["badge_fg"],
                    2,
                    lineType=cv2.LINE_AA,
                )

            # Escreve a descrição da peça ao lado da bolinha
            texto_y = y - 3 if len(meta["linhas"]) == 1 else y - 8
            for linha in meta["linhas"]:
                cv2.putText(
                    painel,
                    linha,
                    (57, texto_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (76, 81, 90),
                    2,
                    lineType=cv2.LINE_AA,
                )
                texto_y += 18

            # Escreve a quantidade contada na foto à direita
            quantidade_texto = str(quantidade)
            largura_texto = len(quantidade_texto) * 14
            x_quantidade = 270 - largura_texto
            cv2.putText(
                painel,
                quantidade_texto,
                (x_quantidade, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (76, 81, 90),
                2,
                lineType=cv2.LINE_AA,
            )

            y += 49

        return painel

    # Abre a janelinha do resultado e espera o usuário fechar para continuar
    def exibir_janela_resultado(self, contagem):
        painel = self.criar_painel_resultado(contagem)

        while True:
            cv2.imshow("Resultado da Leitura", painel)
            tecla = cv2.waitKey(30) & 0xFF

            # Se apertar 'q', 'esc', 'enter' ou 'espaço', fecha a janela
            if tecla in (ord("q"), 27, 13, 32):
                break

    # Função placeholder (vazia no momento) - Retorna a imagem da câmera sem nenhuma alteração
    def desenhar_linhas_auxiliares(self, frame):
        # Remove todos os desenhos de linhas guias e retângulos de ROI
        # Apenas retorna o frame limpo da câmera
        return frame

    # Primeiro método de busca: Tenta achar o fundo da mesa (cor rosa) para focar apenas nas peças que não são rosas
    def detectar_objetos_por_fundo_rosa(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem nao detectada.")
            return []

        imagem_original = imagem.copy()
        imagem_debug = imagem.copy()
        altura, largura = imagem.shape[:2]
        area_imagem = altura * largura

        # Converte a cor BGR (comum) para HSV (Matiz, Saturação e Valor) que é melhor para segmentar cores
        hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

        # Faixa ampla para rosa/magenta claro. A ficha vermelha fica fora por hue (matiz).
        # Cria uma máscara onde o que for rosa vira branco e o resto preto.
        mascara_rosa = cv2.inRange(
            hsv,
            np.array([135, 25, 70], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )

        # Operações morfológicas para "limpar" a máscara, preenchendo pequenos buracos ou removendo sujeiras.
        kernel_fundo = np.ones((9, 9), np.uint8)
        mascara_rosa = cv2.morphologyEx(mascara_rosa, cv2.MORPH_CLOSE, kernel_fundo)
        mascara_rosa = cv2.morphologyEx(mascara_rosa, cv2.MORPH_OPEN, kernel_fundo)

        # Encontra contornos da máscara rosa (o próprio formato do fundo)
        contornos_fundo, _ = cv2.findContours(
            mascara_rosa,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contornos_fundo:
            print("Fundo rosa nao encontrado.")
            return []

        # Pega a maior área rosa encontrada (presume que é a esteira/mesa)
        contorno_fundo = max(contornos_fundo, key=cv2.contourArea)
        area_fundo = cv2.contourArea(contorno_fundo)

        if area_fundo < area_imagem * 0.08:
            print("Fundo rosa detectado pequeno demais para segmentacao confiavel.")
            return []

        # Cria uma máscara sólida apenas do contorno do fundo principal
        mascara_area_fundo = np.zeros((altura, largura), dtype=np.uint8)
        cv2.drawContours(mascara_area_fundo, [contorno_fundo], -1, 255, -1)

        # O SEGREDO AQUI: Ele inverte a máscara rosa (o que não é rosa vira branco) e cruza com a área do fundo.
        # Assim ele encontra objetos não-rosas que estão DENTRO da área rosa.
        mascara_objetos = cv2.bitwise_and(
            cv2.bitwise_not(mascara_rosa),
            mascara_area_fundo,
        )

        # Limpa o resultado final
        kernel_objetos = np.ones((5, 5), np.uint8)
        mascara_objetos = cv2.morphologyEx(mascara_objetos, cv2.MORPH_OPEN, kernel_objetos)
        mascara_objetos = cv2.morphologyEx(mascara_objetos, cv2.MORPH_CLOSE, kernel_objetos)

        # Acha os contornos dos objetos descobertos
        contornos, _ = cv2.findContours(
            mascara_objetos,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        recortes = []
        area_minima = max(450, int(area_imagem * 0.001))
        area_maxima = int(area_imagem * 0.20)

        # =====================================================================
        # INTEGRAÇÃO DO AUDITOR DE BLOBS (WATERSHED LOCALIZADO)
        # =====================================================================
        novos_contornos = []
        for contorno in contornos:
            area = cv2.contourArea(contorno)

            # Se for menor que a área mínima, descarta direto (sujeiras)
            if area < area_minima:
                continue

            perimetro = cv2.arcLength(contorno, True)
            if perimetro == 0:
                continue

            circularidade = 4 * m.pi * area / (perimetro ** 2)
            x, y, w, h = cv2.boundingRect(contorno)
            proporcao = w / float(h)

            # CONDIÇÃO DE ATIVAÇÃO:
            # Se o contorno falhar nas regras geométricas (forma irregular ou esticada)
            # E tiver tamanho suficiente para conter pelo menos 1.5 peças (evita quebrar peças isoladas)
            if (proporcao < 0.60 or proporcao > 1.40 or circularidade < 0.35) and area > (area_minima * 1.5):
                print(
                    f"\n  [!] BLOB DETECTADO (Área: {area:.0f}px | Proporção: {proporcao:.2f} | Circularidade: {circularidade:.2f})")
                print("  [!] Executando Watershed cirúrgico para separar as peças...")

                # Criamos uma máscara local contendo exclusivamente este contorno problemático
                mascara_local = np.zeros(mascara_objetos.shape, dtype=np.uint8)
                cv2.drawContours(mascara_local, [contorno], -1, 255, -1)

                # Executa a separação apenas nessa região do blob
                labels = self.separar_blob_fundido(mascara_local)
                valores_unicos = np.unique(labels)

                temp_conts = []
                for val in valores_unicos:
                    if val == 0:
                        continue  # Ignora o fundo

                    # Isola a submáscara da peça separada
                    sub_mascara = (labels == val).astype(np.uint8) * 255
                    sub_conts, _ = cv2.findContours(sub_mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if sub_conts:
                        temp_conts.extend(sub_conts)

                # Se o algoritmo conseguiu quebrar com sucesso em 2 ou mais peças circulares
                if len(temp_conts) > 1:
                    print(f"  [!] Sucesso! O blob foi subdividido em {len(temp_conts)} novas peças isoladas.")
                    novos_contornos.extend(temp_conts)
                else:
                    # Se falhar em subdividir, mantém o contorno original para avaliação posterior
                    novos_contornos.append(contorno)
            else:
                # Se a peça for normal ou pequena demais para ser um blob, mantém intacto
                novos_contornos.append(contorno)

        # Substitui a lista de contornos pelos contornos filtrados e processados pelo Watershed
        contornos = novos_contornos
        # =====================================================================

        # Ordena os contornos (basicamente da esquerda pra direita, cima pra baixo)
        contornos = sorted(
            contornos,
            key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]),
        )

        # Analisa cada potencial objeto encontrado
        for contorno in contornos:
            area = cv2.contourArea(contorno)

            # Se for muito pequeno ou muito grande, ignora (provavelmente é sujeira ou falha)
            if area < area_minima or area > area_maxima:
                continue

            perimetro = cv2.arcLength(contorno, True)
            if perimetro == 0:
                continue

            # Calcula se a forma se parece com um círculo (peças redondas)
            circularidade = 4 * m.pi * area / (perimetro ** 2)
            # Pega as coordenadas para desenhar um quadrado em volta do objeto
            x, y, w, h = cv2.boundingRect(contorno)

            if w < 20 or h < 20:
                continue

            # Verifica a proporção (Largura/Altura). Se não for próximo a 1 (um quadrado perfeito),
            # significa que não é uma peça redonda vista de cima, então descarta.
            proporcao = w / float(h)
            if proporcao < 0.60 or proporcao > 1.40:
                continue

            if circularidade < 0.35:
                continue

            # Adiciona uma margem extra no recorte para a peça não ficar apertada
            margem = 15
            x1 = max(x - margem, 0)
            y1 = max(y - margem, 0)
            x2 = min(x + w + margem, largura)
            y2 = min(y + h + margem, altura)

            # Recorta exatamente o quadradinho da foto original onde a peça está
            recorte = imagem_original[y1:y2, x1:x2]
            if recorte.size == 0:
                continue

            # Salva esse pequeno recorte no HD para a IA poder analisá-lo e adiciona na lista
            caminho_recorte = self._proximo_caminho_recorte()
            cv2.imwrite(caminho_recorte, recorte)
            recortes.append(caminho_recorte)

            # Desenha quadrados verdes na imagem de "debug" para você ver onde o sistema encontrou peças
            indice_visual = len(recortes) - 1
            cv2.rectangle(imagem_debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                imagem_debug,
                str(indice_visual),
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        # Salva a foto cheia de quadrados verdes para facilitar o entendimento caso algo dê errado
        caminho_debug = os.path.join(self.pasta_debug, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)

        print(f"Objetos por fundo rosa detectados: {len(recortes)}")
        print(f"Imagem debug salva em: {caminho_debug}")
        return recortes

    # Terceiro método de busca: Usa a função clássica HoughCircles do OpenCV (matemática pura para círculos)
    def detectar_circulos_hough(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem nao detectada.")
            return []

        imagem_debug = imagem.copy()
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(cinza, 5)

        # Aplica a transformada de Hough (Procura especificamente círculos nos gradientes de imagem)
        circulos = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=50,  # Distância mínima entre os centros de dois círculos
            param1=50,  # Sensibilidade das bordas
            param2=25,  # Quantos "votos" o círculo precisa pra ser considerado real (menor acha mais, porém falsos)
            minRadius=30,  # Raio mínimo da peça
            maxRadius=90,  # Raio máximo da peça
        )

        recortes = []

        if circulos is not None:
            circulos = circulos[0].astype("int")

            for x, y, r in circulos:
                # Com base no raio (r) e no centro (x,y) encontrado, cria a caixa de recorte
                margem = 15
                x1 = max(x - r - margem, 0)
                y1 = max(y - r - margem, 0)
                x2 = min(x + r + margem, imagem.shape[1])
                y2 = min(y + r + margem, imagem.shape[0])

                recorte = imagem[y1:y2, x1:x2]
                caminho_recorte = self._proximo_caminho_recorte()

                cv2.imwrite(caminho_recorte, recorte)
                recortes.append(caminho_recorte)
                cv2.circle(imagem_debug, (x, y), r, (0, 255, 0), 2)

        caminho_debug = os.path.join(self.pasta_debug, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)

        print(f"Circulos detectados: {len(recortes)}")
        print(f"Imagem debug salva em: {caminho_debug}")
        return recortes

    # Segundo método de busca: Usa a detecção de bordas (Canny) e analisa a forma sem depender de fundo colorido
    def detectar_objetos_redondos(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem nao detectada.")
            return []

        imagem_original = imagem.copy()
        imagem_debug = imagem.copy()

        # O mesmo processo básico: escala de cinza, borra para suavizar, acha as bordas, grossa e fina
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(cinza, (7, 7), 0)
        bordas = cv2.Canny(blur, 20, 80)
        bordas = cv2.dilate(bordas, None, iterations=2)
        bordas = cv2.erode(bordas, None, iterations=1)

        # Encontra as ilhas criadas pelas bordas detectadas
        contornos, _ = cv2.findContours(
            bordas,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        recortes = []

        # Verifica se o contorno achado parece ou não com a peça do jogo
        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area < 400:  # Se for menor que 400 pixels, ignora (poeira, reflexo, etc.)
                continue

            perimetro = cv2.arcLength(contorno, True)
            if perimetro == 0:
                continue

            circularidade = 4 * m.pi * area / (perimetro ** 2)
            x, y, w, h = cv2.boundingRect(contorno)
            proporcao = w / float(h)

            # Descarta formatos muito esticados (retangulares)
            if proporcao < 0.65 or proporcao > 1.35:
                continue

            # Descarta contornos muito esburacados/quadrados (tem que ser bem circular)
            if circularidade < 0.40:
                continue

            margem = 15
            x1 = max(x - margem, 0)
            y1 = max(y - margem, 0)
            x2 = min(x + w + margem, imagem.shape[1])
            y2 = min(y + h + margem, imagem.shape[0])

            # Recorta e salva a peça encontrada
            recorte = imagem_original[y1:y2, x1:x2]
            caminho_recorte = self._proximo_caminho_recorte()

            cv2.imwrite(caminho_recorte, recorte)
            recortes.append(caminho_recorte)

            indice_visual = len(recortes) - 1
            cv2.rectangle(imagem_debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                imagem_debug,
                str(indice_visual),
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        caminho_debug = os.path.join(self.pasta_debug, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)

        print(f"Objetos redondos detectados: {len(recortes)}")
        print(f"Imagem debug salva em: {caminho_debug}")
        return recortes

    # Função de estabilização da câmera (usado para detecção de movimento/mudança na cena).
    # Ela espera X frames se passarem sem detectar grande variação de pixels e então salva esse fundo como "vazio".
    def esperar_estabilizar_fundo(self, frames=30, tolerancia=300):
        historico = []
        self.background = None

        while True:
            ret, frame = self.imagem.read()
            if not ret:
                continue

            self.processamento(frame)
            cv2.imshow("Leitor", self.desenhar_linhas_auxiliares(self.frame))
            tecla = cv2.waitKey(1) & 0xFF

            if tecla in (ord("q"), 27):
                return False

            if self.background is None:
                self.background = self.Cinza.copy()
                continue

            # Chama a função de diferença para ver o quanto a cena mudou comparado ao fundo inicial
            self.diferenca()
            historico.append(self.contagem)

            if len(historico) > frames:
                historico.pop(0)

            # Se depois de 30 frames a oscilação de pixels que mudaram foi pequena (menor que tolerancia), significa estabilidade.
            if len(historico) == frames:
                variacao = max(historico) - min(historico)

                if variacao < tolerancia:
                    self.background = self.Cinza.copy()
                    self.contagem = 0
                    self.ruido_base = 0
                    print("Background salvo com camera estabilizada.")
                    return True

    # Compara a imagem atual em cinza com a imagem salva de background (fundo)
    # Útil para sistemas que ativam sozinhos quando você coloca algo sob a câmera
    def diferenca(self):
        if self.background is None:
            self.background = self.Cinza.copy()
            self.contagem = 0
            return self.contagem

        # Calcula a diferença absoluta de cada pixel (subtração)
        diferenca = cv2.absdiff(self.background, self.Cinza)
        # O que for muito diferente (maior que 30), vira branco absoluto, senão preto
        thresh = cv2.threshold(diferenca, 30, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)
        # Conta quantos pixels brancos (alterados) existem na tela
        self.contagem = cv2.countNonZero(thresh)
        return self.contagem

    # Guarda todo o resultado da detecção nas tabelas do banco de dados (SQLite)
    def salvar_resultado_banco(self, contagem, resultados, caminho_foto):
        criado_em = time.strftime("%Y-%m-%d %H:%M:%S")
        contagem_json = json.dumps(dict(contagem), ensure_ascii=True)

        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()
            # Salva o evento geral (Data, A foto inteira salva e o Total em JSON)
            cursor.execute(
                """
                INSERT INTO analises (caminho_foto, contagem_json, criado_em)
                VALUES (?, ?, ?)
                """,
                (caminho_foto, contagem_json, criado_em),
            )
            analise_id = cursor.lastrowid  # Pega o ID único gerado para esta analise

            # Salva os itens individuais, atrelando eles à Análise mestre pelo "analise_id"
            for item in resultados:
                cursor.execute(
                    """
                    INSERT INTO analise_itens (analise_id, caminho_recorte, classe_prevista)
                    VALUES (?, ?, ?)
                    """,
                    (analise_id, item["recorte"], item["classe"]),
                )

            conexao.commit()

        print(f"Resultado salvo no banco: analise {analise_id}")

    # Função principal de interação para o usuário - Abre a câmera em tela
    def camera(self):
        if not self.imagem.isOpened():
            print("Nao foi possivel abrir a camera.")
            return Counter()

        try:
            print("Camera aberta. Pressione ESPACO para capturar ou Q/ESC para sair.")

            while True:
                # Pega a foto instantânea (frame) contínua da webcam
                ret, frame = self.imagem.read()
                if not ret:
                    continue

                self.processamento(frame)
                frame_exibicao = self.desenhar_linhas_auxiliares(self.frame.copy())
                # Coloca na tela os botões de atalho
                cv2.putText(
                    frame_exibicao,
                    "ESPACO: capturar | ENTER/C: capturar | Q/ESC: sair",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                )

                cv2.imshow("Leitor", frame_exibicao)
                tecla = cv2.waitKey(1) & 0xFF

                # Botão de Sair ('q', 'Q' ou botão 'Esc')
                if tecla in (ord("q"), ord("Q"), 27):
                    print("Captura cancelada.")
                    return Counter()

                # Botão de Captura (Barra de Espaço, Enter, 'c' ou 'C')
                if tecla in (32, 13, ord("c"), ord("C")):
                    # Cria um nome para a foto contendo Ano Mês Dia _ Hora Minuto Segundo
                    nome_arquivo = time.strftime("foto_final_%Y%m%d_%H%M%S.png")
                    self.caminho_foto = os.path.join(self.pasta_destino, nome_arquivo)
                    # Salva a imagem congelada na pasta de Fotos
                    cv2.imwrite(self.caminho_foto, self.frame)
                    print(f"Foto final salva em: {self.caminho_foto}")
                    # Chama o método que fará toda a mágica da inteligência artificial
                    return self.analisar_foto(self.caminho_foto)
        finally:
            # Em caso de qualquer quebra do programa, libera a memória da câmera e fecha janelas
            self.imagem.release()
            cv2.destroyAllWindows()


# Ponto de entrada padrão do Python.
# Quando você aperta para rodar este arquivo, é aqui que o código começa a trabalhar.
if __name__ == "__main__":
    obj = Analise()  # Cria a classe inteira instanciando o sistema
    obj.camera()  # Pede para abrir a webcam