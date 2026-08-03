# ==============================================================================
# IMPORTAÇÃO DE BIBLIOTECAS NATIVAS E DE TERCEIROS
# ==============================================================================
# Importação do módulo JSON para conversão e manipulação de dicionários/listas em formato de texto estruturado
import json

# Importação do módulo math para cálculos geométricos e trigonométricos (ex: cálculo da área circular e Pi)
import math as m

# Importação do módulo os para navegação e manipulação do sistema de arquivos do sistema operacional
import os

# Importação do sqlite3 para criação, leitura e gravação no banco de dados local da aplicação
import sqlite3

# Importação do módulo time para medição de tempo e geração de carimbos de data/hora (timestamps)
import time

# Importação da classe Counter da biblioteca collections para contagem rápida e eficiente de elementos em listas
from collections import Counter

# Importação do módulo ndimage do SciPy para operações morfológicas complexas e transformada de distância
from scipy import ndimage

# Importação da função peak_local_max para encontrar os picos/centros de objetos após a transformada de distância
from skimage.feature import peak_local_max

# Importação do algoritmo Watershed para separação morfológica de objetos adjacentes/fundidos
from skimage.segmentation import watershed

# Importação do OpenCV (cv2) para captura, processamento de imagem, conversão de cores e filtros visuais
import cv2

# Importação do NumPy para manipulação avançada de matrizes multidimensionais (imagens são matrizes BGR/RGB)
import numpy as np

# Importação do ecossistema TensorFlow para suporte de baixo nível à rede neural convolucional
import tensorflow as tf

# Importação do Keras para criação, compilação, treinamento e inferência do modelo de inteligência artificial
import keras

# ==============================================================================
# CONFIGURAÇÃO DE CLASSES E CATEGORIAS RECONHECIDAS PELA IA
# ==============================================================================
CLASSES_OBJETOS = [
    ("1", "ficha_branca_5", "Ficha branca numerada 5"),
    ("2", "ficha_vermelha_10", "Ficha vermelha numerada 10"),
    ("3", "ficha_verde_20", "Ficha verde numerada 20"),
    ("4", "ficha_azul_50", "Ficha azul numerada 50"),
    ("5", "ficha_preta_100", "Ficha preta numerada 100"),
    ("6", "dama_branca", "Peca branca solida"),
    ("7", "dama_preta", "Peca preta solida"),
]

# ==============================================================================
# DIMENSÕES FÍSICAS REAIS DA FOLHA ROSA DE REFERÊNCIA (CALIBRAÇÃO DE ESCALA)
# ==============================================================================
# Usadas apenas no instante da captura do fundo limpo (folha 100% visível,
# sem nenhuma peça) para converter a medida em pixels da folha detectada
# num fator físico único (mm por pixel), eliminando a dependência de
# altura/distância/zoom da câmera nas comparações de área.
FOLHA_LARGURA_MM = 210.0
FOLHA_ALTURA_MM = 297.0

# ==============================================================================
# HIPERPARÂMETROS E CONFIGURAÇÕES GLOBAIS DA REDE NEURAL
# ==============================================================================
IMG_SIZE = 120
NUM_CLASSES = len(CLASSES_OBJETOS)
EPOCAS = 30
BATCH_SIZE = 16
MIN_AMOSTRAS_POR_CLASSE = 10
VALIDATION_SPLIT = 0.2

# ==============================================================================
# METADADOS DE INTERFACE GRÁFICA (PAINEL VISUAL DE RESULTADOS)
# ==============================================================================
# ==============================================================================
# METADADOS DE INTERFACE GRÁFICA (PAINEL VISUAL DE RESULTADOS)
# ==============================================================================
METADADOS_RESULTADO = {
    "ficha_branca_5": {
        "linhas": ["PECAS BRANCAS NUMERADAS"],
        "singular": ["PECA BRANCA NUMERADA"],
        "badge": "5",
        "badge_bg": (243, 243, 243),
        "badge_fg": (88, 94, 108),
        "badge_borda": (201, 201, 201),
    },
    "ficha_vermelha_10": {
        "linhas": ["PECAS VERMELHAS NUMERADAS"],
        "singular": ["PECA VERMELHA NUMERADA"],
        "badge": "10",
        "badge_bg": (88, 89, 230),
        "badge_fg": (255, 255, 255),
        "badge_borda": (74, 76, 210),
    },
    "ficha_verde_20": {
        "linhas": ["PECAS VERDES NUMERADAS"],
        "singular": ["PECA VERDE NUMERADA"],
        "badge": "20",
        "badge_bg": (84, 172, 72),
        "badge_fg": (255, 255, 255),
        "badge_borda": (69, 148, 59),
    },
    "ficha_azul_50": {
        "linhas": ["PECAS AZUIS NUMERADAS"],
        "singular": ["PECA AZUL NUMERADA"],
        "badge": "50",
        "badge_bg": (205, 133, 59),
        "badge_fg": (255, 255, 255),
        "badge_borda": (178, 111, 46),
    },
    "ficha_preta_100": {
        "linhas": ["PECAS PRETAS NUMERADAS"],
        "singular": ["PECA PRETA NUMERADA"],
        "badge": "100",
        "badge_bg": (40, 44, 51),
        "badge_fg": (255, 255, 255),
        "badge_borda": (20, 22, 26),
    },
    "dama_branca": {
        "linhas": ["PECAS BRANCAS SOLIDAS"],
        "singular": ["PECA BRANCA SOLIDA"],
        "badge": "",
        "badge_bg": (245, 245, 245),
        "badge_fg": (255, 255, 255),
        "badge_borda": (201, 201, 201),
    },
    "dama_preta": {
        "linhas": ["PECAS PRETAS SOLIDAS"],
        "singular": ["PECA PRETA SOLIDA"],
        "badge": "",
        "badge_bg": (35, 37, 41),
        "badge_fg": (255, 255, 255),
        "badge_borda": (18, 20, 23),
    },
}


# ==============================================================================
# CLASSE PRINCIPAL: GERENCIAMENTO DE HARDWARE, VISÃO E APRENDIZADO
# ==============================================================================
class Analise:
    def __init__(
            self,
            pasta_destino=None,
            pasta_recortes=None,
            pasta_debug=None,
            carregar_modelo=True,
    ):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))

        self.pasta_destino = pasta_destino or os.path.join(self.base_dir, "Fotos")
        self.pasta_recortes = pasta_recortes or os.path.join(self.base_dir, "recortes")
        self.pasta_debug = pasta_debug or self.pasta_recortes
        self.pasta_dataset = os.path.join(self.base_dir, "dataset")

        self.caminho_modelo = os.path.join(self.base_dir, "modelo_objetos.keras")
        self.caminho_banco = os.path.join(self.base_dir, "banco_objetos.db")

        os.makedirs(self.pasta_destino, exist_ok=True)
        os.makedirs(self.pasta_recortes, exist_ok=True)
        os.makedirs(self.pasta_dataset, exist_ok=True)

        for _, classe, _ in CLASSES_OBJETOS:
            os.makedirs(os.path.join(self.pasta_dataset, classe), exist_ok=True)

        self.imagem = cv2.VideoCapture(1)

        self.caminho_foto = ""
        self.background = None
        self.background_color = None
        self.time = None
        self.contagem = 0
        self.ruido_base = 0
        self.modelo = None
        self.area_referencia_atual = 5000
        # Referência física única (mm²) e fator de escala (mm/px), calculados
        # automaticamente a partir da folha rosa durante a captura do fundo
        # limpo. Enquanto None, os métodos de auditoria caem no comportamento
        # legado em pixels (compatibilidade caso a calibração ainda não tenha
        # ocorrido ou falhe).
        self.area_referencia_fisica_mm2 = None
        self.escala_mm_por_px = None

        self.qtd_objetos_esperada = 20

        self.indice_para_classe = {i: classe for i, (_, classe, _) in enumerate(CLASSES_OBJETOS)}
        self.classe_para_indice = {classe: i for i, classe in self.indice_para_classe.items()}

        self.indice_recorte = self._descobrir_proximo_indice(self.pasta_recortes)

        self.inicializar_banco()
        if carregar_modelo:
            self.carregar_modelo()

    # --------------------------------------------------------------------------
    # ALGORITMO WATERSHED: SEPARAÇÃO DE OBJETOS ADJACENTES/FUNDIDOS
    # --------------------------------------------------------------------------
    def separar_blob_fundido(self, mascara_blob, distancia_minima_picos=15):
        dist = ndimage.distance_transform_edt(mascara_blob)

        coords = peak_local_max(
            dist, min_distance=distancia_minima_picos, labels=mascara_blob
        )

        if len(coords) == 0:
            return np.zeros(dist.shape, dtype=int)

        marcadores = np.zeros(dist.shape, dtype=int)

        for i, (y, x) in enumerate(coords):
            marcadores[y, x] = i + 1

        labels = watershed(-dist, marcadores, mask=mascara_blob)
        return labels

    # --------------------------------------------------------------------------
    # BANCO DE DADOS: CRIAÇÃO E INICIALIZAÇÃO DE TABELAS SQLITE
    # --------------------------------------------------------------------------
    def inicializar_banco(self):
        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_imagens
                (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    classe TEXT NOT NULL,
                    caminho_imagem TEXT NOT NULL UNIQUE,
                    origem_captura TEXT,
                    criado_em TEXT NOT NULL
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS analises
                (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    caminho_foto TEXT NOT NULL,
                    contagem_json TEXT NOT NULL,
                    criado_em TEXT NOT NULL
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS analise_itens
                (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analise_id INTEGER NOT NULL,
                    caminho_recorte TEXT NOT NULL,
                    classe_prevista TEXT NOT NULL,
                    FOREIGN KEY (analise_id) REFERENCES analises (id)
                )
                """
            )
            conexao.commit()

    # --------------------------------------------------------------------------
    # CARREGAMENTO E INICIALIZAÇÃO DO MODELO DE IA
    # --------------------------------------------------------------------------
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

    # --------------------------------------------------------------------------
    # NAVEGAÇÃO DE ARQUIVOS E GERENCIAMENTO DE NOMES DE RECORTE
    # --------------------------------------------------------------------------
    def _descobrir_proximo_indice(self, pasta):
        maior_indice = -1

        if not os.path.exists(pasta):
            return 0

        for nome in os.listdir(pasta):
            if not nome.startswith("objeto_") or not nome.endswith(".png"):
                continue

            trecho = nome[7:-4]
            if trecho.isdigit():
                maior_indice = max(maior_indice, int(trecho))

        return maior_indice + 1

    def _proximo_caminho_recorte(self):
        caminho = os.path.join(
            self.pasta_recortes,
            f"objeto_{self.indice_recorte:04d}.png",
        )
        self.indice_recorte += 1
        return caminho

    # --------------------------------------------------------------------------
    # PRÉ-PROCESSAMENTO BÁSICO DE FRAME EM TEMPO REAL
    # --------------------------------------------------------------------------
    def processamento(self, frame):
        self.frame = frame.copy()
        self.Cinza = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        self.blur = cv2.GaussianBlur(self.Cinza, (7, 7), 0)
        self.bordas = cv2.Canny(self.blur, 20, 80)
        self.bordas = cv2.dilate(self.bordas, None, iterations=2)
        self.bordas = cv2.erode(self.bordas, None, iterations=1)

    # --------------------------------------------------------------------------
    # PREPARAÇÃO E NORMALIZAÇÃO DE TENSORES PARA A IA
    # --------------------------------------------------------------------------
    def preparar_imagem_para_modelo(self, caminho_imagem):
        imagem = cv2.imread(caminho_imagem)

        if imagem is None:
            return None

        imagem = cv2.resize(imagem, (IMG_SIZE, IMG_SIZE))
        imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
        imagem = imagem.astype("float32") / 255.0

        return np.expand_dims(imagem, axis=0)

    def _preparar_imagem_treino(self, caminho_imagem):
        imagem = cv2.imread(caminho_imagem)

        if imagem is None:
            return None

        imagem = cv2.resize(imagem, (IMG_SIZE, IMG_SIZE))
        imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
        return imagem.astype("float32") / 255.0

    # --------------------------------------------------------------------------
    # INFERÊNCIA E CLASSIFICAÇÃO DE RECORTE INDIVIDUAL
    # --------------------------------------------------------------------------
    def classificar_recorte(self, caminho_recorte):
        classe, _ = self.classificar_recorte_com_confianca(caminho_recorte)
        return classe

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

        probabilidades = self.modelo.predict(tensor, verbose=0)[0]

        indice_previsto = int(np.argmax(probabilidades))
        confianca = float(probabilidades[indice_previsto])
        classe = self.indice_para_classe[indice_previsto]

        print(f"Classe: {classe} | Confianca: {confianca:.1%}")
        return classe, confianca

    # --------------------------------------------------------------------------
    # MONTAGEM DO DATASET A PARTIR DO BANCO DE DADOS
    # --------------------------------------------------------------------------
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

        X = []
        y = []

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
        y = keras.utils.to_categorical(y, NUM_CLASSES)

        return X, y

    def obter_dados_treinamento(self):
        return self.carregar_dataset_para_treino()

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

    # --------------------------------------------------------------------------
    # ARQUITETURA DA REDE NEURAL CONVOLUCIONAL (CNN)
    # --------------------------------------------------------------------------
    def _construir_modelo(self):
        modelo = keras.Sequential([
            keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.2),
            keras.layers.RandomZoom(0.2),
            keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ])

        modelo.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        return modelo

    # --------------------------------------------------------------------------
    # AUTO-TREINAMENTO E PIPELINE COMPLETO DE AJUSTE
    # --------------------------------------------------------------------------
    def atualizar_modelo_automaticamente(self):
        contagens = self.obter_contagens_dataset()
        classes_com_dados = {
            classe: quantidade
            for classe, quantidade in contagens.items()
            if quantidade > 0 and classe in self.classe_para_indice
        }

        if len(classes_com_dados) < 2:
            print("Ainda nao ha pelo menos 2 classes com dados para treinar o modelo TensorFlow.")
            return False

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

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=6,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                verbose=1,
            ),
        ]

        historico = self.modelo.fit(
            X,
            y,
            epochs=EPOCAS,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,
            shuffle=True,
            callbacks=callbacks,
            verbose=1,
        )

        self.modelo.save(self.caminho_modelo)

        print(f"Modelo TensorFlow atualizado com {len(X)} amostras.")
        print(f"Modelo TensorFlow salvo em: {self.caminho_modelo}")
        print(f"Classes com dados: {', '.join(sorted(classes_com_dados))}")
        return True

    # --------------------------------------------------------------------------
    # AUDITORIA DE IMAGENS: QUARENTENA E VERIFICAÇÃO VISUAL
    # --------------------------------------------------------------------------
    def salvar_na_quarentena(self, resultados):
        import shutil
        pasta_quarentena = os.path.join(self.base_dir, "Quarentena")
        os.makedirs(pasta_quarentena, exist_ok=True)

        for _, classe, _ in CLASSES_OBJETOS:
            os.makedirs(os.path.join(pasta_quarentena, classe), exist_ok=True)

        for item in resultados:
            caminho_origem = item["recorte"]
            classe_final = item["classe"]

            nome_arquivo = os.path.basename(caminho_origem)
            caminho_destino = os.path.join(pasta_quarentena, classe_final, nome_arquivo)

            if os.path.exists(caminho_origem) and not os.path.exists(caminho_destino):
                shutil.copy(caminho_origem, caminho_destino)

    def exibir_status_quarentena(self):
        pasta_quarentena = os.path.join(self.base_dir, "Quarentena")
        print("\n=========================================")
        print("  STATUS DA QUARENTENA (META: 10)")
        print("=========================================")

        todas_prontas = True

        for _, classe, _ in CLASSES_OBJETOS:
            caminho_classe = os.path.join(pasta_quarentena, classe)

            if os.path.exists(caminho_classe):
                quantidade = len([f for f in os.listdir(caminho_classe) if f.endswith(".png")])
            else:
                quantidade = 0

            status = "[✓]" if quantidade >= 10 else "[ ]"
            aviso = "(PRONTO!)" if quantidade >= 10 else ""

            if quantidade < 10:
                todas_prontas = False

            print(f" {status} {classe.ljust(17)} : {quantidade:02d}/10 {aviso}")

        print("=========================================\n")

        if todas_prontas:
            print("  [✓✓✓] META ATINGIDA EM TODAS AS CLASSES! [✓✓✓]")
            print("  1. Abra a pasta 'Quarentena' no Windows.")
            print("  2. Faca a auditoria visual (delete imagens borradas ou erradas).")
            print("  3. Rode o script 'coletar_dataset.py' para treinar a IA.")
            print("=========================================\n")

    # --------------------------------------------------------------------------
    # FLUXO MESTRE DE ANÁLISE DE FOTO COMPLETO
    # --------------------------------------------------------------------------
    def analisar_foto(self, caminho_foto):
        if not os.path.exists(caminho_foto):
            print("Erro: o arquivo de imagem nao foi encontrado.")
            return Counter()

        QTD = self.qtd_objetos_esperada
        candidatos = []

        # TENTATIVA 1 (método principal): Subtração de Fundo Relativa.
        recortes_subtracao = self.detectar_objetos_por_fundo_rosa(caminho_foto)
        candidatos.append(("subtracao_fundo", recortes_subtracao))

        if len(recortes_subtracao) == QTD:
            recortes = recortes_subtracao
        else:
            print(
                f"Subtração de Fundo encontrou {len(recortes_subtracao)}/{QTD} objetos esperados "
                f"(precisa ser exato). Tentando contornos geometricos (Canny)..."
            )
            recortes_canny = self.detectar_objetos_redondos(caminho_foto)
            candidatos.append(("canny", recortes_canny))

            if len(recortes_canny) == QTD:
                recortes = recortes_canny
            else:
                print(
                    f"Canny encontrou {len(recortes_canny)}/{QTD} objetos esperados "
                    f"(precisa ser exato). Tentando HoughCircles..."
                )
                recortes_hough = self.detectar_circulos_hough(caminho_foto)
                candidatos.append(("hough", recortes_hough))

                if len(recortes_hough) == QTD:
                    recortes = recortes_hough
                else:
                    candidatos_sem_excesso = [
                        (nome, lista) for nome, lista in candidatos if len(lista) <= QTD
                    ]
                    if candidatos_sem_excesso:
                        nome, recortes = max(candidatos_sem_excesso, key=lambda item: len(item[1]))
                    else:
                        nome, recortes = min(candidatos, key=lambda item: len(item[1]))
                    print(
                        f"Nenhum metodo bateu o valor exato de {QTD}. "
                        f"Usando o resultado de '{nome}' ({len(recortes)} objetos), "
                        f"o mais proximo sem ultrapassar o limite quando possivel."
                    )

        resultados = []

        for objeto in recortes:
            caminho_recorte = objeto["caminho"]
            area_contorno_px = objeto["area_px"]

            classe, confianca = self.classificar_recorte_com_confianca(caminho_recorte)

            # Fonte única de verdade: a área real do objeto, medida uma única vez
            # no momento da detecção (cv2.contourArea / área do círculo do Hough).
            # As auditorias abaixo não recalculam nada a partir do recorte salvo
            # em disco — que tem margem extra só para ajudar a CNN.
            classe, confianca = self.validar_cor_dominante(classe, confianca, caminho_recorte, area_contorno_px)
            classe, confianca = self.validar_desempate_fisico(classe, confianca, area_contorno_px)

            resultados.append(
                {
                    "recorte": caminho_recorte,
                    "classe": classe,
                    "confianca": confianca,
                }
            )
            print(f"Recorte salvo: {caminho_recorte}")
            print(f"Classe final: {classe} | Confianca: {confianca:.1%}\n")

        contagem = Counter(item["classe"] for item in resultados)

        print("Resultado final:")
        if contagem:
            for classe, quantidade in contagem.items():
                print(f"{classe}: {quantidade}")
        else:
            print("Nenhum objeto detectado.")

        self.salvar_resultado_banco(contagem, resultados, caminho_foto)
        self.salvar_na_quarentena(resultados)
        self.exibir_status_quarentena()
        self.exibir_janela_resultado(contagem)
        return contagem

    # --------------------------------------------------------------------------
    # AUDITORIA FÍSICA SOBERANA: DESEMPATE POR ÁREA REAL (PIXELS)
    # --------------------------------------------------------------------------
    def validar_desempate_fisico(self, classe_ia, confianca_ia, area_real_px):
        if confianca_ia >= 0.75:
            return classe_ia, confianca_ia

        # area_real_px é a área real do contorno (cv2.contourArea), medida uma
        # única vez no momento da detecção e propagada até aqui — nunca mais
        # recalculada a partir do tamanho do recorte/PNG salvo em disco.

        # Referência única e física (mm²) sempre que a folha foi calibrada
        # nesta sessão. Sem calibração disponível, cai no comportamento
        # legado em pixels (compatibilidade).
        if self.escala_mm_por_px and self.area_referencia_fisica_mm2:
            unidade = "mm2"
            area_real = area_real_px * (self.escala_mm_por_px ** 2)
            LIMITE_AREA_DAMA = self.area_referencia_fisica_mm2 * 0.84
        else:
            unidade = "px"
            area_real = area_real_px
            LIMITE_AREA_DAMA = self.area_referencia_atual * 0.84

        if "preta" in classe_ia:
            if area_real < LIMITE_AREA_DAMA and classe_ia != "dama_preta":
                print(f"\n  [!] AUDITORIA SOBERANA (PEÇA PRETA):")
                print(f"  [!] IA ignorada. Classificou como {classe_ia} ({confianca_ia:.1%}),")
                print(f"  [!] mas a massa real da peça circular é de {area_real:.0f}{unidade}.")
                print("  [!] Decisão Física: Reclassificado definitivamente para -> dama_preta")
                return "dama_preta", 1.0

            elif area_real >= LIMITE_AREA_DAMA and classe_ia != "ficha_preta_100":
                print(f"\n  [!] AUDITORIA SOBERANA (PEÇA PRETA):")
                print(f"  [!] IA ignorada. Classificou como {classe_ia} ({confianca_ia:.1%}),")
                print(f"  [!] mas a massa real da peça circular é de {area_real:.0f}{unidade}.")
                print("  [!] Decisão Física: Reclassificado definitivamente para -> ficha_preta_100")
                return "ficha_preta_100", 1.0

        elif "branca" in classe_ia:
            if area_real < LIMITE_AREA_DAMA and classe_ia != "dama_branca":
                print(f"\n  [!] AUDITORIA SOBERANA (PEÇA BRANCA):")
                print(f"  [!] IA ignorada. Classificou como {classe_ia} ({confianca_ia:.1%}),")
                print(f"  [!] mas a massa real da peça circular é de {area_real:.0f}{unidade}.")
                print("  [!] Decisão Física: Reclassificado definitivamente para -> dama_branca")
                return "dama_branca", 1.0

            elif area_real >= LIMITE_AREA_DAMA and classe_ia != "ficha_branca_5":
                print(f"\n  [!] AUDITORIA SOBERANA (PEÇA BRANCA):")
                print(f"  [!] IA ignorada. Classificou como {classe_ia} ({confianca_ia:.1%}),")
                print(f"  [!] mas a massa real da peça circular é de {area_real:.0f}{unidade}.")
                print("  [!] Decisão Física: Reclassificado definitivamente para -> ficha_branca_5")
                return "ficha_branca_5", 1.0

        return classe_ia, confianca_ia

    # --------------------------------------------------------------------------
    # AUDITORIA DE COR: ANÁLISE DE SATURAÇÃO E BRILHO NO ESPAÇO HSV
    # --------------------------------------------------------------------------
    def validar_cor_dominante(self, classe_ia, confianca_ia, caminho_recorte, area_real_px):
        LIMIAR_CONFIANCA_COR = 0.60
        LIMIAR_SATURACAO_NEUTRO = 40
        LIMIAR_VALOR_BRANCO = 130

        if confianca_ia >= LIMIAR_CONFIANCA_COR:
            return classe_ia, confianca_ia

        imagem = cv2.imread(caminho_recorte)
        if imagem is None:
            return classe_ia, confianca_ia

        hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
        altura_recorte, largura_recorte = hsv.shape[:2]

        y1, y2 = int(altura_recorte * 0.30), int(altura_recorte * 0.70)
        x1, x2 = int(largura_recorte * 0.30), int(largura_recorte * 0.70)
        centro = hsv[y1:y2, x1:x2]

        if centro.size == 0:
            return classe_ia, confianca_ia

        saturacao_media = float(np.median(centro[:, :, 1]))
        valor_medio = float(np.median(centro[:, :, 2]))

        if saturacao_media < LIMIAR_SATURACAO_NEUTRO:
            cor_fisica = "branca" if valor_medio >= LIMIAR_VALOR_BRANCO else "preta"
            cor_ia = "branca" if "branca" in classe_ia else ("preta" if "preta" in classe_ia else "colorida")

            if cor_fisica != cor_ia:
                # Mesma referência física (mm²) e mesma proporção (0.84) usadas
                # em validar_desempate_fisico — e agora também a mesma fonte de
                # área (area_real_px, o contorno real do objeto, nunca o
                # tamanho do recorte/PNG salvo em disco).
                if self.escala_mm_por_px and self.area_referencia_fisica_mm2:
                    area = area_real_px * (self.escala_mm_por_px ** 2)
                    LIMITE_AREA = self.area_referencia_fisica_mm2 * 0.84
                else:
                    # Fallback sem calibração: mesma referência física em px²
                    # usada em validar_desempate_fisico (self.area_referencia_atual).
                    # O antigo limite fixo de 5500px, que comparava a área do
                    # recorte (com margem) contra um número arbitrário, foi
                    # removido — ele não era compatível em escala com
                    # area_real_px (área do contorno, sem margem).
                    area = area_real_px
                    LIMITE_AREA = self.area_referencia_atual * 0.84

                if cor_fisica == "branca":
                    classe_corrigida = "dama_branca" if area < LIMITE_AREA else "ficha_branca_5"
                else:
                    classe_corrigida = "dama_preta" if area < LIMITE_AREA else "ficha_preta_100"

                print(f"\n  [!] AUDITORIA DE COR: IA previu {classe_ia} ({confianca_ia:.1%})")
                print(
                    f"  [!] Prova Física: Peça é neutra (S={saturacao_media:.0f}). Brilho (V)={valor_medio:.0f} -> {cor_fisica.upper()}")
                print(f"  [!] Decisão de Cor: Reclassificado para -> {classe_corrigida}")
                return classe_corrigida, confianca_ia

        return classe_ia, confianca_ia

    # --------------------------------------------------------------------------
    # RENDERIZAÇÃO DA INTERFACE GRÁFICA DO PAINEL DE RESULTADOS
    # --------------------------------------------------------------------------
    def criar_painel_resultado(self, contagem):
        # Altura expandida (425px) para acomodar a nova área de soma e o divisor
        painel = np.zeros((425, 295, 3), dtype=np.uint8)

        # Fundo claro levemente aquecido (off-white) idêntico ao modelo
        painel[:] = (248, 246, 243)

        # Borda externa do painel
        cv2.rectangle(painel, (0, 0), (294, 424), (220, 215, 210), 1)

        y = 30
        for _, classe, _ in CLASSES_OBJETOS:
            meta = METADADOS_RESULTADO[classe]
            quantidade = int(contagem.get(classe, 0))

            # 1. Badge / Ícone da Esquerda (Círculo)
            centro = (28, y)
            cv2.circle(painel, centro, 13, meta["badge_bg"], -1, lineType=cv2.LINE_AA)
            cv2.circle(painel, centro, 13, meta["badge_borda"], 1, lineType=cv2.LINE_AA)

            if meta["badge"]:
                deslocamento_x = -8 if len(meta["badge"]) >= 3 else (-6 if len(meta["badge"]) == 2 else -4)
                cv2.putText(
                    painel,
                    meta["badge"],
                    (centro[0] + deslocamento_x, centro[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    meta["badge_fg"],
                    2,
                    lineType=cv2.LINE_AA,
                )

            # 2. Rótulo da Peça (Ajusta Singular / Plural dinamicamente)
            linhas = meta["singular"] if quantidade == 1 and "singular" in meta else meta["linhas"]
            texto_y = y - 2 if len(linhas) == 1 else y - 8
            for linha in linhas:
                cv2.putText(
                    painel,
                    linha,
                    (52, texto_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (58, 62, 70),
                    2,
                    lineType=cv2.LINE_AA,
                )
                texto_y += 16

            # 3. Pílula de Quantidade (Direita)
            qtd_str = str(quantidade)
            px1, py1, px2, py2 = 252, y - 11, 282, y + 11
            cv2.rectangle(painel, (px1, py1), (px2, py2), (235, 235, 235), -1, lineType=cv2.LINE_AA)

            largura_txt = len(qtd_str) * 8
            x_txt = px1 + (px2 - px1 - largura_txt) // 2
            cv2.putText(
                painel,
                qtd_str,
                (x_txt, y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (35, 38, 42),
                2,
                lineType=cv2.LINE_AA,
            )

            y += 46

        # --- SEPARADOR VISUAL TRACEJADO ---
        y_div = 352
        for x_dash in range(15, 280, 8):
            cv2.line(painel, (x_dash, y_div), (x_dash + 4, y_div), (200, 200, 200), 1, lineType=cv2.LINE_AA)

        # --- CÁLCULO AUTOMÁTICO DO VALOR MONETÁRIO DAS FICHAS NUMERADAS ---
        VALORES_FICHAS = {
            "ficha_branca_5": 5,
            "ficha_vermelha_10": 10,
            "ficha_verde_20": 20,
            "ficha_azul_50": 50,
            "ficha_preta_100": 100,
        }
        # Considera estritamente os dados já calculados (contagem) e exclui as damas
        total_monetario = sum(int(contagem.get(k, 0)) * valor for k, valor in VALORES_FICHAS.items())

        # --- NOVA SEÇÃO DE EXIBIÇÃO DA SOMA ---
        y_total = 388
        centro_total = (28, y_total)

        # Badge escuro com ícone Somatório (Sigma)
        cv2.circle(painel, centro_total, 13, (42, 45, 52), -1, lineType=cv2.LINE_AA)

        pontos_sigma = np.array([
            [32, y_total - 6],
            [23, y_total - 6],
            [27, y_total],
            [23, y_total + 6],
            [32, y_total + 6]
        ], np.int32)
        cv2.polylines(painel, [pontos_sigma], False, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        # Texto descritivo da soma
        cv2.putText(
            painel,
            "SOMA DOS VALORES DAS",
            (52, y_total - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (58, 62, 70),
            2,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            painel,
            "PECAS NUMERADAS",
            (52, y_total + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (58, 62, 70),
            2,
            lineType=cv2.LINE_AA,
        )

        # Container do Valor Total
        total_str = str(total_monetario)
        largura_pílula = max(34, len(total_str) * 10 + 10)
        px1_t, px2_t = 282 - largura_pílula, 282
        py1_t, py2_t = y_total - 12, y_total + 12

        cv2.rectangle(painel, (px1_t, py1_t), (px2_t, py2_t), (235, 235, 235), -1, lineType=cv2.LINE_AA)

        largura_txt_t = len(total_str) * 9
        x_txt_t = px1_t + (px2_t - px1_t - largura_txt_t) // 2
        cv2.putText(
            painel,
            total_str,
            (x_txt_t, y_total + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 22, 26),
            2,
            lineType=cv2.LINE_AA,
        )

        return painel

    def exibir_janela_resultado(self, contagem):
        painel = self.criar_painel_resultado(contagem)

        while True:
            cv2.imshow("Resultado da Leitura", painel)
            tecla = cv2.waitKey(30) & 0xFF

            if tecla in (ord("q"), 27, 13, 32):
                break

    def desenhar_linhas_auxiliares(self, frame):
        return frame

    def inspecionar_hsv(imagem, ponto, raio=10):
        hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
        x, y = ponto
        regiao = hsv[y - raio:y + raio, x - raio:x + raio]
        print("H:", regiao[:, :, 0].min(), regiao[:, :, 0].max())
        print("S:", regiao[:, :, 1].min(), regiao[:, :, 1].max())
        print("V:", regiao[:, :, 2].min(), regiao[:, :, 2].max())

    # --------------------------------------------------------------------------
    # DETECÇÃO MÉTODOS 1: EXTRAÇÃO POR SUBTRAÇÃO DE FUNDO RELATIVA
    # --------------------------------------------------------------------------
    def detectar_objetos_por_fundo_rosa(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem nao detectada.")
            return []

        imagem_original = imagem.copy()
        imagem_debug = imagem.copy()
        altura, largura = imagem.shape[:2]
        area_imagem = altura * largura

        # --- OBTENÇÃO DA IMAGEM DE FUNDO DE REFERÊNCIA ---
        fundo_ref = None
        if self.background_color is not None:
            fundo_ref = self.background_color
        else:
            caminho_fundo = os.path.join(self.pasta_destino, "fundo_base.png")
            if os.path.exists(caminho_fundo):
                fundo_ref = cv2.imread(caminho_fundo)
                # Este ramo é o caminho usado por coletar_dataset.py, que não
                # roda esperar_estabilizar_fundo() nesta execução. Recupera a
                # escala calibrada e persistida na sessão de análise anterior.
                if self.escala_mm_por_px is None:
                    self._carregar_calibracao()

        if fundo_ref is None:
            print("Aviso: Fundo base limpo nao encontrado. Impossivel realizar subtracao de fundo.")
            return []

        # Redimensiona fundo se houver divergência pontual de dimensão
        if fundo_ref.shape[:2] != (altura, largura):
            fundo_ref = cv2.resize(fundo_ref, (largura, altura))

        # --- CÁLCULO DA DIFERENÇA RELATIVA PIXEL A PIXEL ---
        diferenca_cor = cv2.absdiff(fundo_ref, imagem)
        diferenca_cinza = cv2.cvtColor(diferenca_cor, cv2.COLOR_BGR2GRAY)
        # --- CÁLCULO DA DIFERENÇA RELATIVA PIXEL A PIXEL ---
        diferenca_cor = cv2.absdiff(fundo_ref, imagem)
        diferenca_cinza = cv2.cvtColor(diferenca_cor, cv2.COLOR_BGR2GRAY)

        # =====================================================================
        # NOVA LÓGICA DE ROI (OPÇÃO 1): Isolar apenas o interior da folha rosa
        # =====================================================================
        # 1. Utiliza a mesma lógica de amostragem HSV da calibração para achar a folha no fundo
        hsv_fundo = cv2.cvtColor(fundo_ref, cv2.COLOR_BGR2HSV)
        y1_amostra, y2_amostra = int(altura * 0.35), int(altura * 0.65)
        x1_amostra, x2_amostra = int(largura * 0.35), int(largura * 0.65)
        amostra_fundo = hsv_fundo[y1_amostra:y2_amostra, x1_amostra:x2_amostra]

        if amostra_fundo.size > 0:
            matiz_medio = float(np.median(amostra_fundo[:, :, 0]))
            saturacao_media = float(np.median(amostra_fundo[:, :, 1]))

            # Limites HSV dinâmicos baseados na iluminação atual
            limite_inferior = np.array([max(matiz_medio - 15, 0), max(saturacao_media - 70, 30), 30], dtype=np.uint8)
            limite_superior = np.array([min(matiz_medio + 15, 179), 255, 255], dtype=np.uint8)

            mascara_folha_roi = cv2.inRange(hsv_fundo, limite_inferior, limite_superior)

            contornos_folha, _ = cv2.findContours(mascara_folha_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contornos_folha:
                maior_contorno_folha = max(contornos_folha, key=cv2.contourArea)

                # 2. Cria uma máscara preta e desenha a folha preenchida em branco
                mascara_roi_interna = np.zeros_like(diferenca_cinza)
                cv2.drawContours(mascara_roi_interna, [maior_contorno_folha], -1, 255, thickness=cv2.FILLED)

                # 3. Erode a máscara (margem de segurança para dentro).
                # Um kernel 15x15 ou 21x21 arranca as bordas/fita adesiva sem afetar o centro.
                kernel_erosao_roi = np.ones((10, 10), np.uint8)
                mascara_roi_interna = cv2.erode(mascara_roi_interna, kernel_erosao_roi, iterations=1)

                # 4. Aplica a máscara: tudo o que for borda externa zera (fica preto) na diferença
                diferenca_cinza = cv2.bitwise_and(diferenca_cinza, diferenca_cinza, mask=mascara_roi_interna)
        # =====================================================================

        # Binarização: oscilações pequenas de luz (<28) viram 0; modificações reais (fichas) viram 255
        _, mascara_objetos = cv2.threshold(diferenca_cinza, 28, 255, cv2.THRESH_BINARY)

        # Binarização: oscilações pequenas de luz (<28) viram 0; modificações reais (fichas) viram 255
        _, mascara_objetos = cv2.threshold(diferenca_cinza, 28, 255, cv2.THRESH_BINARY)

        # SALVAMENTO DA MÁSCARA TEMPORÁRIA FORA DA PASTA RECORTES (NO DIRETÓRIO RAIZ)
        cv2.imwrite(os.path.join(self.base_dir, "debug_mascara.jpg"), diferenca_cinza)

        # Fechamento e abertura morfológica para purificar a máscara
        kernel_fundo = np.ones((7, 7), np.uint8)
        mascara_objetos = cv2.morphologyEx(mascara_objetos, cv2.MORPH_CLOSE, kernel_fundo)
        mascara_objetos = cv2.morphologyEx(mascara_objetos, cv2.MORPH_OPEN, kernel_fundo)

        # Preenche vazios internos das peças para garantir contornos sólidos completos
        contornos_solidos, _ = cv2.findContours(
            mascara_objetos, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contornos_solidos:
            cv2.drawContours(mascara_objetos, [c], -1, 255, -1)

        # SALVAMENTO DA MÁSCARA LIMPA TEMPORÁRIA FORA DA PASTA RECORTES (NO DIRETÓRIO RAIZ)
        cv2.imwrite(os.path.join(self.base_dir, "debug_mascara_limpa.jpg"), mascara_objetos)

        # Coleta os contornos isolados finais das peças na imagem
        contornos, _ = cv2.findContours(
            mascara_objetos, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        recortes = []
        area_minima = max(450, int(area_imagem * 0.001))
        area_maxima = int(area_imagem * 0.20)

        # --- ANÁLISE DINÂMICA DE ÁREA DA PEÇA LIMPA ---
        areas_pecas_limpas = []
        for c in contornos:
            area_c = cv2.contourArea(c)
            perimetro_c = cv2.arcLength(c, True)
            if perimetro_c > 0:
                circularidade_c = 4 * m.pi * area_c / (perimetro_c ** 2)
                x_c, y_c, w_c, h_c = cv2.boundingRect(c)
                proporcao_c = w_c / float(h_c)

                if 0.85 < proporcao_c < 1.15 and circularidade_c > 0.70 and area_c > area_minima:
                    areas_pecas_limpas.append(area_c)

        maior_area_referencia = max(areas_pecas_limpas) if areas_pecas_limpas else 5000

        self.area_referencia_atual = maior_area_referencia
        # Referência física única (mm²), usada por validar_desempate_fisico()
        # e validar_cor_dominante() para diferenciar fichas de damas
        # independente da distância/zoom da câmera nesta sessão.
        if self.escala_mm_por_px:
            self.area_referencia_fisica_mm2 = maior_area_referencia * (self.escala_mm_por_px ** 2)
        LIMITE_AREA_DINAMICO = maior_area_referencia * 1.20
        raio_estimado_peca = m.sqrt(maior_area_referencia / m.pi)

        # --- SEPARAÇÃO E TRATAMENTO DE BLOBS ---
        novos_contornos = []
        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area < area_minima:
                continue

            perimetro = cv2.arcLength(contorno, True)
            if perimetro == 0:
                continue

            circularidade = 4 * m.pi * area / (perimetro ** 2)
            x, y, w, h = cv2.boundingRect(contorno)
            proporcao = w / float(h)

            gatilho_reentrancia = False
            profundidade_maxima_px = 0.0

            hull_indices = cv2.convexHull(contorno, returnPoints=False)
            if hull_indices is not None and len(hull_indices) > 3:
                try:
                    defeitos = cv2.convexityDefects(contorno, hull_indices)
                except cv2.error:
                    defeitos = None
                if defeitos is not None and len(defeitos) > 0:
                    profundidade_maxima_px = defeitos.reshape(-1, 4)[:, 3].max() / 256.0
                    if (
                            profundidade_maxima_px > raio_estimado_peca * 0.18
                            and area >= maior_area_referencia * 0.90
                    ):
                        gatilho_reentrancia = True

            gatilho_forma = (
                    proporcao < 0.60
                    or proporcao > 1.40
                    or circularidade < 0.35
                    or gatilho_reentrancia
            )
            gatilho_area = area > LIMITE_AREA_DINAMICO

            print(f"  [DIAGNÓSTICO BLOB] Area: {area:.0f} (Ref: {maior_area_referencia:.0f}), "
                  f"Circ: {circularidade:.3f}, Prop: {proporcao:.2f}, "
                  f"Reentrancia: {profundidade_maxima_px:.2f}px (Gatilho em: {raio_estimado_peca * 0.18:.2f}px)")

            if (gatilho_forma or gatilho_area) and area > (area_minima * 1.5):

                if area <= LIMITE_AREA_DINAMICO and not gatilho_reentrancia:
                    novos_contornos.append(cv2.convexHull(contorno))
                else:
                    motivo = "reentrância detectada" if gatilho_reentrancia and area <= LIMITE_AREA_DINAMICO else "área excedida"
                    print(
                        f"\n  [!] BLOB DETECTADO (Área: {area:.0f}px | Limite: {LIMITE_AREA_DINAMICO:.0f}px | "
                        f"Motivo: {motivo}) -> Executando Watershed..."
                    )
                    mascara_local = np.zeros(mascara_objetos.shape, dtype=np.uint8)
                    cv2.drawContours(mascara_local, [contorno], -1, 255, -1)

                    distancia_minima_picos = max(10, int(raio_estimado_peca * 0.75))
                    print(
                        f"      (Raio de referência: {raio_estimado_peca:.0f}px | "
                        f"Distância mínima entre picos: {distancia_minima_picos}px)"
                    )

                    labels = self.separar_blob_fundido(
                        mascara_local, distancia_minima_picos=distancia_minima_picos
                    )
                    valores_unicos = np.unique(labels)

                    AREA_MINIMA_FRAGMENTO_WATERSHED = 2800

                    temp_conts = []
                    for val in valores_unicos:
                        if val == 0:
                            continue
                        sub_mascara = (labels == val).astype(np.uint8) * 255
                        sub_conts, _ = cv2.findContours(
                            sub_mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        for sc in sub_conts:
                            area_sc = cv2.contourArea(sc)
                            if area_sc < AREA_MINIMA_FRAGMENTO_WATERSHED:
                                print(
                                    f"  [Filtro Watershed] Fragmento descartado (Área: {area_sc:.0f}px "
                                    f"< {AREA_MINIMA_FRAGMENTO_WATERSHED}px) — provavel sobra de fundo."
                                )
                                continue
                            temp_conts.append(cv2.convexHull(sc))

                    if len(temp_conts) > 1:
                        novos_contornos.extend(temp_conts)
                    else:
                        novos_contornos.append(cv2.convexHull(contorno))
            else:
                novos_contornos.append(cv2.convexHull(contorno))

        contornos = novos_contornos

        contornos = sorted(
            contornos,
            key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]),
        )

        for contorno in contornos:
            area = cv2.contourArea(contorno)

            if area < area_minima or area > area_maxima:
                continue

            perimetro = cv2.arcLength(contorno, True)
            if perimetro == 0:
                continue

            circularidade = 4 * m.pi * area / (perimetro ** 2)
            x, y, w, h = cv2.boundingRect(contorno)

            if w < 20 or h < 20:
                continue

            proporcao = w / float(h)
            if proporcao < 0.80 or proporcao > 1.20:
                print(f"  [Filtro de Borda] Falso positivo ignorado! Proporcao anormal de {proporcao:.2f}")
                continue

            if circularidade < 0.35:
                continue

            margem = 15
            x1 = max(x - margem, 0)
            y1 = max(y - margem, 0)
            x2 = min(x + w + margem, largura)
            y2 = min(y + h + margem, altura)

            recorte = imagem_original[y1:y2, x1:x2]
            if recorte.size == 0:
                continue

            caminho_recorte = self._proximo_caminho_recorte()
            cv2.imwrite(caminho_recorte, recorte)
            # area (cv2.contourArea, calculada acima) é a área real do objeto,
            # medida uma única vez aqui na detecção — nunca mais recalculada a
            # partir do tamanho do recorte com margem que acabou de ser salvo.
            recortes.append({"caminho": caminho_recorte, "area_px": area})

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

        # UNICA IMAGEM DE DEBUG SALVA APENAS DENTRO DE RECORTES (SOBRESCREVENDO A CADA EXECUÇÃO)
        caminho_debug = os.path.join(self.pasta_recortes, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)

        print(f"Objetos por Subtracao de Fundo detectados: {len(recortes)}")
        print(f"Imagem debug salva em: {caminho_debug}")
        return recortes

    # --------------------------------------------------------------------------
    # DETECÇÃO MÉTODOS 2: TRANSFORMADA DE HOUGH PARA CÍRCULOS (FALLBACK)
    # --------------------------------------------------------------------------
    def detectar_circulos_hough(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem nao detectada.")
            return []

        imagem_debug = imagem.copy()
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(cinza, 5)

        circulos = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=70,
            param1=50,
            param2=35,
            minRadius=30,
            maxRadius=90,
        )

        recortes = []

        if circulos is not None:
            circulos = circulos[0].astype("int")

            for x, y, r in circulos:
                margem = 15
                x1 = max(x - r - margem, 0)
                y1 = max(y - r - margem, 0)
                x2 = min(x + r + margem, imagem.shape[1])
                y2 = min(y + r + margem, imagem.shape[0])

                recorte = imagem[y1:y2, x1:x2]
                caminho_recorte = self._proximo_caminho_recorte()

                cv2.imwrite(caminho_recorte, recorte)
                # Área real do círculo detectado (raio vem direto da própria
                # transformada de Hough, não do tamanho do recorte com margem).
                area_px = m.pi * (r ** 2)
                recortes.append({"caminho": caminho_recorte, "area_px": area_px})
                cv2.circle(imagem_debug, (x, y), r, (0, 255, 0), 2)

        # UNICA IMAGEM DE DEBUG SALVA APENAS DENTRO DE RECORTES (SOBRESCREVENDO A CADA EXECUÇÃO)
        caminho_debug = os.path.join(self.pasta_recortes, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)

        print(f"Circulos detectados: {len(recortes)}")
        print(f"Imagem debug salva em: {caminho_debug}")
        return recortes

    # --------------------------------------------------------------------------
    # DETECÇÃO MÉTODOS 3: CONTORNOS DE BORDAS CANNY (FALLBACK SEGUNDÁRIO)
    # --------------------------------------------------------------------------
    def detectar_objetos_redondos(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem nao detectada.")
            return []

        imagem_original = imagem.copy()
        imagem_debug = imagem.copy()
        altura, largura = imagem.shape[:2]

        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(cinza, (7, 7), 0)
        bordas = cv2.Canny(blur, 20, 80)
        bordas = cv2.dilate(bordas, None, iterations=2)
        bordas = cv2.erode(bordas, None, iterations=1)

        contornos, _ = cv2.findContours(
            bordas,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        recortes = []

        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area < 400:
                continue

            perimetro = cv2.arcLength(contorno, True)
            if perimetro == 0:
                continue

            circularidade = 4 * m.pi * area / (perimetro ** 2)
            x, y, w, h = cv2.boundingRect(contorno)

            MARGEM_BORDA = 15
            if x < MARGEM_BORDA or y < MARGEM_BORDA or (x + w) > (largura - MARGEM_BORDA) or (y + h) > (
                    altura - MARGEM_BORDA):
                print("  [Filtro de Borda] Falso positivo ignorado! Objeto encostado no limite extremo da câmera.")
                continue

            if w < 20 or h < 20:
                continue

            proporcao = w / float(h)
            if proporcao < 0.80 or proporcao > 1.20:
                print(f"  [Filtro de Forma] Falso positivo ignorado! Proporcao anormal de {proporcao:.2f}")
                continue

            if circularidade < 0.35:
                continue

            margem = 15
            x1 = max(x - margem, 0)
            y1 = max(y - margem, 0)
            x2 = min(x + w + margem, largura)
            y2 = min(y + h + margem, altura)

            recorte = imagem_original[y1:y2, x1:x2]
            if recorte.size == 0:
                continue

            caminho_recorte = self._proximo_caminho_recorte()
            cv2.imwrite(caminho_recorte, recorte)
            # area (cv2.contourArea, calculada acima) é a área real do objeto.
            recortes.append({"caminho": caminho_recorte, "area_px": area})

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

        # UNICA IMAGEM DE DEBUG SALVA APENAS DENTRO DE RECORTES (SOBRESCREVENDO A CADA EXECUÇÃO)
        caminho_debug = os.path.join(self.pasta_recortes, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)
        print(f"Objetos por Canny detectados: {len(recortes)}")
        print(f"Imagem debug salva em: {caminho_debug}")

        return recortes

    # --------------------------------------------------------------------------
    # CALIBRAÇÃO AUTOMÁTICA DE ESCALA FÍSICA: DETECÇÃO DA FOLHA ROSA POR HSV
    # --------------------------------------------------------------------------
    def _caminho_calibracao(self):
        return os.path.join(self.pasta_destino, "escala_calibracao.json")

    def calibrar_escala_folha(self, frame_bgr):
        """
        Reaproveita o instante já existente da captura do fundo limpo
        (mesa vazia, folha rosa 100% visível, usado para gerar fundo_base.png)
        para medir a folha em pixels e converter isso num fator físico único
        (mm por pixel). Nao existe uma nova etapa de calibracao: esta funcao
        e chamada exatamente no ponto em que o fundo ja era salvo.
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        altura_frame, largura_frame = hsv.shape[:2]

        # Amostra o centro do frame para descobrir a cor real da folha nesta
        # sessao (mesma tecnica de mediana em HSV ja usada em
        # validar_cor_dominante, aqui aplicada ao frame inteiro em vez de
        # a um recorte de peca).
        y1, y2 = int(altura_frame * 0.35), int(altura_frame * 0.65)
        x1, x2 = int(largura_frame * 0.35), int(largura_frame * 0.65)
        amostra = hsv[y1:y2, x1:x2]

        if amostra.size == 0:
            print("  [!] CALIBRACAO: amostra central vazia. Escala nao calibrada (fallback em pixels).")
            return False

        matiz_medio = float(np.median(amostra[:, :, 0]))
        saturacao_media = float(np.median(amostra[:, :, 1]))

        tolerancia_matiz = 15
        limite_inferior = np.array([
            max(matiz_medio - tolerancia_matiz, 0),
            max(saturacao_media - 70, 30),
            30,
        ], dtype=np.uint8)
        limite_superior = np.array([
            min(matiz_medio + tolerancia_matiz, 179),
            255,
            255,
        ], dtype=np.uint8)

        mascara_folha = cv2.inRange(hsv, limite_inferior, limite_superior)

        # Mesmo kernel morfologico 7x7 ja usado na limpeza da mascara em
        # detectar_objetos_por_fundo_rosa, reaproveitado aqui.
        kernel_folha = np.ones((7, 7), np.uint8)
        mascara_folha = cv2.morphologyEx(mascara_folha, cv2.MORPH_CLOSE, kernel_folha)
        mascara_folha = cv2.morphologyEx(mascara_folha, cv2.MORPH_OPEN, kernel_folha)

        contornos, _ = cv2.findContours(mascara_folha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contornos:
            print("  [!] CALIBRACAO: nenhum contorno de folha rosa encontrado. Escala nao calibrada.")
            return False

        maior_contorno = max(contornos, key=cv2.contourArea)
        area_frame = altura_frame * largura_frame

        if cv2.contourArea(maior_contorno) < area_frame * 0.10:
            print("  [!] CALIBRACAO: area da folha detectada e insuficiente. Escala nao calibrada.")
            return False

        (_, _), (lado_a_px, lado_b_px), _ = cv2.minAreaRect(maior_contorno)
        maior_lado_px = max(lado_a_px, lado_b_px)
        menor_lado_px = min(lado_a_px, lado_b_px)

        if maior_lado_px <= 0 or menor_lado_px <= 0:
            print("  [!] CALIBRACAO: dimensoes invalidas na folha detectada. Escala nao calibrada.")
            return False

        maior_lado_mm = max(FOLHA_LARGURA_MM, FOLHA_ALTURA_MM)
        menor_lado_mm = min(FOLHA_LARGURA_MM, FOLHA_ALTURA_MM)

        proporcao_detectada = maior_lado_px / menor_lado_px
        proporcao_fisica = maior_lado_mm / menor_lado_mm

        if abs(proporcao_detectada - proporcao_fisica) / proporcao_fisica > 0.20:
            print(
                f"  [!] CALIBRACAO: proporcao detectada ({proporcao_detectada:.2f}) diverge da "
                f"proporcao fisica esperada ({proporcao_fisica:.2f}) em mais de 20%. "
                "Escala nao calibrada (fallback em pixels)."
            )
            return False

        escala_lado_maior = maior_lado_mm / maior_lado_px
        escala_lado_menor = menor_lado_mm / menor_lado_px
        self.escala_mm_por_px = (escala_lado_maior + escala_lado_menor) / 2.0

        print("\n=========================================")
        print("  CALIBRACAO AUTOMATICA DE ESCALA (FOLHA ROSA)")
        print(f"  Folha detectada: {maior_lado_px:.0f}px x {menor_lado_px:.0f}px")
        print(f"  Folha real:      {maior_lado_mm:.0f}mm x {menor_lado_mm:.0f}mm")
        print(f"  Escala calculada: {self.escala_mm_por_px:.4f} mm/px")
        print("=========================================\n")

        self._salvar_calibracao(maior_lado_px, menor_lado_px)
        return True

    def _salvar_calibracao(self, maior_lado_px, menor_lado_px):
        dados = {
            "escala_mm_por_px": self.escala_mm_por_px,
            "maior_lado_px": maior_lado_px,
            "menor_lado_px": menor_lado_px,
            "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            with open(self._caminho_calibracao(), "w", encoding="utf-8") as arquivo:
                json.dump(dados, arquivo)
        except OSError as erro:
            print(f"  [!] Nao foi possivel salvar a calibracao de escala em disco: {erro}")

    def _carregar_calibracao(self):
        caminho = self._caminho_calibracao()
        if not os.path.exists(caminho):
            return False
        try:
            with open(caminho, "r", encoding="utf-8") as arquivo:
                dados = json.load(arquivo)
            self.escala_mm_por_px = dados.get("escala_mm_por_px")
            return self.escala_mm_por_px is not None
        except (OSError, json.JSONDecodeError):
            return False

    # --------------------------------------------------------------------------
    # MÓDULO DE ESTABILIZAÇÃO DE CÂMERA E DETECÇÃO DE MOVIMENTO
    # --------------------------------------------------------------------------
    def esperar_estabilizar_fundo(self, frames=30, tolerancia=300):
        historico = []
        self.background = None

        print("\n=========================================")
        print("  ESTABILIZANDO E CAPTURANDO O FUNDO LIMPO")
        print("  Mantenha a mesa vazia...")
        print("=========================================\n")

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
                self.background_color = self.frame.copy()
                continue

            self.diferenca()
            historico.append(self.contagem)

            if len(historico) > frames:
                historico.pop(0)

            if len(historico) == frames:
                variacao = max(historico) - min(historico)

                if variacao < tolerancia:
                    self.background = self.Cinza.copy()
                    self.background_color = self.frame.copy()

                    # Salva cópia do fundo base limpo no disco
                    caminho_fundo = os.path.join(self.pasta_destino, "fundo_base.png")
                    cv2.imwrite(caminho_fundo, self.background_color)

                    # Reaproveita este mesmo instante (mesa vazia, folha 100% visivel)
                    # para calibrar automaticamente a escala fisica da imagem.
                    # Nao ha uma nova etapa: e o momento que ja existia.
                    self.calibrar_escala_folha(self.background_color)

                    self.contagem = 0
                    self.ruido_base = 0
                    print(f"-> Fundo limpo registrado com sucesso! Salvo em: {caminho_fundo}")
                    return True

    def diferenca(self):
        if self.background is None:
            self.background = self.Cinza.copy()
            self.contagem = 0
            return self.contagem

        diferenca = cv2.absdiff(self.background, self.Cinza)
        thresh = cv2.threshold(diferenca, 30, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        self.contagem = cv2.countNonZero(thresh)
        return self.contagem

    # --------------------------------------------------------------------------
    # PERSISTÊNCIA EM BANCO DE DADOS DA ANÁLISE COMPLETA
    # --------------------------------------------------------------------------
    def salvar_resultado_banco(self, contagem, resultados, caminho_foto):
        criado_em = time.strftime("%Y-%m-%d %H:%M:%S")
        contagem_json = json.dumps(dict(contagem), ensure_ascii=True)

        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()

            cursor.execute(
                """
                INSERT INTO analises (caminho_foto, contagem_json, criado_em)
                VALUES (?, ?, ?)
                """,
                (caminho_foto, contagem_json, criado_em),
            )
            analise_id = cursor.lastrowid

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

    # --------------------------------------------------------------------------
    # LOOP DE CAPTURA DE CÂMERA E EVENTOS DO OPERADOR (FLUXO EM 2 ETAPAS)
    # --------------------------------------------------------------------------
    def camera(self):
        if not self.imagem.isOpened():
            print("Nao foi possivel abrir a camera.")
            return Counter()

        try:
            # ETAPA 1: Captura e Registro do Fundo Limpo
            if self.background_color is None:
                sucesso = self.esperar_estabilizar_fundo()
                if not sucesso:
                    print("Processo cancelado durante a captura do fundo.")
                    return Counter()

            print("\n-------------------------------------------------")
            print("  FUNDO REGISTRADO! Agora posicione as 20 fichas.")
            print("  ESPACO/ENTER: Tira a foto e analisa | Q/ESC: Sair")
            print("-------------------------------------------------\n")

            # ETAPA 2: Aguarda o posicionamento das peças e faz a captura final
            while True:
                ret, frame = self.imagem.read()
                if not ret:
                    continue

                self.processamento(frame)
                frame_exibicao = self.desenhar_linhas_auxiliares(self.frame.copy())

                cv2.putText(
                    frame_exibicao,
                    "FICHAS NA MESA? ESPACO/ENTER para analisar",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("Leitor", frame_exibicao)
                tecla = cv2.waitKey(1) & 0xFF

                if tecla in (ord("q"), ord("Q"), 27):
                    print("Captura cancelada.")
                    return Counter()

                if tecla in (32, 13, ord("c"), ord("C")):
                    nome_arquivo = time.strftime("foto_final_%Y%m%d_%H%M%S.png")
                    self.caminho_foto = os.path.join(self.pasta_destino, nome_arquivo)

                    cv2.imwrite(self.caminho_foto, self.frame)
                    print(f"Foto final salva em: {self.caminho_foto}")

                    return self.analisar_foto(self.caminho_foto)
        finally:
            self.imagem.release()
            cv2.destroyAllWindows()


# ==============================================================================
# PONTO DE ENTRADA PRINCIPAL (MAIN EXECUTION)
# ==============================================================================
if __name__ == "__main__":
    obj = Analise()
    obj.camera()