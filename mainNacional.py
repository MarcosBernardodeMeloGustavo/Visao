import cv2
import os
import time
import math as m
import numpy as np
from collections import Counter
from tensorflow import keras

from analisar_foto_final import CLASSES_OBJETOS, IMG_SIZE


class Analise:
    def __init__(self, pasta_destino=None, pasta_recortes=None):

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        self.pasta_destino = os.path.join(BASE_DIR, "Fotos")
        self.pasta_recortes = os.path.join(BASE_DIR, "recortes")

        self.imagem = cv2.VideoCapture(0)
        self.pasta = self.pasta_destino
        self.caminho_foto = ""

        os.makedirs(self.pasta, exist_ok=True)
        os.makedirs(self.pasta_recortes, exist_ok=True)

        self.background = None
        self.contagem = 0
        self.ruido_base = 0

        self.caminho_modelo = os.path.join(BASE_DIR, "modelo_objetos.keras")
        self.modelo = None
        self.indice_para_classe = {
            i: classe for i, (_, classe, _) in enumerate(CLASSES_OBJETOS)
        }

        if os.path.exists(self.caminho_modelo):
            self.modelo = keras.models.load_model(self.caminho_modelo)
            print("Modelo TensorFlow carregado.")
        else:
            print("Modelo ainda não treinado. Rodando sem IA.")

    def processamento(self, frame):
        img_flip = cv2.flip(frame[:, :, :3], 1)
        self.imagemInvertida = img_flip

        cinza = cv2.cvtColor(self.imagemInvertida, cv2.COLOR_BGR2GRAY)
        self.Cinza = cv2.GaussianBlur(cinza, (5, 5), 0)

        altura, largura = self.Cinza.shape[:2]

        x1 = 25
        y1 = 55
        x2 = largura - 25
        y2 = altura - 25

        self.area_leitura = (x1, y1, x2, y2)

        self.Cinza = self.Cinza[y1:y2, x1:x2]

        self.frame = self.imagemInvertida

        return self.Cinza, self.frame

    def desenhar_linhas_suporte(self, frame):
        guia = frame.copy()
        altura, largura = guia.shape[:2]

        if hasattr(self, "area_leitura"):
            x1, y1, x2, y2 = self.area_leitura
        else:
            x1 = 25
            y1 = 55
            x2 = largura - 25
            y2 = altura - 25

        cv2.rectangle(
            guia,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        cor_linha = (255, 0, 0)
        espessura_linha = 2
        espacamento = 35

        y = y1 + espacamento

        while y < y2:
            cv2.line(
                guia,
                (0, y),
                (largura, y),
                cor_linha,
                espessura_linha
            )
            y += espacamento

        return guia

    def preparar_imagem_para_modelo(self, caminho_recorte):
        imagem = cv2.imread(caminho_recorte)

        if imagem is None:
            return None

        imagem = cv2.resize(imagem, (IMG_SIZE, IMG_SIZE))
        imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
        imagem = imagem.astype("float32") / 255.0

        return np.expand_dims(imagem, axis=0)

    def classificar_recorte(self, caminho_recorte):
        if self.modelo is None:
            return "sem_modelo"

        tensor = self.preparar_imagem_para_modelo(caminho_recorte)

        if tensor is None:
            return "erro_recorte"

        probabilidades = self.modelo.predict(tensor, verbose=0)[0]
        indice_previsto = int(np.argmax(probabilidades))
        classe = self.indice_para_classe[indice_previsto]

        return classe

    def analisar_foto(self, caminho_foto):
        if not os.path.exists(caminho_foto):
            print("Erro: O arquivo de imagem não foi encontrado")
            return

        recortes = self.detectar_objetos_redondos(caminho_foto)

        if len(recortes) == 0:
            print("Nenhum objeto por contorno. Tentando HoughCircles...")
            recortes = self.detectar_circulos_hough(caminho_foto)

        resultados = []

        for recorte in recortes:
            classe = self.classificar_recorte(recorte)
            resultados.append(classe)

            print("Recorte salvo:", recorte)
            print("Classe:", classe)

        contagem = Counter(resultados)

        print("Resultado final:")
        for classe, quantidade in contagem.items():
            print(classe, quantidade)

        return contagem

    def detectar_circulos_hough(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem não detectada")
            return []

        if not os.path.exists(self.pasta_recortes):
            os.makedirs(self.pasta_recortes)

        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(cinza, 5)

        circulos = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=50,
            param1=50,
            param2=25,
            minRadius=30,
            maxRadius=90
        )

        recortes = []

        if circulos is not None:
            circulos = circulos[0].astype("int")

            for i, (x, y, r) in enumerate(circulos):
                margem = 15

                x1 = max(x - r - margem, 0)
                y1 = max(y - r - margem, 0)
                x2 = min(x + r + margem, imagem.shape[1])
                y2 = min(y + r + margem, imagem.shape[0])

                recorte = imagem[y1:y2, x1:x2]

                caminho_recorte = os.path.join(
                    self.pasta_recortes,
                    f"objeto_{i}.png"
                )

                cv2.imwrite(caminho_recorte, recorte)
                recortes.append(caminho_recorte)

                cv2.circle(imagem, (x, y), r, (0, 255, 0), 2)

        caminho_debug = os.path.join(self.pasta_recortes, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem)

        print("Círculos detectados:", len(recortes))

        return recortes

    def detectar_objetos_redondos(self, caminho_foto):
        imagem = cv2.imread(caminho_foto)

        if imagem is None:
            print("Imagem não detectada")
            return []

        if not os.path.exists(self.pasta_recortes):
            os.makedirs(self.pasta_recortes)

        imagem_original = imagem.copy()
        imagem_debug = imagem.copy()

        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(cinza, (7, 7), 0)
        bordas = cv2.Canny(blur, 20, 80)

        bordas = cv2.dilate(bordas, None, iterations=2)
        bordas = cv2.erode(bordas, None, iterations=1)

        contornos, _ = cv2.findContours(
            bordas,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        recortes = []
        contador = 0

        for contorno in contornos:
            area = cv2.contourArea(contorno)

            if area < 400:
                continue

            perimetro = cv2.arcLength(contorno, True)

            if perimetro == 0:
                continue

            circularidade = 4 * m.pi * area / (perimetro ** 2)

            x, y, w, h = cv2.boundingRect(contorno)

            proporcao = w / float(h)

            if proporcao < 0.65 or proporcao > 1.35:
                continue

            if circularidade < 0.40:
                continue

            margem = 15

            x1 = max(x - margem, 0)
            y1 = max(y - margem, 0)
            x2 = min(x + w + margem, imagem.shape[1])
            y2 = min(y + h + margem, imagem.shape[0])

            recorte = imagem_original[y1:y2, x1:x2]

            caminho_recorte = os.path.join(
                self.pasta_recortes,
                f"objeto_{contador}.png"
            )

            cv2.imwrite(caminho_recorte, recorte)
            recortes.append(caminho_recorte)

            cv2.rectangle(imagem_debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                imagem_debug,
                f"{contador}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            contador += 1

        caminho_debug = os.path.join(self.pasta_recortes, "debug_detectados.png")
        cv2.imwrite(caminho_debug, imagem_debug)

        print("Objetos redondos detectados:", len(recortes))
        print("Imagem debug salva em:", caminho_debug)

        return recortes

    def esperar_estabilizar_fundo(self, frames=30, tolerancia=300):
        historico = []
        self.background = None

        while True:
            ret, frame = self.imagem.read()

            if not ret:
                continue

            self.processamento(frame)

            frame_com_guias = self.desenhar_linhas_suporte(self.frame.copy())

            cv2.putText(
                frame_com_guias,
                "Aguardando fundo estabilizar...",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.rectangle(frame_com_guias, (20, 15), (760, 55), (0, 0, 0), -1)
            cv2.putText(
                frame_com_guias,
                "ESPACO: capturar | ENTER/C: capturar | Q/ESC: sair",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow("Leitor", frame_com_guias)

            tecla = cv2.waitKey(1) & 0xFF

            if tecla in (ord("q"), 27):
                print("Captura cancelada durante estabilização do fundo.")
                return False

            if self.background is None:
                self.background = self.Cinza.copy()
                continue

            self.diferenca()
            historico.append(self.contagem)

            if len(historico) > frames:
                historico.pop(0)

            if len(historico) == frames:
                variacao = max(historico) - min(historico)

                if variacao < tolerancia:
                    self.background = self.Cinza.copy()
                    self.contagem = 0
                    self.ruido_base = 0
                    print("Background salvo com câmera estabilizada.")
                    return True

    def camera(self):
        if not self.imagem.isOpened():
            print("Não foi possível abrir a câmera.")
            return Counter()

        print("Pressione ESPAÇO para tirar a foto ou ESC para sair.")

        while True:
            ret, frame = self.imagem.read()

            if not ret:
                continue

            self.processamento(frame)

            frame_com_guias = self.desenhar_linhas_suporte(self.frame.copy())

            cv2.putText(
                frame_com_guias,
                "ESPAÇO: tirar foto | ESC: sair",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow("Leitor", frame_com_guias)

            tecla = cv2.waitKey(1) & 0xFF

            # ESC para sair
            if tecla in (ord("q"), ord("Q"), 27):
                print("Encerrando...")
                break

            # ESPAÇO para capturar foto
            if tecla in (32, 13, ord("c"), ord("C")):
                print("Foto capturada!")

                nome_arquivo = time.strftime("foto_%Y%m%d_%H%M%S.png")
                self.caminho_foto = os.path.join(self.pasta, nome_arquivo)

                # salva imagem atual (sem lógica de estabilidade)
                cv2.imwrite(self.caminho_foto, self.frame)

                print(f"Foto salva em: {self.caminho_foto}")
                print("Analisando com IA...")

                contagem = self.analisar_foto(self.caminho_foto)

                print("\nRESULTADO FINAL:")
                print(contagem)

                self.imagem.release()
                cv2.destroyAllWindows()
                return contagem

        self.imagem.release()
        cv2.destroyAllWindows()
        return Counter()

    def desenhar_deteccao(self, frame):
        imagem = frame.copy()

        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(cinza, (7, 7), 0)
        bordas = cv2.Canny(blur, 20, 80)

        bordas = cv2.dilate(bordas, None, iterations=2)
        bordas = cv2.erode(bordas, None, iterations=1)

        contornos, _ = cv2.findContours(
            bordas,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contador = 0

        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area < 400:
                continue

            x, y, w, h = cv2.boundingRect(contorno)

            cv2.rectangle(imagem, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(imagem, str(contador), (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            contador += 1

        return imagem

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


if __name__ == "__main__":
    obj = Analise()
    obj.camera()
