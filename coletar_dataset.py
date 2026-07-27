# Importação de bibliotecas nativas de manipulação de sistema de arquivos, banco de dados, tempo e gerenciamento de arquivos de alto nível
import os
import sqlite3
import time
import shutil  # Shutil: Usada aqui para apagar árvores inteiras de diretórios do disco de forma massiva
import cv2
from collections import Counter

# Importação de herança: Traz a classe Analise e a constante de categorias de dentro do arquivo complementar que comentamos acima
from analisar_foto_final import Analise, CLASSES_OBJETOS

# Quantidade de posicoes marcadas na folha que devem ser preenchidas com pecas da MESMA classe
# a cada captura. Em vez de tirar 1 foto por peca/posicao, tira-se 1 foto com o lote inteiro
# preenchido, e o proprio codigo separa e recorta cada peca individualmente (reaproveitando
# a segmentacao por fundo rosa + Watershed ja existente na classe Analise).
PECAS_POR_CAPTURA = 10


# Classe ColetorDataset herda todas as variáveis e métodos contidos na classe mãe 'Analise' (Conceito de Programação Orientada a Objetos - Herança)
class ColetorDataset(Analise):
    def __init__(self):
        # 1. Mapeia e customiza os caminhos das pastas focados especificamente na etapa de montagem do dataset
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.pasta_capturas = os.path.join(self.base_dir, "Fotos")
        self.pasta_debug = os.path.join(self.base_dir, "recortes")
        self.pasta_dataset = os.path.join(self.base_dir, "dataset")
        # Define que o sistema começará pré-selecionado na primeira categoria da lista (Índice 0 = Ficha Branca 5)
        self.classe_atual = CLASSES_OBJETOS[0][1]
        self.rotulo_atual = CLASSES_OBJETOS[0][2]

        # 2. Cria as pastas no sistema operacional caso não existam
        os.makedirs(self.pasta_capturas, exist_ok=True)
        os.makedirs(self.pasta_debug, exist_ok=True)
        os.makedirs(self.pasta_dataset, exist_ok=True)

        # Garante a existência física de todas as subpastas rotuladas para separação correta das fotos de exemplo
        for _, classe, _ in CLASSES_OBJETOS:
            os.makedirs(os.path.join(self.pasta_dataset, classe), exist_ok=True)

        # 3. Invoca o construtor da classe base (mãe) 'Analise' para configurar a câmera Full HD e as tabelas básicas do banco de dados
        super().__init__(
            pasta_destino=self.pasta_capturas,
            pasta_recortes=self.pasta_debug,
            pasta_debug=self.pasta_debug,
            carregar_modelo=True,
        )
        # Carrega o estado atual de quantidade de fotos salvas para sincronizar as estatísticas exibidas na interface
        self.contagens_dataset = self.obter_contagens_dataset()

    # Função drástica para limpar e deletar todo o aprendizado e histórico do projeto caso o usuário queira resetar o sistema do zero
    def limpar_memoria_dataset(self):
        print(
            "ATENCAO: isso vai apagar todas as imagens do dataset, limpar o banco de treino e remover o modelo treinado.")
        print("Pressione S para confirmar ou qualquer outra tecla para cancelar.")

        # Laço síncrono rígido que trava a tela aguardando uma decisão consciente de digitação do usuário
        while True:
            tecla = cv2.waitKey(
                0) & 0xFF  # waitKey(0) pausa o programa por tempo indeterminado até uma tecla ser pressionada

            if tecla in (ord("s"), ord("S")):
                break  # Confirmação concedida, quebra o laço e inicia a exclusão

            print("Limpeza cancelada.")
            return  # Aborta a função sem fazer alterações

        # Conecta no SQLite e executa o comando DDL/DML de limpeza total de linhas da tabela de treino
        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()
            cursor.execute("DELETE FROM dataset_imagens")
            conexao.commit()

        # Se a pasta física de dataset existir, apaga ela inteira incluindo todas as subpastas e fotos internas recursivamente
        if os.path.exists(self.pasta_dataset):
            shutil.rmtree(self.pasta_dataset)

        # Recria as pastas limpas do zero para manter a aplicação íntegra e operável
        os.makedirs(self.pasta_dataset, exist_ok=True)
        for _, classe, _ in CLASSES_OBJETOS:
            os.makedirs(os.path.join(self.pasta_dataset, classe), exist_ok=True)

        # Remove o arquivo físico compilado do modelo de Inteligência Artificial treinado (.keras) se ele existir
        if os.path.exists(self.caminho_modelo):
            if os.path.isdir(self.caminho_modelo):
                shutil.rmtree(self.caminho_modelo)
            else:
                os.remove(self.caminho_modelo)

        # Zera os estados de memória locais e o dicionário de contagens do painel
        self.modelo = None
        self.contagens_dataset = Counter({classe: 0 for _, classe, _ in CLASSES_OBJETOS})

        print("Memoria do dataset limpa com sucesso.")
        print("Banco de treino zerado.")
        print("Modelo treinado removido.")

    # Lê o código numérico ASCII pressionado e verifica se corresponde a um atalho de classe cadastrado de 1 a 7
    def selecionar_classe(self, tecla):
        texto_tecla = chr(
            tecla)  # Transforma o código numérico inteiro ASCII no caractere string legível correspondente

        for atalho, classe, descricao in CLASSES_OBJETOS:
            if texto_tecla == atalho:
                # Altera o estado do alvo da coleta para a classe associada ao botão numérico apertado
                self.classe_atual = classe
                self.rotulo_atual = descricao
                print(f"Classe selecionada: {descricao}")
                return True

        return False

    # Renderiza na tela um painel textual (Heads-Up Display - HUD) verde translúcido flutuando no frame da webcam com instruções e contadores em tempo real
    def desenhar_painel(self, frame):
        painel = frame.copy()
        # Lista contendo todas as strings de texto ordenadas que comporão o menu na tela
        linhas = [
            "Teclas 1-7: selecionar classe",
            f"ESPACO: capturar lote de {PECAS_POR_CAPTURA} pecas",
            "U: sincronizar quarentena com o banco",
            "T: atualizar modelo agora",
            "C: limpar memoria do dataset",
            "Q: sair",
            f"Classe atual: {self.rotulo_atual}",
            f"Preencha as {PECAS_POR_CAPTURA} posicoes com esta classe",
            "Banco atual:",
        ]

        # Varre as classes e monta linhas de texto mostrando dinamicamente a quantidade de fotos que cada classe possui no momento
        for atalho, classe, descricao in CLASSES_OBJETOS:
            # Adiciona uma seta indicadora '>' visual colada ao lado esquerdo da categoria que está ativa na seleção atual do coletor
            marcador = ">" if descricao == self.rotulo_atual else " "
            quantidade = self.contagens_dataset.get(classe, 0)
            linhas.append(f"{marcador} {atalho} - {descricao}: {quantidade}")

        y = 25  # Posição inicial Y do topo da primeira linha de texto do menu
        # Loop para desenhar as strings linha por linha pulando espaçamentos fixos verticais
        for linha in linhas:
            cv2.putText(
                painel,
                linha,
                (10, y),  # Posição fixa de 10 pixels de distância da margem esquerda (Eixo X)
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,  # Escala de tamanho da fonte
                (0, 255, 0),  # Cor do texto no padrão BGR (Verde puro)
                1,  # Espessura do traço da letra em pixels
            )
            y += 22  # Salta 22 pixels para baixo para desenhar a próxima linha sem encavalar

        return painel

    # Realiza varreduras incrementais automáticas no disco para descobrir o próximo número livre de arquivo para salvar a foto sem sobrescrever arquivos existentes
    def _proximo_caminho_dataset(self):
        pasta_classe = os.path.join(self.pasta_dataset, self.classe_atual)
        indice = 1

        while True:
            # Monta o nome estruturado no padrão (ex: dataset/ficha_azul_50/ficha_azul_50_0004.png)
            nome = f"{self.classe_atual}_{indice:04d}.png"
            caminho = os.path.join(pasta_classe, nome)
            # Se o caminho gerado estiver livre e não existir nenhum arquivo ocupando ele, o loop encerra e valida o caminho
            if not os.path.exists(caminho):
                return caminho
            indice += 1  # Se o arquivo já existir, incrementa o número de teste e tenta novamente no próximo ciclo do laço

    # Transfere a imagem da peça recortada para a pasta correta da sua classe e registra as metainformações na tabela do SQLite
    def salvar_amostra_dataset(self, caminho_recorte, origem_captura):
        destino = self._proximo_caminho_dataset()  # Descobre o nome do próximo arquivo incremental vago
        imagem = cv2.imread(caminho_recorte)

        if imagem is None:
            return None

        # Grava o recorte da imagem na pasta estruturada correspondente de dataset
        cv2.imwrite(destino, imagem)
        criado_em = time.strftime("%Y-%m-%d %H:%M:%S")

        # Abre conexões ACID e insere os dados cadastrais na tabela 'dataset_imagens' para indexação futura no treino
        with sqlite3.connect(self.caminho_banco) as conexao:
            cursor = conexao.cursor()
            # O comando 'INSERT OR IGNORE' evita que caminhos de arquivos duplicados travem ou quebrem o banco de dados
            cursor.execute(
                """
                INSERT OR IGNORE INTO dataset_imagens (classe, caminho_imagem, origem_captura, criado_em)
                VALUES (?, ?, ?, ?)
                """,
                (self.classe_atual, destino, origem_captura, criado_em),
            )
            conexao.commit()

        # Incrementa o dicionário de contagem local para atualizar instantaneamente o contador gráfico verde do HUD na tela
        self.contagens_dataset[self.classe_atual] += 1
        return destino

    # MÉTODOS DE INTEGRAÇÃO COM A QUARENTENA
    def sincronizar_quarentena(self):
        pasta_quarentena = os.path.join(self.base_dir, "Quarentena")

        if not os.path.exists(pasta_quarentena):
            print("\n[!] Pasta 'Quarentena' nao encontrada. Nenhuma imagem para sincronizar.")
            return

        print("\n=========================================")
        print("  SINCRONIZANDO QUARENTENA COM O BANCO   ")
        print("=========================================")

        imagens_sincronizadas = 0
        classe_original = self.classe_atual  # Guarda a classe atual para não bagunçar o estado do usuário

        for _, classe, _ in CLASSES_OBJETOS:
            caminho_classe_quarentena = os.path.join(pasta_quarentena, classe)

            if not os.path.exists(caminho_classe_quarentena):
                continue

            # Lista todos os recortes de imagem (png) contidos na subpasta desta classe na Quarentena
            arquivos = [f for f in os.listdir(caminho_classe_quarentena) if f.endswith(".png")]

            for nome_arquivo in arquivos:
                caminho_arquivo = os.path.join(caminho_classe_quarentena, nome_arquivo)

                # Forçamos temporariamente a classe atual no coletor para que o salvar_amostra_dataset
                # saiba exatamente em qual pasta colocar o arquivo e qual rótulo salvar no SQLite
                self.classe_atual = classe

                # Reaproveitamos o metodo robusto existente para transferir a foto e registrar no banco
                destino = self.salvar_amostra_dataset(caminho_arquivo, "quarentena_auditada")

                if destino is not None:
                    imagens_sincronizadas += 1
                    # Se salvou corretamente no dataset, podemos excluir da quarentena
                    os.remove(caminho_arquivo)

        # Restaura a classe de visualização para a que o usuário estava operando
        self.classe_atual = classe_original

        print(f"\n[✓] Sincronizacao concluida! {imagens_sincronizadas} novas imagens injetadas no Banco/Dataset.")
        print("=========================================\n")

    # Loop de interação principal da câmera modificado e focado na rotina contínua de alimentação e captação de dados
    def camera(self):
        if not self.imagem.isOpened():
            print("Nao foi possivel abrir a camera.")
            return

        print("Fluxo automatico de coleta iniciado.")
        print("Escolha a classe com as teclas 1 a 7.")
        print(f"Preencha as {PECAS_POR_CAPTURA} posicoes marcadas na folha com pecas da MESMA classe selecionada.")
        print("Pressione ESPACO para capturar a foto cheia. O codigo recorta cada peca automaticamente.")
        print("Pressione U para puxar e validar as fotos que estao na pasta Quarentena.")
        print("Cada recorte sera salvo em dataset/<classe>, registrado no banco SQLite e usado no treino automatico.")
        print("ATENCAO: nao misture classes diferentes na mesma foto - todas as posicoes preenchidas nesta captura")
        print("serao salvas como sendo da classe atualmente selecionada.")

        try:
            while True:
                ret, frame = self.imagem.read()
                if not ret:
                    continue

                # Roda a conversão em tons de cinza e extração de contornos de Canny em tempo de execução
                self.processamento(frame)
                # Renderiza dinamicamente o menu interativo verde de estatísticas flutuando sobre o vídeo
                frame_exibicao = self.desenhar_painel(
                    self.desenhar_linhas_auxiliares(self.frame)
                )
                # Apresenta o vídeo sob a janela especializada intitulada "Coleta de Dataset"
                cv2.imshow("Coleta de Dataset", frame_exibicao)
                tecla = cv2.waitKey(1) & 0xFF

                # Atalhos para Sair: Tecla 'q' ou botão 'Esc' (27)
                if tecla in (ord("q"), 27):
                    break

                # Atalho para Sincronizar Quarentena: Tecla 'u'
                if tecla in (ord("u"), ord("U")):
                    self.sincronizar_quarentena()
                    continue

                # Atalho para Treinar Manualmente: Tecla 't' força a IA a reanalisar as pastas e reconstruir o cérebro treinado imediatamente
                if tecla in (ord("t"), ord("T")):
                    self.atualizar_modelo_automaticamente()
                    continue

                # Atalho para Resetar Tudo: Tecla 'c' ou 'C' dispara o menu de aviso e apaga todos os dados guardados
                if tecla in (ord("c"), ord("C")):
                    self.limpar_memoria_dataset()
                    continue

                # Atalho de Seleção de Classe: Se o código ASCII digitado estiver no intervalo entre o número 1 (ASCII 49) e o número 7 (ASCII 55)
                if 49 <= tecla <= 55:
                    self.selecionar_classe(tecla)
                    continue

                # Se qualquer outra tecla aleatória que não seja a Barra de Espaço (ASCII 32) for apertada, o loop ignora e recomeça o ciclo
                if tecla != 32:
                    continue

                # --- PROCESSO DE CAPTURA DO LOTE (10 pecas de uma vez) ---
                nome_captura = time.strftime("captura_dataset_%Y%m%d_%H%M%S.png")
                caminho_captura = os.path.join(self.pasta_capturas, nome_captura)
                # Salva a captura total de tela contendo o lote de pecas colocado na esteira
                cv2.imwrite(caminho_captura, self.frame)

                # Executa em sequência os mesmos três métodos geométricos da classe mãe para isolar
                # cada peça do lote na foto capturada. detectar_objetos_por_fundo_rosa já separa
                # peças coladas via Watershed antes de aplicar os filtros geométricos.
                recortes = self.detectar_objetos_por_fundo_rosa(caminho_captura)

                if len(recortes) == 0:
                    print("Nenhum objeto por fundo rosa. Tentando contornos...")
                    recortes = self.detectar_objetos_redondos(caminho_captura)

                if len(recortes) == 0:
                    print("Nenhum objeto por contorno. Tentando HoughCircles...")
                    recortes = self.detectar_circulos_hough(caminho_captura)

                if len(recortes) == 0:
                    print("Nenhum recorte detectado nesta captura. Nada foi salvo.")
                    continue

                qtd_encontrada = len(recortes)

                # Validação de contagem: alerta se o lote não bateu com o esperado, mas ainda
                # assim salva os recortes válidos encontrados (cada um é uma peça real da classe
                # atual). Cabe ao usuário decidir se quer descartar manualmente essa leva depois,
                # olhando o debug_detectados.png, caso a causa não seja óbvia.
                if qtd_encontrada != PECAS_POR_CAPTURA:
                    print(
                        f"\n[ATENCAO] Esperado {PECAS_POR_CAPTURA} pecas nesta captura, "
                        f"mas foram detectadas {qtd_encontrada}."
                    )
                    print(
                        "Confira 'debug_detectados.png': pode haver posicao vazia, peca fora da "
                        "area rosa, ou duas pecas coladas que o Watershed nao conseguiu separar."
                    )
                else:
                    print(f"\nLote completo: {qtd_encontrada}/{PECAS_POR_CAPTURA} pecas detectadas.")

                salvos = []

                # Itera sobre os pedaços isolados encontrados e os arquiva movendo-os para as respectivas pastas de rótulo selecionado do dataset
                # (os métodos de detecção agora devolvem {"caminho", "area_px"} em vez de
                # só o caminho — aqui só o caminho é necessário, a área é usada nas
                # auditorias físicas de analisar_foto_final.py)
                for objeto in recortes:
                    destino = self.salvar_amostra_dataset(objeto["caminho"], caminho_captura)
                    if destino is not None:
                        salvos.append(destino)

                print(f"Classe da captura: {self.rotulo_atual}")
                print(f"Recortes salvos no banco/dataset: {len(salvos)}")
                print("Totais atuais por classe:")

                # Exibe uma tabela consolidada resumida diretamente no terminal informando o andamento do preenchimento das amostras
                for _, classe, descricao in CLASSES_OBJETOS:
                    print(f"{descricao}: {self.contagens_dataset.get(classe, 0)}")

                for caminho in salvos:
                    print(f"Amostra salva: {caminho}")

                # Nota de desenvolvimento original: O gatilho de retreino automático após cada captura foi deixado desativado (comentado) por padrão
                # para evitar travamentos indesejados da câmera, visto que treinar uma IA consome muito poder de processamento computacional
                # self.atualizar_modelo_automaticamente()
        finally:
            # Encerra de forma segura as comunicações de hardware da câmera e destrói as janelas gráficas de vídeo geradas
            self.imagem.release()
            cv2.destroyAllWindows()


# Inicializador executável do roteiro de coleta
if __name__ == "__main__":
    coletor = ColetorDataset()  # Inicializa e configura a classe do coletor de dados
    coletor.camera()  # Dispara o ambiente de captação interativo por vídeo