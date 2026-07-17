import os
import sqlite3
import time
from analisar_foto_final import CLASSES_OBJETOS


def sincronizar_imagens_manuais():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pasta_dataset = os.path.join(base_dir, "dataset")

    # O banco de dados geralmente herda o nome definido na classe Analise (ex: "sistema.db" ou "dados.db")
    # Ajuste o nome do arquivo .db abaixo se o seu banco tiver outro nome:
    caminho_banco = os.path.join(base_dir, "banco_objetos.db")

    if not os.path.exists(pasta_dataset):
        print("[Erro] Pasta 'dataset' nao encontrada.")
        return

    # Conecta ao banco de dados SQLite
    conexao = sqlite3.connect(caminho_banco)
    cursor = conexao.cursor()

    criado_em = time.strftime("%Y-%m-%d %H:%M:%S")
    novos_registros = 0

    print("Iniciando a sincronizacao de fotos inseridas manualmente...")

    # Percorre cada subpasta de classe no dataset
    for _, classe, descricao in CLASSES_OBJETOS:
        pasta_classe = os.path.join(pasta_dataset, classe)
        if not os.path.exists(pasta_classe):
            continue

        # Lista os arquivos de imagem dentro da pasta da classe
        arquivos = [f for f in os.listdir(pasta_classe) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        for arquivo in arquivos:
            caminho_completo = os.path.join(pasta_classe, arquivo)

            # Insere no banco apenas se o caminho do arquivo ainda nao estiver registrado
            cursor.execute(
                """
                INSERT
                OR IGNORE INTO dataset_imagens (classe, caminho_imagem, origem_captura, criado_em)
                VALUES (?, ?, ?, ?)
                """,
                (classe, caminho_completo, "importacao_manual", criado_em),
            )

            # Se uma linha foi de fato inserida, incrementa o contador
            if cursor.rowcount > 0:
                novos_registros += 1

    conexao.commit()
    conexao.close()

    print("\n=== PROCESSO CONCLUIDO ===")
    print(f"-> {novos_registros} novas imagens foram indexadas com sucesso no banco de dados SQLite!")
    print("Agora você já pode rodar o treinamento ('T' no menu ou chamando o script de treino).")


if __name__ == "__main__":
    sincronizar_imagens_manuais()