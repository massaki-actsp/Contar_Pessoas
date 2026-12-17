# Editor de pallets · versão 3

## No Windows

Extraia o ZIP antes de abrir. Para atualizar Contar_Pessoas, guarde uma cópia dos arquivos locais e extraia a atualização na raiz do projeto. Use o ambiente Python do projeto. Instale as dependências com `python -m pip install -r requirements.txt`. Se estiver usando a edição independente, use `python -m pip install -r requirements-editor.txt`.

Execute **Abrir_Editor.bat** ou **python editor_pallet.py**. O navegador abre em http://127.0.0.1:5055. Mantenha a janela do terminal aberta. Encerre com Ctrl+C. Se o painel principal já estiver rodando, use **Administração / Treinamento → Editor de pallet**. Evite executar dois servidores gravando na mesma pasta.

## Registrar fotos ou vídeos

1. Selecione a origem real, sintética ou diagnóstico. Para cada sequência, use um nome único com letras sem acentos, números, hífen ou sublinhado.
2. Abra uma foto ou vídeo compatível com seu navegador. No vídeo, pause e use **Capturar quadro pausado**. Confira a sequência sugerida pelo nome do vídeo. Grave quadros em ordem crescente. Só os quadros selecionados serão armazenados.
3. Informe a quantidade visível e a altura máxima entre todas as pilhas. Exemplo para três sacos embaixo, dois no meio e um acima: total 6, altura 3. Uma cena vazia recebe 0 e 0. Ao avançar no mesmo vídeo confira os campos, pois os números são mantidos.
4. Em **Avaliação independente**, salve a referência sem polígonos. Use o mesmo recorte monitorado pelo sistema. Para avaliar os alertas, registre quadros consecutivos, sem saltos. Para fotos isoladas, use sequências distintas e avalie contagem e altura.
5. Em **Retreino** ou **Validação do treino**, clique nas bordas de cada saco e feche um contorno por instância. Salve com o botão do dataset. Cada divisão precisa de sequências diferentes. Validação do treino aceita apenas imagens reais. Evite usar cenas de diagnóstico no treino caso queira medir generalização.
6. Para revisar dados externos, escolha **Retreino → Abrir pasta dataset**. Selecione a pasta que contém images/train, images/val, labels/train e labels/val. O editor associa imagens JPG ou PNG com arquivos TXT de mesmo nome e carrega um par por vez. Use polígonos YOLO de classe 0 (Acucar). Confira a altura e a sequência de cada par. A divisão acompanha a pasta. Salvar cria uma nova amostra. Não reimporte o dataset ativo na mesma pasta.

## Exportar e usar

Use **Baixar coleta e dataset (.zip)** no computador servidor via localhost. O arquivo inclui as imagens e os rótulos ativos, inclusive os já existentes, e data.yaml quando cadastrado. Revise o conteúdo antes de compartilhar. Pesos e vídeos completos ficam de fora. As amostras do editor ficam em coleta.csv. Cada origem tem seu próprio arquivo avaliacao/ORIGEM/casos.csv. A verificação de duplicidade considera os registros deste editor, sem reconhecer recortes ou recompressões. Não altere a sequência para reaproveitar a mesma cena entre divisões.

Na versão completa, use o painel de treino do projeto. Reserve pelo menos quatro imagens positivas para train e uma para val por classe. Esses mínimos não garantem precisão. Para avaliar com o modelo treinado, na raiz execute:

    python validar_estoque.py avaliacao/real/casos.csv --modelo models/custom_seg_best.pt > relatorio.json

A edição independente permite coletar e exportar sem instalar YOLO. Para retreinar ou medir a precisão, use o projeto completo. Se transferir a coleta para outra instalação, faça backup e evite sobrescrever amostras existentes.
