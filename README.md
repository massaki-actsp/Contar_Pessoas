# Monitor de Estoque com YOLOv8 Segment

Projeto modular em Python para segmentar e contar embalagens visíveis, agrupá-las
em pilhas e estimar suas camadas. Funciona com webcam, vídeo ou stream RTSP e
inclui coleta, treinamento e regras logísticas por classe.

## 1. Requisitos

- Python 3.10 ou superior (recomendado: 3.12)
- Webcam ou arquivo de vídeo
- Windows, Linux ou macOS
- GPU NVIDIA é opcional; o Ultralytics usa CPU quando CUDA não está disponível

## 2. Instalação

Crie um ambiente virtual chamado `VisaoComp` dentro da pasta do projeto. Isso
isola as dependências de visão computacional das demais instalações do Python.

### Windows PowerShell

```powershell
Set-Location 'C:\Users\massa\Documents\Contar_Pessoas'
py -3.12 -m venv VisaoComp
.\VisaoComp\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Se a política do PowerShell bloquear a ativação, execute apenas na sessão atual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\VisaoComp\Scripts\Activate.ps1
```

Após a ativação, o prompt deve começar com `(VisaoComp)`. Confirme também que o
interpretador pertence ao ambiente:

```powershell
python -c "import sys; print(sys.executable)"
```

O caminho exibido deve terminar em `Contar_Pessoas\VisaoComp\Scripts\python.exe`.

### Linux/macOS

```bash
cd /caminho/para/Contar_Pessoas
python3 -m venv VisaoComp
source VisaoComp/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

No Linux/macOS, valide o ambiente com:

```bash
python -c "import sys; print(sys.executable)"
```

Para sair do ambiente virtual em qualquer sistema operacional:

```bash
deactivate
```

Na primeira execução, o Ultralytics pode baixar `yolov8n-seg.pt` automaticamente.

## 3. Contagem em tempo real

Webcam padrão, YOLOv8 e classe `person` (ID COCO 0):

```bash
python main.py
```

Arquivo de vídeo:

```bash
python main.py --video videos/entrada.mp4
```

Stream RTSP:

```bash
python main.py --video "rtsp://usuario:senha@ip:554/stream"
```

Salvar vídeo anotado:

```bash
python main.py --video videos/entrada.mp4 --salvar-saida resultados/contagem.mp4
```

Modo OpenCV leve, indicado para câmera fixa e fundo controlado:

```bash
python main.py --modo opencv --area-min 1800
```

O modo OpenCV detecta regiões em movimento; ele não reconhece semanticamente pessoas. Para maior precisão e ambientes movimentados, use YOLO.

Modelo de segmentação customizado e múltiplas classes:

```bash
python main.py `
    --modelo models/custom_seg_best.pt `
    --classes 0 1 `
    --conf 0.4
```

Pressione `q` para encerrar. A variável **Contagem Total** mostra quantas
detecções estão presentes no quadro atual. Ela aumenta quando um objeto aparece
e diminui quando ele deixa a imagem; não representa um acumulado histórico.

Quando a fonte é uma webcam, a janela exibe o seletor **Webcam (0-3)**:

- `0`: webcam nativa;
- `1`: webcam externa;
- `2`: câmera traseira de smartphone;
- `3`: câmera frontal de smartphone.

A troca ocorre em tempo real. Se o dispositivo selecionado não estiver
disponível, a câmera anterior permanece ativa e uma mensagem aparece na tela.
As câmeras do smartphone precisam estar expostas ao computador como dispositivos
de webcam, por USB, câmera virtual ou aplicativo de transmissão compatível.

### Acesso pelo smartphone na mesma rede

Executar apenas `python main.py` abre a webcam local e **não** mostra um endereço
de rede. Para exibir o IP e usar diretamente a câmera traseira ou frontal pelo
navegador do celular, abra o PowerShell e execute:

```powershell
Set-Location 'C:\Users\massa\Documents\Contar_Pessoas'
.\VisaoComp\Scripts\python.exe main.py --servidor-mobile
```

Não feche o PowerShell enquanto estiver utilizando o celular. O terminal exibirá
uma mensagem semelhante a:

```text
Interface móvel disponível na rede local:
  https://192.168.1.53:5000
```

O número do IP pode mudar quando o computador se reconectar à rede. Sempre use o
endereço mostrado na execução atual.

No smartphone:

1. Conecte-o à mesma rede Wi-Fi do computador.
2. Abra no navegador o endereço HTTPS exibido no PowerShell.
3. Se aparecer um aviso sobre o certificado local, escolha **Avançado** e depois
   a opção para continuar.
4. Autorize o navegador a utilizar a câmera.
5. Selecione a câmera traseira ou frontal.
6. Toque em **Iniciar câmera**.

A imagem permanece na rede local e a página mostra as caixas detectadas e a
**Contagem Total** em tempo real.

### Alerta de limite estrutural e área de monitoramento

Na aba **Administração / Treinamento**, o administrador configura duas regras
independentes por classe: **alertar quantidade a partir de** e **altura máxima
permitida**. O valor `0` desativa a regra de quantidade. A altura alerta somente
quando a pilha ultrapassa o máximo; assim, vários sacos lado a lado podem formar
uma camada sem disparar o limite estrutural. A configuração fica em
`config/monitoring.json`.

Na mesma aba, configure a área de monitoramento com X, Y, largura e altura em
percentuais da imagem. A borda amarela mostra a área ativa; somente detecções
cujo centro esteja dentro dela entram na **Contagem Total** e na avaliação do
limite. Isso evita contar produtos de corredores, pallets ou pilhas vizinhas.

Teste imediato:

1. Execute `python main.py --servidor-mobile` e abra o endereço HTTPS exibido.
2. Na aba administrativa, confirme classe `Acucar` e valor de disparo `2`.
3. Ajuste a área amarela para abranger apenas a posição da pilha.
4. Mostre um saco: o alerta deve permanecer oculto.
5. Mostre dois ou mais sacos: deve surgir **ACIMA DO SUPORTADO**.

Na janela local, a mesma configuração é aplicada automaticamente. Para pedir
Full HD à webcam fixa:

```powershell
python main.py --video 1 --modelo models/custom_seg_best.pt --classes 0 --conf 0.20 --camera-width 1920 --camera-height 1080
```

A resolução efetiva depende da câmera, do driver e da taxa de quadros suportada.

### Ajuste de confiança durante a detecção

Na aba **Contagem**, mova o slider **Confiança mínima** entre 1% e 100%. O novo
valor é aplicado às detecções seguintes sem reiniciar a câmera ou o servidor.
Valores menores recuperam objetos mais difíceis, mas tendem a aumentar falsos
positivos; valores maiores exigem evidência visual mais forte e podem deixar de
contar embalagens parcialmente ocultas.

O detector conserva internamente candidatos a partir de 5% apenas para que o
validador compare a máscara completa com possíveis fragmentos. Esses candidatos
não são contabilizados nem exibidos se o resultado validado ficar abaixo da
confiança escolhida no slider.

Na janela local, use a barra **Confianca minima (%)** no topo da janela. O valor
ativo também é escrito sobre o vídeo. O controle se aplica ao modo YOLO; o modo
OpenCV por movimento não produz uma confiança de classificação equivalente.

Na primeira execução, o Firewall do Windows pode solicitar autorização. Permita
o acesso em **redes privadas** para que o smartphone consiga abrir a página.

Se a porta padrão estiver ocupada:

```powershell
.\VisaoComp\Scripts\python.exe main.py --servidor-mobile --porta 5443
```

Para encerrar o servidor, retorne ao PowerShell e pressione `Ctrl+C`.

### Argumentos do `main.py`

| Argumento | Uso |
|---|---|
| `--video` | Índice de webcam, arquivo ou URL RTSP; padrão `0` |
| `--modo` | `yolo` ou `opencv` |
| `--modelo` | Pesos YOLO `.pt` |
| `--classes` | Um ou mais IDs de classes |
| `--conf` | Confiança mínima do YOLO |
| `--area-min` | Área mínima de contorno no modo OpenCV |
| `--camera-width` / `--camera-height` | Resolução solicitada à webcam; padrão 1920 × 1080 |
| `--camera-indices NATIVA EXTERNA TRASEIRA FRONTAL` | Mapeia as quatro opções aos índices OpenCV; padrão `0 1 2 3` |
| `--servidor-mobile` | Inicia a página HTTPS para câmera do smartphone na rede local |
| `--porta` | Porta do servidor móvel; padrão `5000` |
| `--salvar-saida [ARQUIVO]` | Salva o vídeo processado |

### Anotação administrativa de instâncias

Na aba **Administração / Treinamento**, selecione uma foto (ou capture um
quadro da câmera) para abrir o editor de segmentação. Clique ao longo do
contorno do primeiro saco, use **Finalizar saco** e repita para cada saco
visível. Use **Desfazer ponto/saco** se necessário; depois salve a imagem
anotada. Cada polígono gera uma linha no rótulo YOLO Segment. A imagem
sem polígonos não é aceita na API de coleta. Imagens existentes com
rótulos retangulares aproximados **não são corrigidas automaticamente**
e precisam ser revisadas antes de um treinamento destinado à operação.

A entrada de várias imagens é feita uma por vez para permitir
anotações individuais. A captura da webcam também deve ser revisada
antes de ser salva. O editor não infere contornos por conta própria.

## 4. Treinar produtos para controle de estoque

O perfil de estoque inicia com duas classes de exemplo:

| ID esperado | Classe YOLO | Produto |
|---:|---|---|
| 0 | `pacote_acucar` | Pacote de açúcar |
| 1 | `saco_cimento` | Saco de cimento |

Inicie a coleta guiada das duas classes:

```powershell
python -m treinamento_novo --perfil-estoque --epochs 80 --cam 0
```

Na primeira etapa, enquadre somente um pacote de açúcar, selecione sua caixa e
salve várias amostras. Pressione `n` para avançar ao saco de cimento. Na última
classe, pressione `t` para validar o dataset e treinar.

O treinamento exige no mínimo cinco imagens por classe, distribuídas
automaticamente em quatro para treino e uma para validação. Esse mínimo serve
apenas para validar o fluxo; para uso real, capture pelo menos 100 imagens por
produto, variando:

- marca, embalagem, lote e pequenas deformações;
- distância, rotação e posição no quadro;
- iluminação e fundo;
- oclusões parciais;
- unidades isoladas e agrupadas.

Use sempre o mesmo nome para o mesmo produto. A aba administrativa agora trata
`Açúcar`, `Acucar`, `acucar` e `ACUCAR` como a mesma classe, evitando duplicações
acidentais. O painel de status mostra, para cada classe, quantas amostras existem
em **treino / validação** e o servidor recusa o início com uma mensagem JSON
clara enquanto o mínimo `4 / 1` não tiver sido atingido.

### Controles da coleta


- `s`: selecionar manualmente a região do produto; confirme com Enter ou Espaço;
- `a`: tentar uma auto-sugestão simples de região;
- `c` ou `ESPAÇO`: salvar frame e polígono retangular da região atual;
- `r`: limpar a caixa;
- `n`: avançar à próxima classe no perfil de estoque;
- `t`: treinar após a última classe;
- `q` ou `ESC`: sair preservando as amostras.

Para conferir os IDs cadastrados:

```powershell
python -m treinamento_novo --listar-classes
```

Ao terminar, o melhor peso é publicado em `models/custom_seg_best.pt`. Execute o
controle com as duas classes:

```powershell
python main.py --modelo models/custom_seg_best.pt --classes 0 1 --conf 0.2
```

A tela mostra a soma das unidades detectadas no quadro atual em **Contagem
Total**. Uma única máscara retangular é registrada por imagem na coleta
integrada. Para anotar várias unidades ou contornos precisos no mesmo frame,
use CVAT, Label Studio ou outro anotador compatível com YOLO Segment.

### Preparação para teste no estoque real

- Fixe rigidamente a câmera; não altere posição, zoom ou foco depois da coleta.
- Use lente cujo campo de visão mostre toda a pilha com margem pequena. Mais
  pixels por embalagem costuma ajudar mais que um campo excessivamente aberto.
- Evite contraluz, reflexos e sombras móveis; prefira iluminação difusa e
  constante. Desative foco/exposição automáticos se a câmera permitir.
- Colete e anote quadros da instalação final: pilhas de 1 até acima do limite,
  unidades lado a lado, parcialmente sobrepostas, deformadas e ocluídas por mão
  ou operador. Inclua imagens vazias e objetos visualmente parecidos.
- Em cenas com várias unidades, cada embalagem visível precisa de seu próprio
  polígono. A captura simplificada da aba administrativa assume um
  objeto central e não basta para esse dataset; use CVAT ou Label Studio para
  anotar quadros com múltiplas embalagens.
- Separe validação e teste por sequência ou dia, não por frames vizinhos do
  mesmo vídeo, para evitar uma precisão artificialmente alta.

Antes de liberar um aviso operacional, grave vídeos representativos e meça por
classe: precisão, revocação, erro de contagem por quadro e taxa de falsos
alertas. Escolha o limiar de confiança com base nesses resultados.

### Arquitetura recomendada para produção

```text
Câmera fixa Full HD/4K
        ↓
Captura + watchdog do stream
        ↓
ROI → YOLO Segment → máscaras individuais
        ↓
analisador espacial → pilhas e camadas
        ↓
regras separadas de quantidade total e altura máxima
        ↓
alerta visual + registro do evento + integração opcional
```

O próximo estágio recomendado é acrescentar estabilização temporal (exigir a
condição em vários quadros consecutivos) e registrar uma imagem do evento. Para
uma garantia estrutural real, complemente a visão com regra de altura/peso e,
quando aplicável, sensor de carga: uma embalagem totalmente oculta não pode ser
contada por uma única câmera RGB.

### Adicionar outros produtos

Use o mesmo perfil com uma lista personalizada:

```powershell
python -m treinamento_novo `
    --perfil-estoque `
    --classes-estoque pacote_acucar saco_cimento caixa_leite garrafa_oleo `
    --epochs 100
```

Também é possível coletar somente uma nova classe:

```powershell
python -m treinamento_novo --classe "caixa_leite" --epochs 80 --cam 0
```

## 5. Treinar um dataset já coletado

```bash
python -m treinamento_novo --treinar-agora --epochs 80
```

Ao terminar, o melhor peso é copiado para `models/custom_seg_best.pt`. Para usá-lo:

```bash
python main.py --modelo models/custom_seg_best.pt --classes 0
```

Confira os IDs com `python -m treinamento_novo --listar-classes` ou no bloco
`names` de `dataset/data.yaml`.

## 6. Estrutura

```text
person_counter_yolov8/
├── main.py
├── mobile_server.py
├── detectors/
│   ├── base.py
│   ├── opencv_tracker.py
│   └── yolo_tracker.py
├── utils/
│   └── line_counter.py
├── treinamento_novo/
│   ├── __init__.py
│   ├── __main__.py
│   ├── collector.py
│   └── trainer.py
├── dataset/                  # criado durante a coleta
├── models/                   # recebe custom_seg_best.pt
├── training_runs/            # métricas e artefatos do Ultralytics
├── tests/
│   ├── generate_test_assets.py
│   ├── test_camera_selector.py
│   ├── test_line_counter.py
│   ├── test_mobile_server.py
│   ├── test_training_dataset.py
│   └── test_yolo_tracker.py
├── test_assets/
│   ├── cruzamento_sintetico.mp4
│   ├── pessoas_movimento_yolo.mp4
│   ├── pessoas_ultralytics.jpg
│   └── pessoas_ultralytics_resultado.jpg
├── requirements.txt
└── README.md
```

## 7. Observações de engenharia

- A contagem é recalculada em cada quadro e corresponde ao número de caixas detectadas naquele instante.
- Objetos que deixam a imagem deixam de fazer parte da contagem imediatamente após não serem mais detectados.
- O modo YOLO faz uma nova detecção em cada quadro. O modo OpenCV usa movimento e funciona melhor com câmera fixa.
- Para produção, considere calibração por câmera, watchdog do stream e execução sem interface gráfica.
- A área monitorada e os limites por classe ficam em `config/monitoring.json`.
- O alerta avalia objetos visíveis; ele não mede peso, integridade da embalagem
  nem unidades completamente escondidas.

## 8. Testes

Execute os comandos desta seção com o ambiente `VisaoComp` ativado e a partir
da raiz do projeto.

### 8.1 Testes unitários

```powershell
python -m unittest discover -s tests -v
```

Os testes existentes verificam os componentes auxiliares e a validação do
dataset multiclasse sem depender da webcam.

### 8.2 Teste de detecção YOLO em imagem

O arquivo `test_assets/pessoas_ultralytics.jpg` é a imagem pública de exemplo
[`bus.jpg`](https://ultralytics.com/images/bus.jpg), distribuída pelo repositório
de assets da Ultralytics. Execute:

```powershell
python -c "from ultralytics import YOLO; r=YOLO('yolov8n-seg.pt').predict('test_assets/pessoas_ultralytics.jpg', classes=[0], conf=0.35); r[0].save(filename='test_assets/pessoas_teste_local.jpg'); print('Pessoas:', len(r[0].boxes))"
```

O modelo testado detecta três pessoas com confiança mínima de 35%. Compare o
arquivo gerado com `test_assets/pessoas_ultralytics_resultado.jpg`, que contém o
resultado visual de referência.

Uma imagem estática valida a detecção e a contagem do quadro.

### 8.3 Teste completo do modo OpenCV

O vídeo sintético contém silhuetas em movimento:

```powershell
python main.py `
    --modo opencv `
    --video test_assets/cruzamento_sintetico.mp4 `
    --area-min 600 `
    --salvar-saida test_assets/resultado_opencv.mp4
```

Os PNGs `opencv_cenario_entrada.png` e `opencv_cenario_saida.png` permitem
inspecionar os dois objetos sintéticos sem abrir o vídeo.

### 8.4 Teste completo do modo YOLO

O vídeo `pessoas_movimento_yolo.mp4` anima uma imagem com pessoas para validar a
contagem visível:

```powershell
python main.py `
    --modo yolo `
    --video test_assets/pessoas_movimento_yolo.mp4 `
    --modelo yolov8n-seg.pt `
    --classes 0 `
    --conf 0.35 `
    --salvar-saida test_assets/resultado_yolo.mp4
```

Na primeira execução, os pesos `yolov8n-seg.pt` são baixados automaticamente.

### 8.5 Teste com webcam

```powershell
python main.py --video 0 --modo yolo --classes 0 --conf 0.35
```

Entre e saia do enquadramento para confirmar que **Contagem Total** acompanha a
quantidade de pessoas atualmente visíveis. Pressione `q` para encerrar.

### 8.6 Recriar os arquivos sintéticos

```powershell
python tests/generate_test_assets.py
```

Esse comando recria os dois PNGs e os vídeos MP4. A imagem real precisa estar
em `test_assets/pessoas_ultralytics.jpg` para que o vídeo YOLO seja regenerado.

## 9. Diagnóstico rápido

```bash
python main.py --help
python -m treinamento_novo --help
python -m compileall .
python -m unittest discover -s tests -v
```

Se a câmera não abrir, tente `--video 1` ou feche outros aplicativos que estejam usando a webcam.

## Validador de instâncias de açúcar (sobresegmentação)

O módulo `instance_validator.py` atua **após a inferência e o recorte lógico por
ROI, antes de contar, analisar pilhas/camadas, desenhar máscaras e confirmar
alertas**. É compartilhado pelo desktop e pelo servidor mobile. O validador
não altera pesos do YOLO, não funde máscaras apenas porque estão próximas e
não suaviza artificialmente a contagem. Detecções de outras classes ou sem
máscara (como classificadores H5) passam intactas. O alvo é `Acucar`/`Açúcar`,
ignorando acentos e caixa.

### Configuração

Na interface mobile, abra **Administração / Treinamento → Validação de
instâncias (Açúcar)**. Os valores são carregados ao abrir a aba, gravados em
`config/monitoring.json` e aplicados ao próximo quadro. A tela de contagem
mostra quantas detecções (dentro da ROI) foram recebidas e descartadas.
Para o desktop, altere a mesma configuração e reinicie a aplicação. Não execute
dois processos escrevendo o mesmo arquivo de configuração ao mesmo tempo.

| Parâmetro JSON | Padrão | Ação |
|---|---:|---|
| `enabled` | true | Ativar/desativar toda a validação |
| `min_area_ratio` | 0.0005 (0,05%) | Área rasterizada mínima relativa ao quadro |
| `min_fill_ratio` | 0.50 (50%) | Área da máscara dividida pela sua caixa envolvente |
| `max_aspect_ratio` | 6.0 | Limite lado maior / lado menor da caixa da máscara |
| `duplicate_iou` | 0.65 (65%) | Interseção / união de máscaras para suprimir duplicatas; fica a de maior confiança |
| `containment_ratio` | 0.90 (90%) | Fração da máscara menor contida na maior |
| `max_fragment_ratio` | 0.65 (65%) | Área máxima da menor em relação à maior para a regra de contenção; fica a maior |

A interface usa porcentagens; o JSON usa frações (exceto proporção de lados).
`GET /api/admin/instance-validator` fornece a configuração e
`POST /api/admin/instance-validator` salva um objeto de configuração completo
(campos omitidos retornam aos padrões). Valores inválidos são rejeitados.
A resposta de `POST /api/frame` inclui `instance_validation`: contagem bruta
dentro da ROI, aceita, descartada e motivos (`invalid_mask`, `small_area`,
`low_fill`, `aspect_ratio`, `contained_fragment`, `duplicate_iou`).
A alteração dos parâmetros reinicia o contexto do estabilizador, mantendo a
confirmação de 5 quadros e a limpeza de 10 quadros. As rotas administrativas
seguem a interface local existente, sem autenticação: não exponha o servidor
à internet ou a redes não confiáveis.

### Teste e calibração

Para testar com seu modelo (preserve o arquivo local
`models/custom_seg_best.pt` ao atualizar o código):

```powershell
python main.py --modelo models/custom_seg_best.pt --classes 0 --conf 0.35
python main.py --servidor-mobile --modelo models/custom_seg_best.pt --classes 0 --conf 0.35
python -m unittest discover -s tests -v
```

1. Mostre um pacote inteiro, depois dois pacotes reais próximos e empilhados.
2. Compare com o validador ligado e desligado, observando a contagem bruta,
   a contagem aceita e os motivos no JSON de `/api/frame`.
3. Se um pacote real estiver sendo rejeitado por preenchimento, reduza
   gradualmente `min_fill_ratio`. Se uma duplicata persistir, inspecione a
   sobreposição antes de reduzir `duplicate_iou`. Aumentar a área mínima pode
   excluir pacotes distantes; não ajuste apenas a confiança.
4. Repita com diferentes iluminações, distâncias, ângulos e oclusões. Anote um
   polígono por saco inteiro visível e valide com imagens independentes.

**Regressão de 17/12/2026:** 55 testes unitários/de integração passaram em
Python 3.12 (Linux), NumPy 2.3.5, OpenCV headless 4.14.0 e Flask 3.1.3.
Incluem uma aproximação manual dos contornos vistos na captura (39% e 62%),
duplicatas por IoU, fragmentos contidos, dois pacotes vizinhos/encostados,
caixas sobrepostas com máscaras distintas, oclusão parcial, persistência,
API mobile, execução desktop simulada e confirmação temporal. A reprodução
geométrica do anexo resulta em 2 detecções brutas e 1 aceita; não é uma nova
inferência sobre a fotografia. A máscara irregular de maior confiança é
rejeitada por preenchimento, mantendo a mais compacta de menor confiança.
Isso corrige a contagem simulada, mas não reconstrói o contorno inteiro do saco.

**Limitações:** os limiares são heurísticos iniciais, não medição calibrada.
Dois fragmentos compactos e sem sobreposição podem continuar sendo contados
duas vezes; uma máscara real muito ocluída, inclinada ou irregular pode ser
rejeitada. Pacotes realmente sobrepostos quase integralmente também podem ser
confundidos com duplicatas. O peso YOLO personalizado não está versionado e
não foi possível testar inferência real, câmera física, navegador de celular
ou precisão em um conjunto de fotos reais. O classificador H5 não substitui
segmentação multi-instância. Para produção, valide com fotos e vídeos reais,
anotações individuais e pesos treinados. Os testes automatizados não
substituem a calibração nem certificam os alertas logísticos.
