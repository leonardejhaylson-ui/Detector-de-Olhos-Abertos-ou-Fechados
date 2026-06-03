# Sistema Inteligente de Monitoramento de Olhos

Projeto em Python para detectar, em tempo real via webcam, se os olhos estão **ABERTOS** ou **FECHADOS**, contar piscadas, identificar sinais de sonolência e registrar eventos em logs.

## Funcionalidades

- Captura de vídeo em tempo real com OpenCV.
- Detecção de rosto com MediaPipe Tasks Vision Face Landmarker.
- Localização dos olhos esquerdo e direito por landmarks faciais.
- Cálculo do **Eye Aspect Ratio (EAR)** para classificação dos olhos.
- Overlay com status, FPS, tempo de execução, EAR e total de piscadas.
- Contador de piscadas com proteção contra contagens duplicadas.
- Alerta visual de sonolência após olhos fechados por mais de 3 segundos.
- Logs em `logs/system.log` e exceções em `logs/errors.log`.
- Arquitetura modular preparada para reconhecimento facial, classificação comportamental e backend.

## Estrutura

```text
app/
├── main.py
├── vision/
│   ├── face_detector.py
│   ├── eye_detector.py
│   └── drowsiness_detector.py
├── tracking/
│   └── blink_counter.py
├── ui/
│   └── overlay.py
├── logs/
│   └── logger.py
├── config/
│   └── settings.py
└── utils/
    └── helpers.py
```

## Requisitos

- Python 3.11+
- Webcam local
- Ambiente virtual (`venv`)

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Execução

```bash
python -m app.main
```

Opções úteis:

```bash
python -m app.main --camera 0 --ear-threshold 0.23 --drowsiness-seconds 3 --width 1280 --height 720 --model models/face_landmarker.task
```

Pressione `q` ou `ESC` para encerrar.

Na primeira execução, se `models/face_landmarker.task` não existir, o aplicativo tenta baixar automaticamente o modelo oficial do MediaPipe Face Landmarker. Se o ambiente estiver sem rede, baixe o arquivo manualmente e informe o caminho com `--model`.

## Sensibilidade

A classificação é baseada no EAR médio dos dois olhos:

- EAR menor que `--ear-threshold`: `FECHADO`
- EAR maior ou igual a `--ear-threshold`: `ABERTO`

Se houver muitos falsos positivos, ajuste `--ear-threshold`. Valores comuns ficam entre `0.20` e `0.28`, dependendo da câmera, iluminação e formato do rosto.

## Logs

Eventos de status e alertas são gravados em:

```text
logs/system.log
```

Erros são gravados em:

```text
logs/errors.log
```

Exemplo:

```text
[13:25:12] STATUS -> OLHOS FECHADOS
[13:25:15] ALERTA -> SONOLÊNCIA DETECTADA
[13:25:20] STATUS -> OLHOS ABERTOS
```

## Testes

```bash
pytest
```

Os testes cobrem EAR, classificação dos olhos, contador de piscadas, detecção de sonolência e helpers de FPS.

## Próximas evoluções

- Estado intermediário `PISCANDO`.
- Classificação comportamental: atento, sonolento e distraído.
- Reconhecimento facial de usuários cadastrados.
- API com FastAPI para histórico e estatísticas.
