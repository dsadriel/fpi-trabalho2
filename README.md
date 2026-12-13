# INF01046 — Trabalho Prático 2 (Python)

Implementação em Python das tarefas de **Reconstrução 3D (Estéreo)** e **Detecção e Rastreamento de Cantos (Harris)** utilizando o dataset colorido do KITTI (`data/2011_09_28_drive_0016`, câmeras `image_02` e `image_03`).

---

## Organização do Repositório (Código e Dataset)

```text
fpi-trabalho2/
├── main_trabalho2.py                 # Script principal (orquestra Parte 1, Parte 2a e Parte 2b)
├── requirements.txt                  # Dependências Python (numpy, scipy, pillow, matplotlib)
├── enunciado.pdf                     # Enunciado do Trabalho Prático 2
├── src/                              # Módulos do algoritmo
│   ├── calibracao.py                 # Leitura de calib_cam_to_cam.txt e verificação epipolar
│   ├── estereo_3d.py                 # Disparidade SSD RGB, profundidade métrica e renderização 3D a 45°
│   └── harris_movimento.py           # Detector de cantos de Harris e rastreamento via ZNCC
├── data/                             # Dataset KITTI Raw (sequência de campus com câmera parada)
│   └── 2011_09_28_drive_0016/
│       ├── calib_cam_to_cam.txt      # Parâmetros intrínsecos, extrínsecos e retificados (P_rect_02/03)
│       ├── image_02/                 # Câmera esquerda colorida (RGB, 1224 × 370, 186 quadros)
│       │   ├── data/0000000000.png .. 0000000185.png
│       │   └── timestamps.txt
│       └── image_03/                 # Câmera direita colorida (RGB, 1224 × 370, 186 quadros)
│           ├── data/0000000000.png .. 0000000185.png
│           └── timestamps.txt
└── resultados/                       # Gerado automaticamente ao rodar (ignorado no git)
    ├── parte1/                       # Vídeos e figuras da Parte 1 (profundidade e 3D a 45°)
    ├── parte2a/                      # Cantos de Harris (pontos vermelhos em 4 quadros)
    └── parte2b/                      # Vetores de movimento dos cantos (setas verdes em t=0,1,2)
```

### Detalhes do Dataset (`2011_09_28_drive_0016`)

- **Sequência:** 186 quadros sincronizados (~10 fps, ~18,6 s) em uma faixa de pedestres de campus com câmera estática e pedestres, carros e ciclistas em movimento em diferentes profundidades.
- **Imagens utilizadas:** `image_02` (esquerda RGB) e `image_03` (direita RGB), PNG 8-bit `1224 × 370`.
- **Calibração e retificação:** o arquivo `calib_cam_to_cam.txt` informa `S_rect_02 = 1224 × 370`, confirmando que o par estéreo **já vem retificado** (câmeras paralelas com linhas epipolares horizontais), com distância focal `fx = fy = 707,05 px`, ponto principal `(604,08; 180,51)` e baseline `B = 0,5373 m`.
- **Dados ignorados no `.gitignore`:** pastas do KITTI que não são usadas neste trabalho (`velodyne_points/`, `oxts/`, `image_00/`, `image_01/`, `calib_imu_to_velo.txt` e `calib_velo_to_cam.txt`), além de `.venv/` e `resultados/`.

### Organização do Código

- `main_trabalho2.py` — Ponto de entrada com argumentos de linha de comando; carrega o par estéreo, executa as tarefas selecionadas e grava figuras (`.png`) e vídeos (`.mp4` via `ffmpeg`) nas subpastas de `resultados/`.
- `src/calibracao.py` — Faz o parsing de `calib_cam_to_cam.txt`, calcula `fx`, `fy`, `cx`, `cy` e `baseline`, e gera a figura de verificação das linhas epipolares horizontais.
- `src/estereo_3d.py` — Implementa:
  - `calcular_disparidade_ssd`: casamento de blocos por SSD nos 3 canais RGB ao longo das linhas epipolares, seguido de filtro de mediana 5×5 para suavidade espacial.
  - `calcular_profundidade_e_mapa`: converte disparidade em profundidade métrica `Z = (f * B) / d` e gera o mapa frontal em tons de cinza (**mais profundo = mais claro**).
  - `renderizar_vista_3d_45graus` e `salvar_figura_3d_eixos`: retroprojeção 3D colorida vista a **45°**.
- `src/harris_movimento.py` — Implementa:
  - `detectar_cantos_harris`: gradientes de Sobel, tensor de estrutura suavizado por Gaussiana, resposta `R = det(M) - k * trace(M)^2`, limiarização e supressão de não-máximos (NMS).
  - `rastrear_cantos`: correspondência 1-para-1 entre cantos consecutivos usando ZNCC em patches RGB (`15×15`) com verificação mútua (*cross-check*) e raio máximo de busca.

---

## Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main_trabalho2.py
```

> **Opções úteis de linha de comando:**
> - `--frames 30` — processa menos quadros na Parte 1 para teste rápido (padrão: `186`).
> - `--escala 0.5` — reduz a resolução pela metade na Parte 1 para teste rápido (padrão: `1.0`, resolução original `1224 × 370`).
> - `--janela 9` — altera o tamanho da janela SSD (ímpar, padrão: `7`).
> - `--quadro-inicial 150` — escolhe o instante `t = 0` dos 4 quadros sequenciais da Parte 2 (padrão: `150`).
> - `--apenas-t1` / `--apenas-t2` — executa somente a Parte 1 ou somente a Parte 2.

*(Para gerar os vídeos `.mp4`, é necessário ter o `ffmpeg` instalado no PATH.)*

---

## Saídas geradas em `resultados/`

- `resultados/parte1/`
  - `fig_retificacao_epipolar.png` — Verificação visual das linhas epipolares horizontais.
  - `fig_comparacao_janelas_3_7_11.png` — Comparação dos mapas de profundidade com janelas `3×3`, `7×7` e `11×11`.
  - `fig_profundidade_frontal_q0.png` e `mapa_profundidade_frontal.mp4` — Mapa de profundidade frontal em tons de cinza (mais profundo = mais claro).
  - `fig_reconstrucao_3d_45graus_q0.png`, `fig_reconstrucao_3d_45graus_eixos_q0.png`, `fig_reconstrucao_3d_topdown_q0.png` e `reconstrucao_3d_45graus.mp4` — Reconstrução 3D colorida vista a 45° e vista superior (*top-down*).
- `resultados/parte2a/`
  - `fig_harris_4_quadros.png` — Cantos de Harris (pontos vermelhos) em 4 quadros sequenciais (`t = 0, 1, 2, 3`).
- `resultados/parte2b/`
  - `fig_movimento_cantos_t0_t1_t2.png` e `fig_movimento_t0.png` / `t1` / `t2` — Vetores de movimento dos cantos (setas verdes) sobrepostos aos quadros `t = 0, 1, 2`.
