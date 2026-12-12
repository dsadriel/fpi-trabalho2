# INF01046 — Trabalho Prático 2 (Python)

Implementação em Python das tarefas de **Reconstrução 3D (Estéreo)** e **Detecção e Rastreamento de Cantos (Harris)** utilizando o dataset colorido do KITTI (`data/2011_09_28_drive_0016`, câmeras `image_02` e `image_03`).

## Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main_trabalho2.py
```

> **Opções úteis de linha de comando:**
> - `--frames 30` — processa menos quadros na Tarefa 1 para teste rápido (padrão: `186`).
> - `--escala 1.0` — usa resolução total `1224 × 370` na Tarefa 1 (padrão: `0.5`).
> - `--janela 9` — altera o tamanho da janela SAD (ímpar, padrão: `7`).
> - `--quadro-inicial 10` — escolhe o instante `t = 0` dos 4 quadros sequenciais da Tarefa 2 (padrão: `0`).
> - `--apenas-t1` / `--apenas-t2` — executa somente a Tarefa 1 ou somente a Tarefa 2.

*(Para gerar os vídeos `.mp4`, é necessário ter o `ffmpeg` instalado no PATH.)*

## Estrutura do Projeto

- `main_trabalho2.py` — Script principal que executa as Tarefas 1 e 2 e salva todas as figuras e vídeos em `resultados/`.
- `src/calibracao.py` — Lê `calib_cam_to_cam.txt`, extrai distância focal (`fx`, `fy`), ponto principal (`cx`, `cy`) e baseline (`B ≈ 0,5373 m`), e verifica as linhas epipolares horizontais.
- `src/estereo_3d.py` — Correspondência estéreo por janela quadrada (SAD nos 3 canais RGB) ao longo das linhas epipolares, refinamento subpixel parabólico, verificação de consistência Esquerda-Direita (LRC), mapa de profundidade frontal (mais profundo = mais claro) e renderizador 3D visto a **45°**.
- `src/harris_movimento.py` — Detector de cantos de Harris (Sobel → tensor de estrutura → Gaussiana → resposta `R` → supressão de não-máximos) e correspondência de cantos via ZNCC em patches RGB com verificação mútua 1-para-1.
- `requirements.txt` — Dependências (`numpy`, `scipy`, `pillow`, `matplotlib`).

## Saídas geradas em `resultados/`

- `resultados/parte1/`
  - `fig_retificacao_epipolar.png` — Verificação visual das linhas epipolares horizontais.
  - `fig_comparacao_janelas_3_7_11.png` — Comparação dos mapas de profundidade com janelas `3×3`, `7×7` e `11×11`.
  - `fig_profundidade_frontal_q0.png` e `mapa_profundidade_frontal.mp4` — Mapa de profundidade frontal em tons de cinza (mais profundo = mais claro).
  - `fig_reconstrucao_3d_45graus_q0.png`, `fig_reconstrucao_3d_45graus_eixos_q0.png` e `reconstrucao_3d_45graus.mp4` — Reconstrução 3D colorida vista a 45°.
- `resultados/parte2a/`
  - `fig_harris_4_quadros.png` — Cantos de Harris (pontos vermelhos) em 4 quadros sequenciais (`t = 0, 1, 2, 3`).
- `resultados/parte2b/`
  - `fig_movimento_cantos_t0_t1_t2.png` e `fig_movimento_t0.png` / `t1` / `t2` — Vetores de movimento dos cantos (setas verdes) sobrepostos aos quadros `t = 0, 1, 2`.
