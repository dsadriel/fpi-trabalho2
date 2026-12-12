# INF01046 — Trabalho Prático 2 (MATLAB)

Implementação em MATLAB e Python das tarefas de **Reconstrução 3D (Estéreo)** e **Detecção e Rastreamento de Cantos (Harris)** utilizando o dataset colorido do KITTI (`data/2011_09_28_drive_0016`, câmeras `image_02` e `image_03`).

## Como executar em Python

```bash
python3 -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r python/requirements.txt
python python/main_trabalho2.py
```

Os resultados em Python são salvos em `resultados_python/` (incluindo os vídeos `.mp4` se `ffmpeg` estiver instalado).

## Como executar no MATLAB (Windows)

1. Abra o MATLAB no Windows.
2. Navegue até a pasta raiz deste repositório (`fpi-trabalho2`) usando o campo **Current Folder**.
3. Abra o arquivo `main_trabalho2.m` e clique em **Run** (ou digite `main_trabalho2` na Command Window).

> **Dica de teste rápido:** se quiser testar em poucos segundos antes de gerar os vídeos completos de 125 quadros, altere a linha `quadrosTarefa1 = 1:numQuadros;` para `quadrosTarefa1 = 1:20;` no topo de `main_trabalho2.m`.

## Estrutura dos Arquivos

- `main_trabalho2.m` — Script principal que executa as Tarefas 1 e 2 e gera todas as figuras e vídeos em `resultados/`.
- `src/ler_calibracao_kitti.m` — Lê `data/calib_cam_to_cam.txt` e extrai distância focal (`fx`, `fy`), ponto principal (`cx`, `cy`) e baseline (`B ≈ 0,5327 m`).
- `src/verificar_retificacao.m` — Confirma que o par estéreo colorido (`1242 × 375`) já corresponde a `S_rect_02`/`S_rect_03` e plota as linhas epipolares horizontais.
- `src/calcular_disparidade_sad.m` — Correspondência estéreo por janela quadrada (SAD nos 3 canais RGB) ao longo das linhas epipolares, com refinamento subpixel, verificação de consistência Esquerda-Direita (LRC) e filtro de mediana.
- `src/calcular_profundidade_e_mapa.m` — Calcula profundidade métrica `Z = (f * B) / d` e gera o mapa em tons de cinza com **pixels mais profundos mais claros**.
- `src/renderizar_quadro_3d.m` — Reconstrói a nuvem de pontos 3D colorida em metros e renderiza a vista a **45°**.
- `src/detectar_cantos_harris.m` — Implementação do detector de cantos de Harris (Sobel → tensor de estrutura → Gaussiana → resposta `R` → supressão de não-máximos).
- `src/rastrear_cantos.m` — Correspondência de cantos entre quadros consecutivos via ZNCC em patches RGB com verificação mútua 1-para-1.

## Saídas geradas em `resultados/`

- `fig_retificacao_epipolar.png` — Verificação visual das linhas epipolares horizontais.
- `fig_comparacao_janelas_3_7_11.png` — Comparação dos mapas de profundidade com janelas `3×3`, `7×7` e `11×11` (útil para a discussão de parâmetros).
- `fig_profundidade_frontal_q0.png` e `mapa_profundidade_frontal.mp4` — Mapa de profundidade frontal em tons de cinza (mais profundo = mais claro).
- `fig_reconstrucao_3d_45graus_q0.png` e `reconstrucao_3d_45graus.mp4` — Vídeo da reconstrução 3D vista a 45° com cores originais.
- `fig_harris_4_quadros.png` — Cantos de Harris (pontos vermelhos) em 4 quadros sequenciais (`t = 0, 1, 2, 3`).
- `fig_movimento_cantos_t0_t1_t2.png` e `fig_movimento_t0.png` / `t1` / `t2` — Vetores de movimento dos cantos (setas verdes) sobrepostos aos quadros `t = 0, 1, 2`.
