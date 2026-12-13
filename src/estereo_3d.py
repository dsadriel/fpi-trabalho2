"""Tarefa 1: Correspondência estéreo (SSD RGB), mapa de profundidade e renderização 3D a 45 graus."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter, median_filter
import matplotlib.pyplot as plt

from .calibracao import CalibracaoKitti


def calcular_disparidade_ssd(
    img_esq: np.ndarray,
    img_dir: np.ndarray,
    tam_janela: int = 7,
    d_max: int = 64,
    usar_lrc: bool = True,
    limiar_lrc: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula disparidade por casamento de blocos (SSD nos 3 canais RGB) em linhas epipolares."""
    if tam_janela % 2 == 0 or tam_janela < 1:
        raise ValueError("tam_janela deve ser um inteiro ímpar positivo.")

    l_img = img_esq.astype(np.float32) / 255.0
    r_img = img_dir.astype(np.float32) / 255.0
    h, w = l_img.shape[:2]
    d_max = min(d_max, w - 2)

    cost_vol = np.full((h, w, d_max + 1), np.inf, dtype=np.float32)

    for d in range(d_max + 1):
        # Diferença ao quadrado somada nos 3 canais RGB (SSD — Sum of Squared Differences)
        diff = l_img[:, d:, :] - r_img[:, : w - d, :]
        diff_rgb = (diff * diff).sum(axis=2)
        # Média/soma em janela quadrada tam_janela x tam_janela em O(1) por pixel
        cost_vol[:, d:, d] = uniform_filter(diff_rgb, size=tam_janela, mode="nearest")

    # Winner-Take-All
    idx_min = np.argmin(cost_vol, axis=2)
    disp = idx_min.astype(np.float32)

    # Refinamento subpixel parabólico
    yy, xx = np.indices((h, w))
    meio = (idx_min > 0) & (idx_min < d_max)
    if np.any(meio):
        ym, xm, dm = yy[meio], xx[meio], idx_min[meio]
        c_prev = cost_vol[ym, xm, dm - 1]
        c_curr = cost_vol[ym, xm, dm]
        c_next = cost_vol[ym, xm, dm + 1]
        denom = 2.0 * (c_prev - 2.0 * c_curr + c_next)
        delta = np.zeros_like(denom, dtype=np.float32)
        ok = np.isfinite(c_prev) & np.isfinite(c_curr) & np.isfinite(c_next) & (np.abs(denom) > 1e-6)
        delta[ok] = (c_prev[ok] - c_next[ok]) / denom[ok]
        delta = np.clip(delta, -0.5, 0.5)
        disp[meio] += delta

    # Máscara válida (ignora borda esquerda sem sobreposição estéreo)
    mascara_valida = np.ones((h, w), dtype=bool)
    mascara_valida[:, : min(d_max, w)] = False

    # Verificação de consistência Esquerda-Direita (LRC)
    if usar_lrc:
        cost_dir = np.full((h, w, d_max + 1), np.inf, dtype=np.float32)
        for d in range(d_max + 1):
            cost_dir[:, : w - d, d] = cost_vol[:, d:, d]
        disp_dir = np.argmin(cost_dir, axis=2).astype(np.float32)

        x_match = np.rint(xx - disp).astype(np.int32)
        dentro = (x_match >= 0) & (x_match < w)
        x_safe = np.clip(x_match, 0, w - 1)
        diff_lr = np.abs(disp - disp_dir[yy, x_safe])
        mascara_valida &= dentro & (diff_lr <= limiar_lrc) & (disp > 0.5)
    else:
        mascara_valida &= disp > 0.5

    # Preenchimento horizontal de oclusões (escolhe o fundo = menor disparidade entre vizinhos)
    disp_preenchido = _preencher_oclusoes_horizontal(disp, mascara_valida)

    # Filtro de mediana 5x5 preservando bordas
    disp_final = median_filter(disp_preenchido, size=5, mode="nearest")
    return disp_final, mascara_valida


def _preencher_oclusoes_horizontal(disp: np.ndarray, valida: np.ndarray) -> np.ndarray:
    h, w = disp.shape
    out = disp.copy()
    x_all = np.arange(w)

    for y in range(h):
        v = valida[y]
        idx = x_all[v]
        if idx.size == 0:
            out[y, :] = 1.0
            continue
        if idx.size == 1:
            out[y, :] = disp[y, idx[0]]
            continue

        inv = x_all[~v]
        if inv.size == 0:
            continue

        pos = np.searchsorted(idx, inv)
        idx_esq = idx[np.clip(pos - 1, 0, idx.size - 1)]
        idx_dir = idx[np.clip(pos, 0, idx.size - 1)]
        out[y, inv] = np.minimum(disp[y, idx_esq], disp[y, idx_dir])

    return out


def calcular_profundidade_e_mapa(
    disp_map: np.ndarray,
    fx: float,
    baseline: float,
    z_min: float = 3.0,
    z_max: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Converte disparidade em profundidade (m) e mapa cinza (mais profundo = mais claro)."""
    d_min = (fx * baseline) / z_max
    disp_segura = np.maximum(disp_map.astype(np.float32), np.float32(d_min))
    profundidade_m = (np.float32(fx) * np.float32(baseline)) / disp_segura

    z_clip = np.clip(profundidade_m, z_min, z_max)
    norm_z = (z_clip - z_min) / (z_max - z_min)
    mapa_cinza = np.rint(norm_z * 255.0).astype(np.uint8)
    return profundidade_m, mapa_cinza


def renderizar_vista_3d_45graus(
    img_cor: np.ndarray,
    profundidade_m: np.ndarray,
    calib: CalibracaoKitti,
    largura_out: int = 960,
    altura_out: int = 540,
    azimute_graus: float = 45.0,
    elevacao_graus: float = 16.0,
    z_min: float = 2.5,
    z_max: float = 42.0,
) -> np.ndarray:
    """Projeta a nuvem 3D colorida para uma câmera virtual a 45 graus (com Z-buffer).

    Retorna uma imagem RGB uint8 (altura_out x largura_out x 3) rápida e nítida para vídeo.
    """
    h, w = img_cor.shape[:2]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = profundidade_m.astype(np.float32)

    # Coordenadas 3D da câmera original: X direita, Y baixo, Z frente (metros)
    x = (uu - calib.cx) * z / calib.fx
    y = (vv - calib.cy) * z / calib.fy

    # Filtra pontos válidos (remove céu infinito e ruídos extremos)
    val = np.isfinite(z) & (z >= z_min) & (z <= z_max) & (y >= -9.0) & (y <= 3.0)
    pts = np.stack([x[val], y[val], z[val]], axis=1)  # [N, 3]
    cores = img_cor[val]  # [N, 3] uint8

    # Ponto alvo (centro da cena ~13m à frente) e posição da câmera virtual a 45 graus
    alvo = np.array([0.0, -0.3, 13.0], dtype=np.float32)
    dist_cam = 17.0
    az = np.deg2rad(azimute_graus)
    el = np.deg2rad(elevacao_graus)

    # Câmera deslocada 45° para a direita e elevada acima do solo (Y negativo = para cima)
    cam_pos = alvo + np.array(
        [
            dist_cam * np.cos(el) * np.sin(az),
            -dist_cam * np.sin(el),
            -dist_cam * np.cos(el) * np.cos(az),
        ],
        dtype=np.float32,
    )

    # Base ortonormal da câmera virtual (look-at)
    forward = alvo - cam_pos
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float32)  # -Y é para cima
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)

    rel = pts - cam_pos
    xc = rel @ right
    yc = rel @ down
    zc = rel @ forward

    frente = zc > 0.5
    xc, yc, zc = xc[frente], yc[frente], zc[frente]
    cores = cores[frente]

    # Projeção pinhole na câmera virtual
    f_virt = 0.88 * largura_out
    u_v = np.rint(f_virt * (xc / zc) + largura_out * 0.5).astype(np.int32)
    v_v = np.rint(f_virt * (yc / zc) + altura_out * 0.52).astype(np.int32)

    dentro = (u_v >= 2) & (u_v < largura_out - 2) & (v_v >= 2) & (v_v < altura_out - 2)
    u_v, v_v, zc, cores = u_v[dentro], v_v[dentro], zc[dentro], cores[dentro]

    # Algoritmo do pintor (de trás para frente) + splatting 3x3 para superfície contínua
    ordem = np.argsort(-zc)
    u_v = u_v[ordem]
    v_v = v_v[ordem]
    cores = cores[ordem]

    canvas = np.full((altura_out, largura_out, 3), 24, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            canvas[v_v + dy, u_v + dx] = cores

    return canvas


def salvar_figura_3d_eixos(
    img_cor: np.ndarray,
    profundidade_m: np.ndarray,
    calib: CalibracaoKitti,
    caminho_saida: str | Path,
    passo: int = 3,
    azimute: float = 45.0,
    elevacao: float = 18.0,
    z_min: float = 2.5,
    z_max: float = 40.0,
) -> None:
    """Salva figura 3D com eixos métricos (matplotlib) vista a 45° para o relatório."""
    h, w = img_cor.shape[:2]
    uu, vv = np.meshgrid(
        np.arange(0, w, passo, dtype=np.float32),
        np.arange(0, h, passo, dtype=np.float32),
    )
    z = profundidade_m[::passo, ::passo].astype(np.float32)
    cores = img_cor[::passo, ::passo].astype(np.float32) / 255.0

    x_cam = (uu - calib.cx) * z / calib.fx
    y_cam = (vv - calib.cy) * z / calib.fy

    val = np.isfinite(z) & (z >= z_min) & (z <= z_max) & (y_cam >= -10.0) & (y_cam <= 3.5)

    fig = plt.figure(figsize=(10, 6), dpi=150, facecolor="#141418")
    ax = fig.add_subplot(111, projection="3d", facecolor="#1e1e24")
    ax.scatter(
        x_cam[val],
        z[val],
        -y_cam[val],
        c=cores[val],
        s=3.5,
        marker=".",
        depthshade=False,
    )
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, z_max)
    ax.set_zlim(-2.5, 9.0)
    ax.view_init(elev=elevacao, azim=-90 + azimute)
    ax.set_xlabel("X lateral (m)", color="white")
    ax.set_ylabel("Profundidade Z (m)", color="white")
    ax.set_zlabel("Altura (m)", color="white")
    ax.set_title(f"Reconstrução 3D (Vista a {azimute:.0f}°)", color="white", fontsize=12)
    ax.tick_params(colors="white")
    fig.tight_layout()
    fig.savefig(caminho_saida, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
