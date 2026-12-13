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
    d_max: int = 128,
    tam_mediana: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula disparidade por casamento de blocos (SSD nos 3 canais RGB) + filtro de mediana."""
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

    # Menor custo SSD por pixel
    disp = np.argmin(cost_vol, axis=2).astype(np.float32)

    # Filtro de mediana para suavidade espacial e remoção de ruído preservando bordas
    disp_final = median_filter(disp, size=tam_mediana, mode="nearest")
    mascara_valida = disp_final > 0
    return disp_final, mascara_valida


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
    elevacao_graus: float = 9.0,
    z_min: float = 3.0,
    z_max: float = 28.0,
) -> np.ndarray:
    """Projeta a nuvem 3D colorida para uma câmera virtual a 45 graus (com Z-buffer).

    Retorna uma imagem RGB uint8 (altura_out x largura_out x 3) rápida e nítida para vídeo.
    """
    h, w = img_cor.shape[:2]
    margem_esq = min(128, w // 4)
    uu, vv = np.meshgrid(
        np.arange(margem_esq, w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    z = profundidade_m[:, margem_esq:].astype(np.float32)
    img_rec = img_cor[:, margem_esq:]

    # Coordenadas 3D da câmera original: X direita, Y baixo, Z frente (metros)
    x = (uu - calib.cx) * z / calib.fx
    y = (vv - calib.cy) * z / calib.fy

    # Filtra pontos válidos focando na região principal da cena (3 m a 28 m)
    val = np.isfinite(z) & (z >= z_min) & (z <= z_max) & (y >= -6.0) & (y <= 2.5)
    pts = np.stack([x[val], y[val], z[val]], axis=1)  # [N, 3]
    cores = img_rec[val]  # [N, 3] uint8

    # Ponto alvo (~12m à frente) e câmera virtual a 45° próxima da altura do olho
    alvo = np.array([0.0, -0.3, 12.0], dtype=np.float32)
    dist_cam = 14.5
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
    elevacao: float = 10.0,
    z_min: float = 3.0,
    z_max: float = 28.0,
) -> None:
    """Salva figura 3D com eixos métricos (matplotlib) vista a 45° para o relatório."""
    h, w = img_cor.shape[:2]
    margem_esq = min(128, w // 4)
    uu, vv = np.meshgrid(
        np.arange(margem_esq, w, passo, dtype=np.float32),
        np.arange(0, h, passo, dtype=np.float32),
    )
    z = profundidade_m[::passo, margem_esq::passo].astype(np.float32)
    cores = img_cor[::passo, margem_esq::passo].astype(np.float32) / 255.0

    x_cam = (uu - calib.cx) * z / calib.fx
    y_cam = (vv - calib.cy) * z / calib.fy
    altura = -y_cam

    val = (
        np.isfinite(z)
        & (z >= z_min)
        & (z <= z_max)
        & (x_cam >= -8.0)
        & (x_cam <= 10.0)
        & (altura >= -2.0)
        & (altura <= 5.0)
    )

    fig = plt.figure(figsize=(10, 6), dpi=150, facecolor="#141418")
    ax = fig.add_subplot(111, projection="3d", facecolor="#1e1e24")
    ax.scatter(
        x_cam[val],
        z[val],
        altura[val],
        c=cores[val],
        s=4.5,
        marker=".",
        depthshade=False,
    )
    ax.set_xlim(-8, 10)
    ax.set_ylim(z_min, z_max)
    ax.set_zlim(-2.0, 5.0)
    ax.view_init(elev=elevacao, azim=-90 + azimute)
    ax.set_xlabel("X lateral (m)", color="white")
    ax.set_ylabel("Profundidade Z (m)", color="white")
    ax.set_zlabel("Altura (m)", color="white")
    ax.set_title(f"Reconstrução 3D (Vista a {azimute:.0f}°)", color="white", fontsize=12)
    ax.tick_params(colors="white")
    fig.tight_layout()
    fig.savefig(caminho_saida, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def salvar_figura_3d_topdown(
    img_cor: np.ndarray,
    profundidade_m: np.ndarray,
    calib: CalibracaoKitti,
    caminho_saida: str | Path,
    z_min: float = 3.0,
    z_max: float = 28.0,
) -> None:
    """Salva vista superior (top-down) no plano (X, Z) com a câmera na origem (0, 0)."""
    h, w = img_cor.shape[:2]
    margem_esq = min(128, w // 4)
    uu, vv = np.meshgrid(
        np.arange(margem_esq, w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    z = profundidade_m[:, margem_esq:].astype(np.float32)
    cores = img_cor[:, margem_esq:].astype(np.float32) / 255.0

    x = (uu - calib.cx) * z / calib.fx
    y = (vv - calib.cy) * z / calib.fy
    altura = -y

    val = (
        np.isfinite(z)
        & (z >= z_min)
        & (z <= z_max)
        & (x >= -10.0)
        & (x <= 12.0)
        & (altura >= -2.0)
        & (altura <= 5.0)
    )
    xs, zs, alts, cs = x[val], z[val], altura[val], cores[val]

    ordem = np.argsort(alts)
    xs, zs, cs = xs[ordem], zs[ordem], cs[ordem]

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150, facecolor="#141418")
    ax.set_facecolor("#1e1e24")
    ax.scatter(xs, zs, c=cs, s=1.5, marker=".")
    ax.plot(0, 0, "^", color="yellow", markersize=10, label="Câmera (0, 0)")
    ax.set_xlim(-10, 12)
    ax.set_ylim(0, z_max)
    ax.set_aspect("equal")
    ax.grid(True, color="#444450", linestyle="--", linewidth=0.6)
    ax.set_xlabel("X lateral (m)", color="white")
    ax.set_ylabel("Profundidade Z (m)", color="white")
    ax.set_title("Vista Superior (Top-Down) da Reconstrução 3D — Quadro 0", color="white", fontsize=12)
    ax.tick_params(colors="white")
    leg = ax.legend(loc="lower right", facecolor="#2a2a32", edgecolor="white")
    for t in leg.get_texts():
        t.set_color("white")
    fig.tight_layout()
    fig.savefig(caminho_saida, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
