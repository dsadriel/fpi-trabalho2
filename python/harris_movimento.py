"""Tarefa 2: Detector de cantos de Harris e rastreamento de movimento entre quadros."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import convolve, gaussian_filter, maximum_filter


@dataclass
class CorrespondenciaCantos:
    x1: np.ndarray
    y1: np.ndarray
    x2: np.ndarray
    y2: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    score: np.ndarray
    idx1: np.ndarray
    idx2: np.ndarray


def detectar_cantos_harris(
    img_rgb: np.ndarray,
    k: float = 0.04,
    sigma: float = 1.5,
    limiar_rel: float = 0.008,
    raio_nms: int = 6,
    max_cantos: int = 250,
    margem: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Detecta cantos pela metodologia de Harris (Sobel -> M -> Gaussiana -> R -> NMS).

    Retorna:
        cantos_xy: array [N, 2] com coordenadas (x, y) ordenadas por força decrescente.
        resposta_r: mapa completo da resposta R de Harris.
    """
    if img_rgb.ndim == 3:
        cinza = (
            0.2989 * img_rgb[:, :, 0].astype(np.float64)
            + 0.5870 * img_rgb[:, :, 1].astype(np.float64)
            + 0.1140 * img_rgb[:, :, 2].astype(np.float64)
        )
    else:
        cinza = img_rgb.astype(np.float64)

    if cinza.max() > 1.0:
        cinza /= 255.0

    # Derivadas espaciais via operador de Sobel
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0
    sobel_y = sobel_x.T
    ix = convolve(cinza, sobel_x, mode="nearest")
    iy = convolve(cinza, sobel_y, mode="nearest")

    # Tensor de estrutura suavizado por janela Gaussiana
    sx2 = gaussian_filter(ix * ix, sigma=sigma, mode="nearest")
    sy2 = gaussian_filter(iy * iy, sigma=sigma, mode="nearest")
    sxy = gaussian_filter(ix * iy, sigma=sigma, mode="nearest")

    # Resposta de Harris: R = det(M) - k * trace(M)^2
    det_m = sx2 * sy2 - sxy * sxy
    tr_m = sx2 + sy2
    resposta_r = det_m - k * (tr_m * tr_m)

    # Zera bordas
    resposta_r[:margem, :] = 0.0
    resposta_r[-margem:, :] = 0.0
    resposta_r[:, :margem] = 0.0
    resposta_r[:, -margem:] = 0.0

    r_max = float(resposta_r.max())
    if r_max <= 0.0:
        return np.zeros((0, 2), dtype=np.float64), resposta_r

    limiar = limiar_rel * r_max
    max_local = maximum_filter(resposta_r, size=2 * raio_nms + 1, mode="constant", cval=0.0)
    mascara = (resposta_r == max_local) & (resposta_r > limiar)

    ys, xs = np.nonzero(mascara)
    vals = resposta_r[ys, xs]
    ordem = np.argsort(-vals)[:max_cantos]

    cantos_xy = np.stack([xs[ordem], ys[ordem]], axis=1).astype(np.float64)
    return cantos_xy, resposta_r


def rastrear_cantos(
    img1: np.ndarray,
    cantos1: np.ndarray,
    img2: np.ndarray,
    cantos2: np.ndarray,
    raio_patch: int = 7,
    raio_busca: float = 55.0,
    limiar_zncc: float = 0.78,
) -> CorrespondenciaCantos:
    """Encontra correspondências 1-para-1 entre cantos de t e t+1 via ZNCC em patches RGB."""
    i1 = img1.astype(np.float64) / 255.0
    i2 = img2.astype(np.float64) / 255.0

    desc1, val1 = _extrair_patches_zncc(i1, cantos1, raio_patch)
    desc2, val2 = _extrair_patches_zncc(i2, cantos2, raio_patch)

    n1, n2 = len(cantos1), len(cantos2)
    if n1 == 0 or n2 == 0:
        vazio = np.zeros(0, dtype=np.float64)
        vazio_i = np.zeros(0, dtype=np.int32)
        return CorrespondenciaCantos(vazio, vazio, vazio, vazio, vazio, vazio, vazio, vazio_i, vazio_i)

    # Matriz de similaridade ZNCC [N1 x N2]
    sim = desc1 @ desc2.T

    # Restrição de raio máximo de deslocamento
    dx_mat = cantos2[None, :, 0] - cantos1[:, None, 0]
    dy_mat = cantos2[None, :, 1] - cantos1[:, None, 1]
    dist = np.hypot(dx_mat, dy_mat)

    invalido = (dist > raio_busca) | (~val1[:, None]) | (~val2[None, :])
    sim[invalido] = -np.inf

    # Verificação mútua (cross-check 1-para-1)
    melhor_j = np.argmax(sim, axis=1)
    melhor_score = sim[np.arange(n1), melhor_j]
    melhor_i = np.argmax(sim, axis=0)

    idx1_list: list[int] = []
    idx2_list: list[int] = []
    score_list: list[float] = []

    for i in range(n1):
        j = int(melhor_j[i])
        sc = float(melhor_score[i])
        if np.isfinite(sc) and sc >= limiar_zncc and int(melhor_i[j]) == i:
            idx1_list.append(i)
            idx2_list.append(j)
            score_list.append(sc)

    idx1 = np.array(idx1_list, dtype=np.int32)
    idx2 = np.array(idx2_list, dtype=np.int32)
    score = np.array(score_list, dtype=np.float64)

    x1 = cantos1[idx1, 0]
    y1 = cantos1[idx1, 1]
    x2 = cantos2[idx2, 0]
    y2 = cantos2[idx2, 1]

    return CorrespondenciaCantos(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        dx=x2 - x1,
        dy=y2 - y1,
        score=score,
        idx1=idx1,
        idx2=idx2,
    )


def _extrair_patches_zncc(
    img: np.ndarray, cantos: np.ndarray, r: int
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    tam = 2 * r + 1
    n = len(cantos)
    desc = np.zeros((n, tam * tam * c), dtype=np.float64)
    valido = np.zeros(n, dtype=bool)

    for i in range(n):
        x = int(round(cantos[i, 0]))
        y = int(round(cantos[i, 1]))
        if x - r < 0 or x + r >= w or y - r < 0 or y + r >= h:
            continue
        patch = img[y - r : y + r + 1, x - r : x + r + 1].ravel()
        v = patch - patch.mean()
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            desc[i] = v / nrm
            valido[i] = True

    return desc, valido
