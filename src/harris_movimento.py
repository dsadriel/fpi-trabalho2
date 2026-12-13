"""Tarefa 2: Detector de cantos de Harris (OpenCV) e rastreamento de movimento entre quadros."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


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
    sigma_pre: float = 1.0,
    sigma_janela: float = 2.0,
    limiar_r: float = 0.02 * 0.8,
    tam_nms: int = 15,
    margem: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Detecta cantos pela metodologia de Harris (pré-suavização -> Sobel -> M -> R -> NMS).

    Retorna:
        cantos_xy: array [N, 2] com coordenadas (x, y) ordenadas por força decrescente.
        resposta_r: mapa completo da resposta R de Harris.
    """
    if img_rgb.ndim == 3:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_rgb

    # Pré-suavização Gaussiana (5x5, sigma=1.0) antes das derivadas
    suave = cv2.GaussianBlur(gray, (5, 5), sigmaX=sigma_pre)
    f = suave.astype(np.float32) / 255.0

    # Derivadas espaciais via operador de Sobel (3x3)
    ix = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)

    ixx, iyy, ixy = ix * ix, iy * iy, ix * iy

    # Suavização Gaussiana do tensor de estrutura (sigma=2)
    sxx = cv2.GaussianBlur(ixx, (0, 0), sigma_janela)
    syy = cv2.GaussianBlur(iyy, (0, 0), sigma_janela)
    sxy = cv2.GaussianBlur(ixy, (0, 0), sigma_janela)

    # Resposta de Harris: R = det(M) - k * trace(M)^2
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    resposta_r = det - k * (trace**2)

    if margem > 0:
        resposta_r[:margem, :] = 0.0
        resposta_r[-margem:, :] = 0.0
        resposta_r[:, :margem] = 0.0
        resposta_r[:, -margem:] = 0.0

    # Supressão de não-máximos (janela 15x15) + limiar em R
    peak = resposta_r == cv2.dilate(resposta_r, np.ones((tam_nms, tam_nms), dtype=np.uint8))
    corners_rc = np.argwhere(peak & (resposta_r > limiar_r))

    if corners_rc.size == 0:
        return np.zeros((0, 2), dtype=np.float64), resposta_r

    ys = corners_rc[:, 0]
    xs = corners_rc[:, 1]
    vals = resposta_r[ys, xs]
    ordem = np.argsort(-vals)

    cantos_xy = np.stack([xs[ordem], ys[ordem]], axis=1).astype(np.float64)
    return cantos_xy, resposta_r


def desenhar_cantos_rgb(
    img_rgb: np.ndarray, cantos_xy: np.ndarray, raio: int = 3
) -> np.ndarray:
    """Desenha círculos vermelhos nos cantos detectados sobre uma cópia da imagem RGB."""
    out = img_rgb.copy()
    for x, y in cantos_xy:
        cv2.circle(out, (int(round(x)), int(round(y))), raio, (255, 0, 0), -1)
    return out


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
