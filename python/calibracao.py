"""Leitura da calibração KITTI e verificação da retificação estéreo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class CalibracaoKitti:
    s_02: np.ndarray
    k_02: np.ndarray
    d_02: np.ndarray
    r_02: np.ndarray
    t_02: np.ndarray
    s_rect_02: np.ndarray
    r_rect_02: np.ndarray
    p_rect_02: np.ndarray
    s_03: np.ndarray
    k_03: np.ndarray
    d_03: np.ndarray
    r_03: np.ndarray
    t_03: np.ndarray
    s_rect_03: np.ndarray
    r_rect_03: np.ndarray
    p_rect_03: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float

    def escalada(self, escala: float) -> "CalibracaoKitti":
        return CalibracaoKitti(
            s_02=self.s_02,
            k_02=self.k_02,
            d_02=self.d_02,
            r_02=self.r_02,
            t_02=self.t_02,
            s_rect_02=self.s_rect_02 * escala,
            r_rect_02=self.r_rect_02,
            p_rect_02=self.p_rect_02,
            s_03=self.s_03,
            k_03=self.k_03,
            d_03=self.d_03,
            r_03=self.r_03,
            t_03=self.t_03,
            s_rect_03=self.s_rect_03 * escala,
            r_rect_03=self.r_rect_03,
            p_rect_03=self.p_rect_03,
            fx=self.fx * escala,
            fy=self.fy * escala,
            cx=self.cx * escala,
            cy=self.cy * escala,
            baseline=self.baseline,
        )


def ler_calibracao_kitti(caminho_arquivo: str | Path) -> CalibracaoKitti:
    """Lê calib_cam_to_cam.txt e retorna parâmetros do par colorido (image_02 / image_03)."""
    caminho = Path(caminho_arquivo)
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo de calibração não encontrado: {caminho}")

    raw: dict[str, np.ndarray] = {}
    with caminho.open("r", encoding="utf-8") as f:
        for linha in f:
            if ":" not in linha:
                continue
            chave, val_str = linha.split(":", 1)
            chave = chave.strip()
            partes = val_str.strip().split()
            try:
                raw[chave] = np.array([float(x) for x in partes], dtype=np.float64)
            except ValueError:
                continue

    p_rect_02 = raw["P_rect_02"].reshape(3, 4)
    p_rect_03 = raw["P_rect_03"].reshape(3, 4)

    fx = float(p_rect_02[0, 0])
    fy = float(p_rect_02[1, 1])
    cx = float(p_rect_02[0, 2])
    cy = float(p_rect_02[1, 2])

    tx_02 = p_rect_02[0, 3] / fx
    tx_03 = p_rect_03[0, 3] / fx
    baseline = float(abs(tx_02 - tx_03))

    return CalibracaoKitti(
        s_02=raw["S_02"],
        k_02=raw["K_02"].reshape(3, 3),
        d_02=raw["D_02"],
        r_02=raw["R_02"].reshape(3, 3),
        t_02=raw["T_02"],
        s_rect_02=raw["S_rect_02"],
        r_rect_02=raw["R_rect_02"].reshape(3, 3),
        p_rect_02=p_rect_02,
        s_03=raw["S_03"],
        k_03=raw["K_03"].reshape(3, 3),
        d_03=raw["D_03"],
        r_03=raw["R_03"].reshape(3, 3),
        t_03=raw["T_03"],
        s_rect_03=raw["S_rect_03"],
        r_rect_03=raw["R_rect_03"].reshape(3, 3),
        p_rect_03=p_rect_03,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=baseline,
    )


def verificar_retificacao(
    img_esq: np.ndarray,
    img_dir: np.ndarray,
    calib: CalibracaoKitti,
    caminho_saida: str | Path | None = None,
) -> None:
    """Verifica dimensões retificadas e salva figura com linhas epipolares horizontais."""
    h_e, w_e = img_esq.shape[:2]
    h_d, w_d = img_dir.shape[:2]

    print("=== Verificação de Calibração e Retificação ===")
    print(f"Dimensão image_02 (esquerda): {w_e} x {h_e}")
    print(f"Dimensão image_03 (direita) : {w_d} x {h_d}")
    print(
        f"S_rect_02 em calib_cam_to_cam.txt: "
        f"{int(round(calib.s_rect_02[0]))} x {int(round(calib.s_rect_02[1]))}"
    )
    print(f"Distância focal retificada (fx = fy): {calib.fx:.4f} px")
    print(f"Ponto principal (cx, cy): ({calib.cx:.2f}, {calib.cy:.2f}) px")
    print(f"Baseline (image_02 <-> image_03): {calib.baseline:.4f} m ({calib.baseline * 100:.2f} cm)")

    if w_e == int(round(calib.s_rect_02[0])) and h_e == int(round(calib.s_rect_02[1])):
        print("Status: Par estéreo JÁ RETIFICADO (câmeras paralelas, linhas epipolares horizontais).\n")
    else:
        print("Aviso: Dimensões diferem de S_rect_02.\n")

    lado_a_lado = np.concatenate([img_esq, img_dir], axis=1)
    fig, ax = plt.subplots(figsize=(14, 4.2), dpi=150)
    ax.imshow(lado_a_lado)
    ax.axvline(w_e - 0.5, color="yellow", linewidth=1.5)
    for y in range(40, h_e - 15, 40):
        ax.axhline(y, color="cyan", linestyle="--", linewidth=0.9)
    ax.set_title(
        f"Par Estéreo Retificado (image_02 | image_03) — f = {calib.fx:.1f} px, B = {calib.baseline:.3f} m"
    )
    ax.axis("off")
    fig.tight_layout()
    if caminho_saida is not None:
        fig.savefig(caminho_saida, bbox_inches="tight")
    plt.close(fig)
