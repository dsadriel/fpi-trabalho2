"""Script principal em Python — INF01046 Trabalho Prático 2.

Executa:
  - Tarefa 1: Calibração/retificação, disparidade SSD (RGB), mapa de profundidade frontal
              em tons de cinza (mais profundo = mais claro) e vídeo 3D visto a 45 graus.
  - Tarefa 2: Detector de cantos de Harris em todos os quadros (pontos vermelhos em 4
              quadros sequenciais) e vetores de movimento (setas verdes em t=0, 1, 2).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.calibracao import ler_calibracao_kitti, verificar_retificacao
from src.estereo_3d import (
    calcular_disparidade_ssd,
    calcular_profundidade_e_mapa,
    renderizar_vista_3d_45graus,
    salvar_figura_3d_eixos,
    salvar_figura_3d_topdown,
)
from src.harris_movimento import desenhar_cantos_rgb, detectar_cantos_harris, rastrear_cantos


def carregar_rgb(caminho: Path, escala: float = 1.0) -> np.ndarray:
    img = Image.open(caminho).convert("RGB")
    if escala != 1.0:
        w, h = img.size
        img = img.resize((int(round(w * escala)), int(round(h * escala))), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


class GravadorFFmpeg:
    """Grava quadros RGB uint8 diretamente em MP4 (H.264) via pipe do ffmpeg."""

    def __init__(self, caminho_mp4: Path, largura: int, altura: int, fps: int = 10) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg não encontrado no PATH para gravar vídeos MP4.")
        self.caminho = caminho_mp4
        # H.264 (yuv420p) exige dimensões pares
        self.w = largura - (largura % 2)
        self.h = altura - (altura % 2)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.w}x{self.h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(caminho_mp4),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def escrever(self, quadro_rgb: np.ndarray) -> None:
        assert self.proc.stdin is not None
        recorte = np.ascontiguousarray(quadro_rgb[: self.h, : self.w, :3], dtype=np.uint8)
        self.proc.stdin.write(recorte.tobytes())

    def fechar(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait()


def executar_tarefa1(
    arqs_esq: list[Path],
    arqs_dir: list[Path],
    calib,
    dir_saida: Path,
    num_frames: int,
    escala: float,
    tam_janela: int,
    z_min: float = 3.0,
    z_max: float = 50.0,
    fps: int = 10,
) -> None:
    print("\n========================================================")
    print("TAREFA 1: Reconstrução 3D (45°) e Mapa de Profundidade")
    print("========================================================")

    calib_esc = calib.escalada(escala)
    d_max = max(16, int(round(128 * escala)))

    # 1. Estudo de parâmetros: janelas 3x3 vs 7x7 vs 11x11 no quadro 0
    print("Gerando comparação de janelas SSD (3x3, 7x7, 11x11) no quadro 0...")
    img_e0 = carregar_rgb(arqs_esq[0], escala)
    img_d0 = carregar_rgb(arqs_dir[0], escala)

    fig_comp, axes = plt.subplots(3, 1, figsize=(11, 7.5), dpi=150)
    for ax, wj in zip(axes, [3, 7, 11]):
        t0 = time.perf_counter()
        d_test, _ = calcular_disparidade_ssd(img_e0, img_d0, tam_janela=wj, d_max=d_max)
        _, mapa_test = calcular_profundidade_e_mapa(d_test, calib_esc.fx, calib_esc.baseline, z_min, z_max)
        dt = time.perf_counter() - t0
        ax.imshow(mapa_test, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"Mapa de Profundidade Frontal — Janela SSD {wj}x{wj} ({dt:.2f} s) | Mais claro = mais profundo"
        )
        ax.axis("off")
    fig_comp.tight_layout()
    fig_comp.savefig(dir_saida / "fig_comparacao_janelas_3_7_11.png", bbox_inches="tight")
    plt.close(fig_comp)

    # 2. Processamento da sequência completa + geração dos vídeos MP4
    h_esc, w_esc = img_e0.shape[:2]
    arq_prof_mp4 = dir_saida / "mapa_profundidade_frontal.mp4"
    arq_3d_mp4 = dir_saida / "reconstrucao_3d_45graus.mp4"

    usar_ffmpeg = shutil.which("ffmpeg") is not None
    grav_prof = GravadorFFmpeg(arq_prof_mp4, w_esc, h_esc, fps=fps) if usar_ffmpeg else None
    grav_3d = GravadorFFmpeg(arq_3d_mp4, 960, 540, fps=fps) if usar_ffmpeg else None

    t_inicio = time.perf_counter()
    n_proc = min(num_frames, len(arqs_esq))

    for i in range(n_proc):
        img_e = carregar_rgb(arqs_esq[i], escala)
        img_d = carregar_rgb(arqs_dir[i], escala)

        disp, _ = calcular_disparidade_ssd(img_e, img_d, tam_janela=tam_janela, d_max=d_max)
        prof_m, mapa_cinza = calcular_profundidade_e_mapa(
            disp, calib_esc.fx, calib_esc.baseline, z_min=z_min, z_max=z_max
        )
        quadro_3d = renderizar_vista_3d_45graus(
            img_e, prof_m, calib_esc, largura_out=960, altura_out=540, azimute_graus=45.0
        )

        if grav_prof is not None and grav_3d is not None:
            grav_prof.escrever(np.repeat(mapa_cinza[:, :, None], 3, axis=2))
            grav_3d.escrever(quadro_3d)

        # Salva figuras de referência do quadro 0
        if i == 0:
            fig_p, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.8), dpi=150)
            ax1.imshow(img_e)
            ax1.set_title("Vista Frontal Original (image_02 — Quadro 0)")
            ax1.axis("off")

            im = ax2.imshow(mapa_cinza, cmap="gray", vmin=0, vmax=255)
            ax2.set_title(
                f"Mapa de Profundidade em Tons de Cinza (Janela {tam_janela}x{tam_janela} | Mais profundo = mais claro)"
            )
            ax2.axis("off")
            cb = fig_p.colorbar(im, ax=ax2, fraction=0.025, pad=0.02)
            cb.set_ticks([0, 128, 255])
            cb.set_ticklabels([f"{z_min:.0f} m (perto)", f"{(z_min+z_max)/2:.0f} m", f"{z_max:.0f} m (longe)"])
            fig_p.tight_layout()
            fig_p.savefig(dir_saida / "fig_profundidade_frontal_q0.png", bbox_inches="tight")
            plt.close(fig_p)

            Image.fromarray(quadro_3d).save(dir_saida / "fig_reconstrucao_3d_45graus_q0.png")
            salvar_figura_3d_eixos(
                img_e, prof_m, calib_esc, dir_saida / "fig_reconstrucao_3d_45graus_eixos_q0.png"
            )
            salvar_figura_3d_topdown(
                img_e, prof_m, calib_esc, dir_saida / "fig_reconstrucao_3d_topdown_q0.png"
            )

        if (i + 1) % 25 == 0 or (i + 1) == n_proc:
            print(f"  [Tarefa 1] Quadro {i + 1}/{n_proc} concluído ({time.perf_counter() - t_inicio:.1f} s)")

    if grav_prof is not None and grav_3d is not None:
        grav_prof.fechar()
        grav_3d.fechar()
        print(f"Vídeos salvos em:\n  - {arq_prof_mp4}\n  - {arq_3d_mp4}")


def executar_tarefa2(
    arqs_esq: list[Path],
    dir_saida: Path,
    quadro_inicial: int = 0,
) -> None:
    print("\n========================================================")
    print("TAREFA 2: Detector de Cantos de Harris e Movimento")
    print("========================================================")

    n_total = len(arqs_esq)
    todos_cantos: list[np.ndarray] = []

    dir_p2a = dir_saida / "parte2a"
    dir_p2a_cantos = dir_p2a / "cantos"
    dir_p2b = dir_saida / "parte2b"
    dir_p2a_cantos.mkdir(parents=True, exist_ok=True)
    dir_p2b.mkdir(parents=True, exist_ok=True)

    t_inicio = time.perf_counter()
    for q in range(n_total):
        img = carregar_rgb(arqs_esq[q], escala=1.0)
        cantos, _ = detectar_cantos_harris(img)
        todos_cantos.append(cantos)

        # Salva quadro individual com pontos vermelhos em resultados/parte2a/cantos/
        img_cantos = desenhar_cantos_rgb(img, cantos, raio=3)
        Image.fromarray(img_cantos).save(dir_p2a_cantos / arqs_esq[q].name)

        if (q + 1) % 25 == 0 or (q + 1) == n_total:
            print(f"  [Harris] Quadro {q + 1}/{n_total} ({len(cantos)} cantos)")

    media_cantos = float(np.mean([len(c) for c in todos_cantos]))
    print(f"Harris em todos os {n_total} quadros concluído em {time.perf_counter() - t_inicio:.2f} s "
          f"(média: {media_cantos:.1f} cantos/quadro).")

    idx4 = [quadro_inicial + k for k in range(4)]
    imgs4 = [carregar_rgb(arqs_esq[q], escala=1.0) for q in idx4]

    # Parte 2a: 4 quadros sequenciais com cantos em pontos vermelhos
    fig_h4, axes = plt.subplots(2, 2, figsize=(14, 6.2), dpi=150)
    for k, ax in enumerate(axes.ravel()):
        q = idx4[k]
        c = todos_cantos[q]
        ax.imshow(imgs4[k])
        ax.plot(c[:, 0], c[:, 1], "r.", markersize=4.5)
        ax.set_title(f"Instante t = {k} (Quadro {q}) — {len(c)} cantos de Harris", fontsize=10)
        ax.axis("off")
    fig_h4.tight_layout()
    fig_h4.savefig(dir_p2a / "fig_harris_4_quadros.png", bbox_inches="tight")
    plt.close(fig_h4)

    # Parte 2b: Correspondências e vetores de movimento (setas verdes) em t = 0, 1, 2
    fig_mov, axes_m = plt.subplots(3, 1, figsize=(13, 8.8), dpi=150)
    print("\n--- Estatísticas de Movimento dos Cantos (t -> t+1) ---")

    for t in range(3):
        img_a = imgs4[t]
        img_b = imgs4[t + 1]
        c_a = todos_cantos[idx4[t]]
        c_b = todos_cantos[idx4[t + 1]]

        corresp = rastrear_cantos(img_a, c_a, img_b, c_b)
        mags = np.hypot(corresp.dx, corresp.dy)

        if mags.size > 0:
            print(
                f"t = {t} -> t = {t + 1} (Quadro {idx4[t]} -> {idx4[t + 1]}): "
                f"{mags.size} correspondências | desloc. médio = {mags.mean():.2f} px, "
                f"máx = {mags.max():.2f} px, ZNCC médio = {corresp.score.mean():.3f}"
            )
        else:
            print(f"t = {t} -> t = {t + 1}: nenhuma correspondência encontrada.")

        ax = axes_m[t]
        ax.imshow(img_a)
        ax.plot(corresp.x1, corresp.y1, "r.", markersize=3.5)
        ax.quiver(
            corresp.x1,
            corresp.y1,
            corresp.dx,
            corresp.dy,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#00ff44",
            width=0.0022,
            headwidth=4.0,
            headlength=4.5,
        )
        ax.set_title(
            f"Movimento dos cantos: t = {t} → t = {t + 1} "
            f"({len(corresp.dx)} correspondências | setas verdes = deslocamento real em px)",
            fontsize=10,
        )
        ax.axis("off")

        # Salva também figura individual
        fig_ind, ax_i = plt.subplots(figsize=(13, 4.2), dpi=150)
        ax_i.imshow(img_a)
        ax_i.plot(corresp.x1, corresp.y1, "r.", markersize=4.0)
        ax_i.quiver(
            corresp.x1,
            corresp.y1,
            corresp.dx,
            corresp.dy,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#00ff44",
            width=0.0024,
            headwidth=4.0,
            headlength=4.5,
        )
        ax_i.set_title(f"Vetores de Movimento dos Cantos — t = {t} → t = {t + 1} ({len(corresp.dx)} pares)")
        ax_i.axis("off")
        fig_ind.tight_layout()
        fig_ind.savefig(dir_p2b / f"fig_movimento_t{t}.png", bbox_inches="tight")
        plt.close(fig_ind)

    fig_mov.tight_layout()
    fig_mov.savefig(dir_p2b / "fig_movimento_cantos_t0_t1_t2.png", bbox_inches="tight")
    plt.close(fig_mov)


def main() -> None:
    parser = argparse.ArgumentParser(description="INF01046 Trabalho Prático 2 (Python)")
    parser.add_argument("--drive", type=str, default="2011_09_28_drive_0016", help="Nome da pasta do drive em data/")
    parser.add_argument("--frames", type=int, default=186, help="Número de quadros na Tarefa 1 (padrão: 186)")
    parser.add_argument("--escala", type=float, default=1.0, help="Escala das imagens na Tarefa 1 (padrão: 1.0)")
    parser.add_argument("--janela", type=int, default=7, help="Tamanho da janela SSD (ímpar, padrão: 7)")
    parser.add_argument("--quadro-inicial", type=int, default=150, help="Quadro inicial t=0 da Tarefa 2 (padrão: 150)")
    parser.add_argument("--apenas-t1", action="store_true", help="Executa somente a Tarefa 1")
    parser.add_argument("--apenas-t2", action="store_true", help="Executa somente a Tarefa 2")
    args = parser.parse_args()

    raiz = Path(__file__).resolve().parent
    dir_dados = raiz / "data"
    dir_drive = dir_dados / args.drive
    arqs_esq = sorted((dir_drive / "image_02" / "data").glob("*.png"))
    arqs_dir = sorted((dir_drive / "image_03" / "data").glob("*.png"))
    dir_saida = raiz / "resultados"
    dir_p1 = dir_saida / "parte1"
    dir_p1.mkdir(parents=True, exist_ok=True)

    if not arqs_esq or not arqs_dir:
        raise FileNotFoundError(f"Imagens PNG não encontradas em {dir_drive}/image_02 e image_03.")

    arq_calib = dir_drive / "calib_cam_to_cam.txt"
    if not arq_calib.is_file():
        arq_calib = dir_dados / "calib_cam_to_cam.txt"
    calib = ler_calibracao_kitti(arq_calib)
    verificar_retificacao(
        carregar_rgb(arqs_esq[0]),
        carregar_rgb(arqs_dir[0]),
        calib,
        caminho_saida=dir_p1 / "fig_retificacao_epipolar.png",
    )

    rodar_t1 = not args.apenas_t2
    rodar_t2 = not args.apenas_t1

    if rodar_t1:
        executar_tarefa1(
            arqs_esq,
            arqs_dir,
            calib,
            dir_p1,
            num_frames=args.frames,
            escala=args.escala,
            tam_janela=args.janela,
        )

    if rodar_t2:
        executar_tarefa2(arqs_esq, dir_saida, quadro_inicial=args.quadro_inicial)

    print(f"\n=== Execução concluída! Resultados salvos em: {dir_saida} ===")


if __name__ == "__main__":
    main()
