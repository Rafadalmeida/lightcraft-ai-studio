"""
Pré-visualização Darkroom em tempo real (Antes / Depois, Zebras de Impressão,
Soft-Proofing de Papel e Histograma RGB + Luminância) para o LightCraft AI Studio.

Utiliza exatamente o mesmo motor colorimétrico Oklab + Fast Guided Filter de
`raw_color_engine.py`, garantindo paridade visual 1:1 com a exportação final de 16 bits.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from print_mastering import simular_softproof_papel
from raw_color_engine import aplicar_ajustes_oklab_srgb, aplicar_geometria_pil


def simular_ajustes_rgb(
    img_rgb: Image.Image,
    ajustes: dict[str, float] | None,
    papel: str = "",
    zebras: bool = False,
    icc_prova_path: str = "",
) -> Image.Image:
    """
    Aplica o pipeline Oklab + Fast Guided Filter sobre a miniatura calibrada,
    com suporte opcional a Soft-Proofing de papel e Zebras de clipping de impressão.
    """
    tratada = aplicar_ajustes_oklab_srgb(img_rgb, ajustes)

    if papel and papel not in ("", "none", "off"):
        tratada = simular_softproof_papel(tratada, papel=papel, icc_prova_path=icc_prova_path)

    if zebras:
        arr = np.asarray(tratada, dtype=np.uint8).copy()
        max_ch = np.max(arr, axis=-1)
        luma = (
            0.2126 * arr[..., 0].astype(np.float32)
            + 0.7152 * arr[..., 1].astype(np.float32)
            + 0.0722 * arr[..., 2].astype(np.float32)
        )
        # Vermelho coral: branco do papel queimado (>= 253) sem depósito de tinta
        hi_clip = max_ch >= 253
        # Azul elétrico: sombra totalmente empastada no papel (< RGB 4)
        lo_clip = luma < 4.0
        arr[hi_clip] = np.array([255, 59, 48], dtype=np.uint8)
        arr[lo_clip] = np.array([46, 144, 250], dtype=np.uint8)
        tratada = Image.fromarray(arr, mode="RGB")

    return tratada


def gerar_preview_bytes(
    thumb_path: Path,
    ajustes: dict | None,
    max_lado: int = 1080,
    papel: str = "",
    zebras: bool = False,
    icc_prova_path: str = "",
    apenas_geometria_base: bool = False,
) -> bytes:
    """Lê a miniatura base calibrada, aplica Geometria + Oklab/Soft-Proof/Zebras e devolve bytes JPEG."""
    with Image.open(thumb_path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_lado:
            im.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
        if apenas_geometria_base:
            tratada = aplicar_geometria_pil(im, ajustes)
        else:
            tratada = simular_ajustes_rgb(
                im,
                ajustes,
                papel=papel,
                zebras=zebras,
                icc_prova_path=icc_prova_path,
            )
    buf = io.BytesIO()
    tratada.save(buf, format="JPEG", quality=92, subsampling=0)
    return buf.getvalue()


def calcular_histograma_preview(
    thumb_path: Path,
    ajustes: dict[str, float] | None,
    bins: int = 64,
) -> dict:
    """
    Calcula rapidamente o histograma RGB + Luminância (64 colunas normalizadas 0..100)
    e percentagens de risco de clipping para impressão fotográfica.
    """
    with Image.open(thumb_path) as im:
        im = im.convert("RGB")
        if max(im.size) > 360:
            im.thumbnail((360, 360), Image.Resampling.BILINEAR)
        tratada = aplicar_ajustes_oklab_srgb(im, ajustes)

    arr = np.asarray(tratada, dtype=np.float32) * np.float32(1.0 / 255.0)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]

    hr, _ = np.histogram(arr[..., 0], bins=bins, range=(0.0, 1.0))
    hg, _ = np.histogram(arr[..., 1], bins=bins, range=(0.0, 1.0))
    hb, _ = np.histogram(arr[..., 2], bins=bins, range=(0.0, 1.0))
    hl, _ = np.histogram(luma, bins=bins, range=(0.0, 1.0))

    # Ignora os 2 extremos puros na escala vertical para que picos de fundo não esmaguem a curva
    pico = float(max(1, np.max(hl[1:-1]), np.max(hr[1:-1]), np.max(hg[1:-1]), np.max(hb[1:-1])))

    def _norm(h_arr: np.ndarray) -> list[int]:
        return [int(min(100, round(float(x) / pico * 100.0))) for x in h_arr]

    max_ch = np.max(arr, axis=-1)
    clip_brancos = round(float(np.mean(max_ch >= (253.0 / 255.0)) * 100.0), 2)
    clip_pretos = round(float(np.mean(luma < (4.0 / 255.0)) * 100.0), 2)
    luma_med = round(float(np.median(luma) * 100.0), 1)

    return {
        "r": _norm(hr),
        "g": _norm(hg),
        "b": _norm(hb),
        "luma": _norm(hl),
        "clip_brancos_pct": clip_brancos,
        "clip_pretos_pct": clip_pretos,
        "luma_mediana_pct": luma_med,
    }
