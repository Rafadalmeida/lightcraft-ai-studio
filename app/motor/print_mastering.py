"""
Motor Mastering de Pré-Impressão Fotográfica (300 DPI · Chroma 4:4:4 · ICC · TIFF 16-bit).

Inclui:
1. Redução de ruído cromático em Oklab guiada automaticamente pelo ISO real do EXIF
   + supressão de franjas púrpura/verde de aberração cromática (Defringe).
2. Nitidez física de impressão calibrada pelo sensor (Nikon Z50 20.9 MP vs. Sony A7 IV 33 MP),
   superfície do papel (Lustre, Brilho, Mate Fine-Art) e dimensão de impressão (cm),
   aplicada exclusivamente na luminância com proteção anti-halo.
3. Inspetor pré-impressão de resolução efetiva (PPI real e aviso de corte de proporção).
4. Simulação Soft-Proofing ICC (ImageCms + Black Point Compensation) e simulação de Dmax de papel.
5. Exportação atómica (.tmp -> ficheiro final):
   - JPEG Mastering: Qualidade 92-100, Chroma 4:4:4 (subsampling=0), 300 DPI, Dithering TPDF 16->8 bits, ICC e EXIF.
   - TIFF 16-bit Sem Perdas: Baseline TIFF 6.0 RGB 16 bits/canal (uint16), 300 DPI e perfil ICC embebido.
6. Recorte Lupa 1:1 (100%) em tempo real a partir do RAW 16-bit para inspeção ao píxel na interface.
"""

from __future__ import annotations

import io
import os
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageCms

from exif_raw import RawMetadata
from raw_color_engine import (
    M_SRGB_TO_ADOBE,
    aplicar_ajustes_oklab_linear,
    aplicar_geometria_float,
    calcular_dimensoes_pos_geometria,
    carregar_imagem_linear_calibrada,
    linear_srgb_to_oklab,
    linear_to_adobe_rgb,
    linear_to_srgb,
    oklab_to_linear_srgb,
)

PAPEL_IMPRESSAO = {
    "lustre": {
        "nome": "Papel Lustre / Satin / Pearl (Laboratório - Recomendado)",
        "amount": 0.46,
        "threshold": 0.0028,
        "dmax_lift": 0.015,
        "white_dim": 0.992,
    },
    "brilho": {
        "nome": "Papel Brilho / Glossy (Máximo Contraste)",
        "amount": 0.36,
        "threshold": 0.0030,
        "dmax_lift": 0.007,
        "white_dim": 0.996,
    },
    "mate": {
        "nome": "Papel Mate / Algodão Fine-Art",
        "amount": 0.70,
        "threshold": 0.0034,
        "dmax_lift": 0.030,
        "white_dim": 0.982,
    },
    "otica": {
        "nome": "Ótica Pura (Sem Compensação de Papel)",
        "amount": 0.22,
        "threshold": 0.0030,
        "dmax_lift": 0.0,
        "white_dim": 1.0,
    },
    "off": {
        "nome": "Desligada (Sem Nitidez de Saída)",
        "amount": 0.0,
        "threshold": 0.0,
        "dmax_lift": 0.0,
        "white_dim": 1.0,
    },
}

TAMANHOS_IMPRESSAO = {
    "auto_300": (0.0, 0.0, "Nativo 300 DPI (3:2)"),
    "10x15": (10.0, 15.0, "10×15 cm (3:2)"),
    "15x20": (15.0, 20.0, "15×20 cm (4:3)"),
    "20x30": (20.0, 30.0, "20×30 cm / A4 (~3:2)"),
    "30x45": (30.0, 45.0, "30×45 cm / A3+ (3:2)"),
    "40x60": (40.0, 60.0, "40×60 cm (3:2)"),
    "50x75": (50.0, 75.0, "50×75 cm (3:2)"),
}


# ==============================================================================
# INSPETOR DE PPI REAL E PROPORÇÃO DE PAPEL
# ==============================================================================

def calcular_ppi_impressao(largura: int, altura: int, tamanho_id: str = "20x30") -> dict:
    """Calcula os PPI reais da fotografia para o tamanho físico selecionado e avisa sobre recortes."""
    if largura <= 0 or altura <= 0:
        return {"ppi": 300, "qualidade": "N/D", "classe": "m", "aviso_corte": "", "dim_cm": ""}

    curto_cm, longo_cm, label = TAMANHOS_IMPRESSAO.get(tamanho_id, TAMANHOS_IMPRESSAO["20x30"])
    px_curto, px_longo = min(largura, altura), max(largura, altura)

    if curto_cm <= 0 or longo_cm <= 0:
        w_cm = round((px_longo / 300.0) * 2.54, 1)
        h_cm = round((px_curto / 300.0) * 2.54, 1)
        return {
            "ppi": 300,
            "qualidade": f"300 PPI até {h_cm}×{w_cm} cm",
            "classe": "ok",
            "aviso_corte": "",
            "dim_cm": f"{h_cm}×{w_cm} cm @ 300 DPI",
        }

    ppi_curto = px_curto / (curto_cm / 2.54)
    ppi_longo = px_longo / (longo_cm / 2.54)
    ppi = int(round(min(ppi_curto, ppi_longo)))

    if ppi >= 290:
        qual, cls = "Excelente (Qualidade Museu/Álbum)", "ok"
    elif ppi >= 230:
        qual, cls = "Muito Boa (Nitidez Total)", "ok"
    elif ppi >= 180:
        qual, cls = "Boa (Adequada à distância normal)", "sky"
    else:
        qual, cls = "Baixa para este tamanho", "err"

    ratio_foto = px_longo / max(1, px_curto)
    ratio_papel = longo_cm / curto_cm
    diff_pct = abs(ratio_foto - ratio_papel) / ratio_foto * 100.0
    aviso = ""
    if diff_pct > 4.0:
        aviso = f"Atenção: Papel {longo_cm:.0f}:{curto_cm:.0f} difere do sensor 3:2 (~{diff_pct:.0f}% de margem/corte no laboratório)."

    return {
        "ppi": ppi,
        "qualidade": qual,
        "classe": cls,
        "aviso_corte": aviso,
        "dim_cm": label,
    }


# ==============================================================================
# LIMPEZA DE RUÍDO CROMÁTICO POR ISO E REMOÇÃO DE FRANJAS (CA DEFRINGE)
# ==============================================================================

def _gaussian5_2d(ch: np.ndarray) -> np.ndarray:
    """Filtro Gaussiano separável 5x5 [1, 4, 6, 4, 1]/16 em float32."""
    p = np.pad(ch, 2, mode="reflect")
    h = (
        p[:, 0:-4]
        + np.float32(4.0) * p[:, 1:-3]
        + np.float32(6.0) * p[:, 2:-2]
        + np.float32(4.0) * p[:, 3:-1]
        + p[:, 4:]
    ) * np.float32(0.0625)
    v = (
        h[0:-4, :]
        + np.float32(4.0) * h[1:-3, :]
        + np.float32(6.0) * h[2:-2, :]
        + np.float32(4.0) * h[3:-1, :]
        + h[4:, :]
    ) * np.float32(0.0625)
    return v.astype(np.float32, copy=False)


def limpar_ruido_iso_e_franjas(
    lin_srgb: np.ndarray,
    iso: int = 100,
    defringe: bool = True,
    wide_gamut: bool = False,
) -> np.ndarray:
    """
    Remove ruído cromático de alto ISO nos canais (a, b) de Oklab preservando 100% do
    grão natural de luminância e das bordas, e atenua franjas púrpura/verde de lentes.
    """
    need_chroma_nr = iso >= 400
    if not need_chroma_nr and not defringe:
        return lin_srgb

    lab = linear_srgb_to_oklab(lin_srgb)
    L = lab[..., 0]
    ca = lab[..., 1]
    cb = lab[..., 2]

    L_blur = _gaussian5_2d(L)
    edge_grad = np.abs(L - L_blur)

    # 1. Supressão de franjas de Aberração Cromática (púrpura/magenta ou verde em arestas abruptas)
    if defringe:
        ca_blur = _gaussian5_2d(ca)
        cb_blur = _gaussian5_2d(cb)
        # Franja púrpura típica: aresta forte de luminância + pico abrupto de +a (magenta) e -b (azul)
        purple_spike = np.maximum(np.float32(0.0), (ca - ca_blur) - np.float32(0.018)) * np.maximum(
            np.float32(0.0), (cb_blur - cb) - np.float32(0.015)
        )
        green_spike = np.maximum(np.float32(0.0), (ca_blur - ca) - np.float32(0.018)) * np.maximum(
            np.float32(0.0), (cb - cb_blur) - np.float32(0.015)
        )
        fringe_mask = np.clip((edge_grad - np.float32(0.045)) * np.float32(14.0), 0.0, 1.0) * np.clip(
            (purple_spike + green_spike) * np.float32(900.0), 0.0, 0.85
        )
        if np.any(fringe_mask > 0.01):
            ca = ca * (np.float32(1.0) - fringe_mask) + ca_blur * fringe_mask
            cb = cb * (np.float32(1.0) - fringe_mask) + cb_blur * fringe_mask
    else:
        ca_blur = None
        cb_blur = None

    # 2. Redução de ruído cromático guiada pelo ISO real (protegida por arestas de luminância)
    if need_chroma_nr:
        # Escala progressiva: ISO 400 -> 0.18, ISO 1600 -> 0.50, ISO 6400+ -> 0.78
        strength = float(np.clip(np.log2(max(iso, 320) / 320.0) * 0.22, 0.12, 0.80))
        passes = 2 if iso >= 2000 else 1
        edge_keep = np.clip(edge_grad * np.float32(18.0), 0.0, 1.0)
        blend_w = np.float32(strength) * (np.float32(1.0) - edge_keep)

        for p_idx in range(passes):
            b_a = ca_blur if (p_idx == 0 and ca_blur is not None) else _gaussian5_2d(ca)
            b_b = cb_blur if (p_idx == 0 and cb_blur is not None) else _gaussian5_2d(cb)
            ca = ca + blend_w * (b_a - ca)
            cb = cb + blend_w * (b_b - cb)

    lab[..., 1] = ca
    lab[..., 2] = cb
    out = oklab_to_linear_srgb(lab)
    lo_bound = -0.25 if wide_gamut else 0.0
    return np.clip(out, lo_bound, 1.0).astype(np.float32, copy=False)


# ==============================================================================
# NITIDEZ FÍSICA DE IMPRESSÃO (SENSOR x PAPEL x DIMENSÃO)
# ==============================================================================

def aplicar_nitidez_fisica_impressao(
    encoded_rgb: np.ndarray,
    papel: str = "lustre",
    perfil_camara: str = "AUTO",
    tamanho_id: str = "20x30",
) -> np.ndarray:
    """
    Nitidez de impressão apenas no canal de luminância com limiar suave anti-grão
    e proteção anti-halo nas altas-luzes e sombras profundas.
    """
    cfg = PAPEL_IMPRESSAO.get(papel, PAPEL_IMPRESSAO["lustre"])
    base_amt = float(cfg["amount"])
    if base_amt <= 1e-4:
        return encoded_rgb

    # A Sony A7 IV (33 MP com filtro ótico AA) beneficia de +12% de micro-nitidez face à Z50 (20.9 MP)
    sensor_mult = 1.12 if perfil_camara == "SONY_A7IV" else 1.00
    size_mult = 1.12 if tamanho_id in ("30x45", "40x60", "50x75") else 1.00
    amount = np.float32(base_amt * sensor_mult * size_mult)
    threshold = np.float32(cfg["threshold"])

    lum = (
        np.float32(0.299) * encoded_rgb[..., 0]
        + np.float32(0.587) * encoded_rgb[..., 1]
        + np.float32(0.114) * encoded_rgb[..., 2]
    )
    blur = _gaussian5_2d(lum)
    detail = lum - blur
    gated = np.sign(detail) * np.maximum(np.float32(0.0), np.abs(detail) - threshold)

    # Proteção rigorosa anti-halo junto ao branco do papel (>92%) e preto profundo (<5%)
    halo_guard = np.clip(lum * np.float32(20.0), 0.0, 1.0) * np.clip(
        (np.float32(1.0) - lum) * np.float32(12.5), 0.0, 1.0
    )
    delta = (amount * gated * halo_guard).astype(np.float32, copy=False)[..., np.newaxis]

    encoded_rgb += delta
    np.clip(encoded_rgb, 0.0, 1.0, out=encoded_rgb)
    return encoded_rgb


# ==============================================================================
# PERFIS ICC, SOFT-PROOFING E ESCRITA TIFF 16-BIT / JPEG 4:4:4 300 DPI
# ==============================================================================

def obter_bytes_icc(color_space: str = "sRGB", custom_icc_path: str = "") -> bytes | None:
    """Devolve o perfil ICC binário a incorporar no ficheiro final."""
    if custom_icc_path and Path(custom_icc_path).is_file():
        try:
            return Path(custom_icc_path).read_bytes()
        except Exception:
            pass

    if color_space == "AdobeRGB":
        win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "spool" / "drivers" / "color"
        for nome in ("AdobeRGB1998.icc", "ClayRGB1998.icc", "AdobeRGB.icc"):
            cand = win_dir / nome
            if cand.is_file():
                try:
                    return cand.read_bytes()
                except Exception:
                    pass
        return None

    try:
        prof = ImageCms.createProfile("sRGB")
        return ImageCms.ImageCmsProfile(prof).tobytes()
    except Exception:
        return None


def simular_softproof_papel(
    img_srgb: Image.Image,
    papel: str = "lustre",
    icc_prova_path: str = "",
) -> Image.Image:
    """
    Simula no ecrã o comportamento físico do papel (ponto negro Dmax, contraste de superfície
    e, opcionalmente, perfil .ICC real de impressora/laboratório com Black Point Compensation).
    """
    im = img_srgb.convert("RGB")

    if icc_prova_path and Path(icc_prova_path).is_file():
        try:
            srgb_p = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
            prt_p = ImageCms.getOpenProfile(icc_prova_path)
            if hasattr(ImageCms, "Flags"):
                flags = ImageCms.Flags.SOFTPROOFING | ImageCms.Flags.BLACKPOINTCOMPENSATION
            else:
                flags = 0x4000 | 0x2000
            xform = ImageCms.buildProofTransformFromOpenProfiles(
                srgb_p,
                srgb_p,
                prt_p,
                "RGB",
                "RGB",
                renderingIntent=ImageCms.Intent.PERCEPTUAL,
                proofRenderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                flags=flags,
            )
            return ImageCms.applyTransform(im, xform)
        except Exception:
            pass

    cfg = PAPEL_IMPRESSAO.get(papel, PAPEL_IMPRESSAO["lustre"])
    lift = float(cfg.get("dmax_lift", 0.0))
    w_dim = float(cfg.get("white_dim", 1.0))
    if lift <= 1e-4 and w_dim >= 0.999:
        return im

    arr = np.asarray(im, dtype=np.float32) * np.float32(1.0 / 255.0)
    # Simula Dmax finito da tinta no papel e alvura do suporte
    arr = lift + arr * (w_dim - lift)
    u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def converter_float_para_u8_tpdf(encoded: np.ndarray) -> np.ndarray:
    """Conversão float32 [0..1] -> uint8 [0..255] com Dithering Triangular (TPDF ±0.5 LSB)."""
    out_u8 = np.empty(encoded.shape, dtype=np.uint8)
    rng = np.random.default_rng()
    step = 512
    for y in range(0, encoded.shape[0], step):
        sl = encoded[y : y + step]
        dither = (
            rng.random(sl.shape, dtype=np.float32)
            - rng.random(sl.shape, dtype=np.float32)
        ) * np.float32(0.5)
        out_u8[y : y + step] = np.clip(np.rint(sl * np.float32(255.0) + dither), 0.0, 255.0).astype(np.uint8)
    return out_u8


def gravar_tiff_16bit_rgb(
    destino: Path,
    encoded_float: np.ndarray,
    dpi: int = 300,
    icc_bytes: bytes | None = None,
) -> None:
    """
    Grava um ficheiro Baseline TIFF 6.0 RGB verdadeiro de 16 bits por canal (BitsPerSample=16,16,16)
    a 300 DPI com perfil ICC embebido (tag 34675), sem depender de bibliotecas externas.
    """
    h, w, c = encoded_float.shape
    if c != 3:
        raise ValueError("TIFF 16-bit requer matriz RGB de 3 canais.")

    # Tags Baseline TIFF 6.0 estritamente por ordem crescente
    has_icc = bool(icc_bytes)
    n_tags = 15 if has_icc else 14
    ifd_offset = 8
    extra_start = ifd_offset + 2 + (12 * n_tags) + 4

    extra = bytearray()

    def _add_extra(payload: bytes) -> int:
        off = extra_start + len(extra)
        extra.extend(payload)
        if len(extra) % 2 == 1:
            extra.append(0)
        return off

    bps_off = _add_extra(struct.pack("<HHH", 16, 16, 16))
    xres_off = _add_extra(struct.pack("<II", int(dpi), 1))
    yres_off = _add_extra(struct.pack("<II", int(dpi), 1))
    sw_bytes = b"LightCraft AI Studio 16-bit Mastering\x00"
    sw_off = _add_extra(sw_bytes)
    icc_off = _add_extra(icc_bytes) if icc_bytes else 0

    pixel_offset = extra_start + len(extra)
    strip_bytes = int(h) * int(w) * 6

    entries = [
        (256, 4, 1, int(w)),                # ImageWidth
        (257, 4, 1, int(h)),                # ImageLength
        (258, 3, 3, bps_off),               # BitsPerSample = (16, 16, 16)
        (259, 3, 1, 1),                     # Compression = 1 (Uncompressed)
        (262, 3, 1, 2),                     # PhotometricInterpretation = 2 (RGB)
        (273, 4, 1, pixel_offset),          # StripOffsets
        (277, 3, 1, 3),                     # SamplesPerPixel = 3
        (278, 4, 1, int(h)),                # RowsPerStrip
        (279, 4, 1, strip_bytes),           # StripByteCounts
        (282, 5, 1, xres_off),              # XResolution
        (283, 5, 1, yres_off),              # YResolution
        (284, 3, 1, 1),                     # PlanarConfiguration = 1 (Chunky)
        (296, 3, 1, 2),                     # ResolutionUnit = 2 (Inch)
        (305, 2, len(sw_bytes), sw_off),    # Software
    ]
    if icc_bytes:
        entries.append((34675, 7, len(icc_bytes), icc_off))  # ICCProfile

    header = bytearray(struct.pack("<2sHIH", b"II", 42, ifd_offset, n_tags))
    for tag, typ, cnt, val_or_off in entries:
        if typ == 3 and cnt == 1:
            raw_val = struct.pack("<HH", val_or_off, 0)
        else:
            raw_val = struct.pack("<I", val_or_off)
        header.extend(struct.pack("<HHI4s", tag, typ, cnt, raw_val))
    header.extend(struct.pack("<I", 0))  # next IFD = 0
    header.extend(extra)

    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destino.with_name(f".{destino.name}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(header)
            step = 256
            for y in range(0, h, step):
                sl = np.clip(np.rint(encoded_float[y : y + step] * np.float32(65535.0)), 0.0, 65535.0).astype("<u2")
                f.write(np.ascontiguousarray(sl).tobytes())
        os.replace(tmp_path, destino)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


# ==============================================================================
# EXPORTAÇÃO MASTERING INDIVIDUAL, LOTE E LUPA 100% (1:1)
# ==============================================================================

def gerar_xmp_autonomo(ajustes: dict[str, float] | None) -> str:
    """Gera sidecar Adobe XMP padrão (`crs:`) autónomo para arquivo não-destrutivo."""
    aj = ajustes or {}
    exp = float(aj.get("light.exposure", 0.0))
    con = int(round(float(aj.get("light.contrast", 0.0))))
    hi = int(round(float(aj.get("light.highlights", 0.0))))
    sh = int(round(float(aj.get("light.shadows", 0.0))))
    wh = int(round(float(aj.get("light.whites", 0.0))))
    bl = int(round(float(aj.get("light.blacks", 0.0))))
    vib = int(round(float(aj.get("color.vibrance", 0.0))))
    sat = int(round(float(aj.get("color.saturation", 0.0))))
    cla = int(round(float(aj.get("effects.clarity", 0.0))))
    dhz = int(round(float(aj.get("effects.dehaze", 0.0))))
    vig = int(round(float(aj.get("effects.vignette", 0.0))))
    tint = int(round(float(aj.get("color.tint", 0.0))))
    ang = float(aj.get("geom.straighten", 0.0))
    return (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
        '    crs:ProcessVersion="11.0"\n'
        f'    crs:Exposure2012="{exp:+.2f}"\n'
        f'    crs:Contrast2012="{con:+d}"\n'
        f'    crs:Highlights2012="{hi:+d}"\n'
        f'    crs:Shadows2012="{sh:+d}"\n'
        f'    crs:Whites2012="{wh:+d}"\n'
        f'    crs:Blacks2012="{bl:+d}"\n'
        f'    crs:Vibrance="{vib:+d}"\n'
        f'    crs:Saturation="{sat:+d}"\n'
        f'    crs:Clarity2012="{cla:+d}"\n'
        f'    crs:Dehaze="{dhz:+d}"\n'
        f'    crs:PostCropVignetteAmount="{vig:+d}"\n'
        f'    crs:StraightenAngle="{ang:+.2f}"\n'
        f'    crs:Tint="{tint:+d}"\n'
        '    crs:HasSettings="True"/>\n'
        ' </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n'
    )


def _adicionar_margem_branca_fineart(encoded: np.ndarray, border_pct: float) -> np.ndarray:
    """Adiciona moldura branca simétrica (ex.: 3% a 10%) pronta para impressão Fine-Art / emolduramento."""
    pct = float(np.clip(border_pct, 0.0, 18.0))
    if pct <= 0.05:
        return encoded
    h, w = encoded.shape[:2]
    pad = max(4, int(round(min(h, w) * (pct / 100.0))))
    canvas = np.ones((h + 2 * pad, w + 2 * pad, 3), dtype=np.float32)
    canvas[pad : pad + h, pad : pad + w] = encoded
    return canvas


def exportar_foto_mastering(
    src_path: Path,
    out_dir: Path,
    ajustes: dict[str, float] | None = None,
    opcoes: dict | None = None,
    icc_cache: bytes | None = None,
) -> dict:
    """
    Revela a foto em 16 bits lineares, aplica Geometria + Oklab + Denoise ISO + Nitidez Física de Papel
    e grava atomicamente como JPEG 300 DPI Chroma 4:4:4, TIFF 16-bit, PNG ou WebP.
    """
    op = opcoes or {}
    formato = str(op.get("formato", "jpg")).lower().lstrip(".")
    color_space = str(op.get("color_space", "sRGB"))
    papel = str(op.get("papel", "lustre"))
    tamanho_id = str(op.get("tamanho_papel", "20x30"))
    camera_mode = str(op.get("camera_mode", "AUTO"))
    jpeg_quality = int(op.get("jpeg_quality", 100) or 100)
    long_edge = int(op.get("long_edge", 0) or 0)
    border_pct = float(op.get("margem_branca_pct", 0.0) or 0.0)
    sufixo = str(op.get("sufixo_nome", "") or "").strip()
    xmp_ao_lado = bool(op.get("xmp_ao_lado", False))
    defringe = bool(op.get("defringe", True))
    dcp_path = str(op.get("dcp_path", "") or "") or None
    wide = color_space == "AdobeRGB"

    lin_cal, meta, exif_bytes, kelvin = carregar_imagem_linear_calibrada(
        src_path,
        camera_override=camera_mode,
        color_space=color_space,
        half_size=False,
        dcp_path=dcp_path,
    )

    # 0. Geometria não-destrutiva a 16-bit/float32 (rotação 90°, nivelar horizonte e recorte de proporção)
    lin_cal = aplicar_geometria_float(lin_cal, ajustes)

    # 1. Ajustes criativos/AI em Oklab (se existirem; caso contrário mantém calibração pura da câmara)
    lin_adj = aplicar_ajustes_oklab_linear(lin_cal, ajustes, wide_gamut=wide)
    del lin_cal

    # 2. Limpeza cromática guiada pelo ISO real do EXIF + remoção de franjas CA
    lin_clean = limpar_ruido_iso_e_franjas(lin_adj, iso=meta.iso, defringe=defringe, wide_gamut=wide)
    del lin_adj

    # 3. Conversão para os primários e curva de transferência exata do espaço de saída
    if wide:
        lin_adobe = np.clip(lin_clean @ M_SRGB_TO_ADOBE.T, 0.0, 1.0).astype(np.float32, copy=False)
        del lin_clean
        encoded = linear_to_adobe_rgb(lin_adobe)
        del lin_adobe
    else:
        encoded = linear_to_srgb(np.clip(lin_clean, 0.0, 1.0))
        del lin_clean

    # 4. Redimensionamento opcional (apenas se o utilizador pediu limite de píxeis; 0 = resolução total!)
    if long_edge > 0 and max(encoded.shape[0], encoded.shape[1]) > long_edge:
        h0, w0 = encoded.shape[:2]
        scale = long_edge / float(max(h0, w0))
        nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
        # Redimensiona canal a canal em float32 Lanczos para máxima fidelidade
        chs = [
            np.asarray(Image.fromarray(encoded[..., c], mode="F").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32)
            for c in range(3)
        ]
        encoded = np.clip(np.stack(chs, axis=-1), 0.0, 1.0)

    # 5. Nitidez física de impressão (Sensor x Superfície do Papel x Dimensão)
    perfil_efetivo = meta.camera_profile_id if camera_mode == "AUTO" else camera_mode
    encoded = aplicar_nitidez_fisica_impressao(
        encoded,
        papel=papel,
        perfil_camara=perfil_efetivo,
        tamanho_id=tamanho_id,
    )

    # 6. Margem branca Fine-Art opcional (adicionada após a nitidez para borda limpa de galeria)
    if border_pct > 0.05:
        encoded = _adicionar_margem_branca_fineart(encoded, border_pct)

    icc_bytes = icc_cache if icc_cache is not None else obter_bytes_icc(color_space)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_out, w_out = encoded.shape[:2]
    ppi_info = calcular_ppi_impressao(w_out, h_out, tamanho_id)
    stem_final = f"{src_path.stem}{sufixo}"

    if xmp_ao_lado:
        try:
            src_path.with_suffix(".xmp").write_text(gerar_xmp_autonomo(ajustes), encoding="utf-8")
        except Exception:
            pass

    if formato in ("tif", "tiff", "tif16"):
        destino = out_dir / f"{stem_final}.tif"
        gravar_tiff_16bit_rgb(destino, encoded, dpi=300, icc_bytes=icc_bytes)
        del encoded
    else:
        ext_out = "png" if formato == "png" else ("webp" if formato == "webp" else "jpg")
        destino = out_dir / f"{stem_final}.{ext_out}"
        u8 = converter_float_para_u8_tpdf(encoded)
        del encoded
        im_out = Image.fromarray(u8, mode="RGB")
        tmp_path = destino.with_name(f".{destino.name}.tmp")
        try:
            if ext_out == "png":
                png_kw = {"format": "PNG", "dpi": (300, 300), "compress_level": 6}
                if icc_bytes:
                    png_kw["icc_profile"] = icc_bytes
                im_out.save(tmp_path, **png_kw)
            elif ext_out == "webp":
                webp_kw = {"format": "WEBP", "quality": max(85, min(100, jpeg_quality)), "method": 6}
                if icc_bytes:
                    webp_kw["icc_profile"] = icc_bytes
                if exif_bytes:
                    webp_kw["exif"] = exif_bytes
                im_out.save(tmp_path, **webp_kw)
            else:
                jpg_kw = {
                    "format": "JPEG",
                    "quality": max(85, min(100, jpeg_quality)),
                    "subsampling": 0,   # Chroma 4:4:4 (resolução máxima de cor!)
                    "dpi": (300, 300),  # 300 PPI padrão de laboratório
                    "optimize": True,
                }
                if icc_bytes:
                    jpg_kw["icc_profile"] = icc_bytes
                if exif_bytes:
                    jpg_kw["exif"] = exif_bytes
                im_out.save(tmp_path, **jpg_kw)
            im_out.close()
            os.replace(tmp_path, destino)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

    return {
        "ficheiro_saida": str(destino),
        "nome_saida": destino.name,
        "largura": w_out,
        "altura": h_out,
        "camara": meta.camera_label,
        "iso": meta.iso,
        "kelvin": kelvin,
        "ppi": ppi_info["ppi"],
        "qualidade_ppi": ppi_info["qualidade"],
    }


def exportar_lote_mastering(
    itens: list[tuple[Path, dict[str, float] | None]],
    out_dir: Path,
    opcoes: dict | None = None,
    log: Callable[[str], None] = print,
    progresso: Callable[[float, str], None] | None = None,
) -> dict:
    """
    Exporta um lote de fotografias em paralelo com gestão segura de RAM (2 a 3 workers para 33 MP).
    """
    op = opcoes or {}
    color_space = str(op.get("color_space", "sRGB"))
    skip_existing = bool(op.get("ignorar_existentes", False))
    formato = str(op.get("formato", "jpg")).lower().lstrip(".")
    sufixo = str(op.get("sufixo_nome", "") or "").strip()
    ext_alvo = ".tif" if formato in ("tif", "tiff", "tif16") else (".png" if formato == "png" else (".webp" if formato == "webp" else ".jpg"))

    icc_bytes = obter_bytes_icc(color_space)
    out_dir.mkdir(parents=True, exist_ok=True)

    tarefas: list[tuple[Path, dict[str, float] | None]] = []
    ignoradas = 0
    for src_p, aj in itens:
        dest_p = out_dir / f"{src_p.stem}{sufixo}{ext_alvo}"
        if skip_existing and dest_p.is_file() and dest_p.stat().st_size > 1024:
            ignoradas += 1
        else:
            tarefas.append((src_p, aj))

    if not tarefas:
        log(f"Todas as {ignoradas} fotografias já existiam na pasta de saída ({out_dir}).")
        if progresso:
            progresso(100.0, "Concluído (fotos já convertidas)")
        return {
            "exportadas_ok": 0,
            "ignoradas": ignoradas,
            "erros": 0,
            "pasta_export": str(out_dir),
        }

    workers = max(1, min(3, (os.cpu_count() or 2) // 2))
    total = len(tarefas)
    ok_cnt = 0
    err_cnt = 0
    ppi_baixos = 0

    log(
        f"Mastering Impressão 16-bit: {total} fotos → {out_dir} "
        f"({formato.upper()} · {color_space} · Papel {op.get('papel', 'lustre')} · {workers} núcleos)"
    )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(exportar_foto_mastering, src_p, out_dir, aj, op, icc_bytes): src_p
            for src_p, aj in tarefas
        }
        concluidas = 0
        for fut in as_completed(futs):
            src_p = futs[fut]
            concluidas += 1
            try:
                info = fut.result()
                ok_cnt += 1
                if info["ppi"] < 200:
                    ppi_baixos += 1
                log(
                    f"[OK] {src_p.name} → {info['nome_saida']} "
                    f"({info['camara']} · ~{info['kelvin']}K · {info['largura']}×{info['altura']} · {info['ppi']} PPI)"
                )
            except Exception as exc:
                err_cnt += 1
                log(f"[ERRO] {src_p.name}: {exc}")

            if progresso:
                pct = 5.0 + 95.0 * (concluidas / total)
                progresso(pct, f"A exportar para impressão ({concluidas}/{total}): {src_p.name}")

    resumo_extra = f" | {ppi_baixos} foto(s) <200 PPI" if ppi_baixos else ""
    log(f"Exportação concluída! Gravadas: {ok_cnt} | Ignoradas: {ignoradas} | Erros: {err_cnt}{resumo_extra}")
    return {
        "exportadas_ok": ok_cnt,
        "ignoradas": ignoradas,
        "erros": err_cnt,
        "ppi_baixos": ppi_baixos,
        "pasta_export": str(out_dir),
    }


def gerar_recorte_lupa_100(
    src_path: Path,
    norm_x: float = 0.5,
    norm_y: float = 0.5,
    ajustes: dict[str, float] | None = None,
    papel: str = "lustre",
    camera_mode: str = "AUTO",
    crop_px: int = 560,
) -> bytes:
    """
    Revela a fotografia a 100% de resolução (1:1) e devolve um recorte nítido em volta do ponto
    clicado (norm_x, norm_y) com a nitidez física do papel aplicada para inspeção real ao píxel.
    """
    lin_cal, meta, _, _ = carregar_imagem_linear_calibrada(
        src_path,
        camera_override=camera_mode,
        color_space="sRGB",
        half_size=False,
    )
    lin_cal = aplicar_geometria_float(lin_cal, ajustes)
    h, w = lin_cal.shape[:2]
    half_c = crop_px // 2
    cx = int(round(np.clip(norm_x, 0.0, 1.0) * w))
    cy = int(round(np.clip(norm_y, 0.0, 1.0) * h))

    x0 = max(0, min(w - crop_px, cx - half_c))
    y0 = max(0, min(h - crop_px, cy - half_c))
    x1 = min(w, x0 + crop_px)
    y1 = min(h, y0 + crop_px)

    # Adiciona margem de 24px para que o Guided Filter e a nitidez não tenham efeito de borda
    pad = 24
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(w, x1 + pad), min(h, y1 + pad)

    sub_lin = lin_cal[py0:py1, px0:px1].copy()
    del lin_cal

    sub_adj = aplicar_ajustes_oklab_linear(sub_lin, ajustes)
    sub_clean = limpar_ruido_iso_e_franjas(sub_adj, iso=meta.iso, defringe=True)
    sub_srgb = linear_to_srgb(sub_clean)

    perfil_efetivo = meta.camera_profile_id if camera_mode == "AUTO" else camera_mode
    sub_sharp = aplicar_nitidez_fisica_impressao(sub_srgb, papel=papel, perfil_camara=perfil_efetivo)

    # Corta exatamente a janela central sem a margem de acolchoamento
    core = sub_sharp[(y0 - py0) : (y0 - py0) + (y1 - y0), (x0 - px0) : (x0 - px0) + (x1 - x0)]
    u8 = np.clip(np.rint(core * 255.0), 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=96, subsampling=0)
    return buf.getvalue()
