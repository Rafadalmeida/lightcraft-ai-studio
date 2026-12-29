"""
Analisador híbrido de luz, contraste e cor (100% autónomo).

Combina:
1. Revelação base RAW linear 16-bit calibrada (Nikon Z50 & Sony Alpha 7 IV) + métricas físicas locais.
2. Análise opcional/híbrida via Gemini Vision API (interpreta a cena — retrato,
   contraluz, paisagem, interior, noturna, etc. — e afina os parâmetros em Oklab).
3. Coerência temporal de lote (agrupa fotos próximas pelo timestamp EXIF real do RAW).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

from exif_raw import EXT_RAW, EXT_STD, EXT_TODAS, ler_metadados_foto
from raw_color_engine import revelar_raw_base_preview

ESTILOS = {
    "impressao_fiel": {
        "nome": "Impressão Fiel (Nikon Z50 & Sony A7 IV)",
        "luma_alvo": 0.45,
        "contraste_alvo": 0.20,
        "vib_boost": 3.0,
        "sat_boost": 0.0,
        "claridade": 3.0,
        "desc": "Máxima fidelidade natural da câmara para impressão; só corrige desvios reais de exposição/contraluz.",
    },
    "natural": {
        "nome": "Natural equilibrado",
        "luma_alvo": 0.45,
        "contraste_alvo": 0.21,
        "vib_boost": 10.0,
        "sat_boost": 2.0,
        "claridade": 6.0,
        "desc": "Fiel ao real, recupera realces/sombras sem exagerar.",
    },
    "vibrante": {
        "nome": "Vibrante / Paisagem",
        "luma_alvo": 0.47,
        "contraste_alvo": 0.24,
        "vib_boost": 22.0,
        "sat_boost": 6.0,
        "claridade": 14.0,
        "desc": "Cores vivas, céu com presença e micro-contraste nítido.",
    },
    "suave": {
        "nome": "Suave / Retrato",
        "luma_alvo": 0.48,
        "contraste_alvo": 0.18,
        "vib_boost": 6.0,
        "sat_boost": 0.0,
        "claridade": -4.0,
        "desc": "Tons de pele suaves, contraste gentil e sombras abertas.",
    },
    "dramatico": {
        "nome": "Dramático / Contraste alto",
        "luma_alvo": 0.42,
        "contraste_alvo": 0.27,
        "vib_boost": 12.0,
        "sat_boost": -2.0,
        "claridade": 22.0,
        "desc": "Pretos firmes, realces controlados e textura marcada.",
    },
}

LIMITES_CONTROLO = {
    "light.exposure": (-5.0, 5.0),
    "light.contrast": (-100.0, 100.0),
    "light.highlights": (-100.0, 100.0),
    "light.shadows": (-100.0, 100.0),
    "light.whites": (-100.0, 100.0),
    "light.blacks": (-100.0, 100.0),
    "wb_shift": (-100.0, 100.0),
    "color.tint": (-100.0, 100.0),
    "color.vibrance": (-100.0, 100.0),
    "color.saturation": (-100.0, 100.0),
    "effects.clarity": (-100.0, 100.0),
    "effects.dehaze": (-50.0, 100.0),
    "effects.vignette": (-100.0, 100.0),
    "geom.rotate_90": (0.0, 270.0),
    "geom.straighten": (-15.0, 15.0),
    "geom.zoom": (1.0, 2.5),
    "geom.pan_x": (-1.0, 1.0),
    "geom.pan_y": (-1.0, 1.0),
}
ASPECTOS_VALIDOS = {"original", "3:2", "4:3", "a4", "5:4", "1:1", "16:9"}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def arredondar_ajustes(aj: dict) -> dict:
    out: dict = {}
    for k, v in (aj or {}).items():
        if k == "geom.aspect":
            sv = str(v or "original").lower()
            out[k] = sv if sv in ASPECTOS_VALIDOS else "original"
            continue
        if k not in LIMITES_CONTROLO:
            continue
        try:
            fv = float(v)
        except Exception:
            continue
        if k == "geom.rotate_90":
            out[k] = int(round(fv / 90.0) * 90) % 360
            continue
        lo, hi = LIMITES_CONTROLO[k]
        cv = _clamp(fv, lo, hi)
        if k in ("light.exposure", "geom.zoom", "geom.pan_x", "geom.pan_y"):
            out[k] = round(cv, 2)
        else:
            out[k] = round(cv, 1)
    return out


def _ler_data_exif(p: Path) -> float:
    """Devolve timestamp de captura (EXIF DateTimeOriginal ou mtime)."""
    if p.suffix.lower() in EXT_STD:
        try:
            with Image.open(p) as im:
                exif = im.getexif()
                dt_str = exif.get(36867) or exif.get(306)  # DateTimeOriginal / DateTime
                if isinstance(dt_str, str):
                    dt = datetime.strptime(dt_str.strip()[:19], "%Y:%m:%d %H:%M:%S")
                    return dt.timestamp()
        except Exception:
            pass
    try:
        return p.stat().st_mtime
    except Exception:
        return 0.0


@dataclass
class FotoInfo:
    id: str
    path: Path
    nome: str
    ext: str
    is_raw: bool
    tamanho_mb: float
    timestamp: float
    data_str: str
    largura: int = 0
    altura: int = 0
    thumb_path: Path | None = None
    grupo: int = 1
    metricas: dict = field(default_factory=dict)
    ajustes_locais: dict[str, float] = field(default_factory=dict)
    ajustes_ia: dict[str, float] = field(default_factory=dict)
    ajustes: dict[str, float] = field(default_factory=dict)
    cena: str = ""
    diagnostico: str = ""
    fonte_analise: str = "local"
    aplicado: bool = False
    camara_modelo: str = ""
    perfil_camara: str = "AUTO"
    iso: int = 0
    abertura: float = 0.0
    exposicao_str: str = ""
    focal_mm: float = 0.0
    lente: str = ""
    kelvin_estimado: int = 0
    camera_badge: str = ""
    selecionada: bool = True
    estrelas: int = 0


_PASTAS_IGNORAR = {"exportadas", "convertidas", "thumbs", "presets", "xmp", "__pycache__"}


def listar_fotos(pasta: Path, recursivo: bool = False) -> list[FotoInfo]:
    """Lista todas as fotos suportadas numa pasta (com EXIF RAW real), ordenadas cronologicamente."""
    if not pasta.is_dir():
        return []
    if recursivo:
        ficheiros = [
            p for p in pasta.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXT_TODAS
            and not any(part.lower() in _PASTAS_IGNORAR for part in p.relative_to(pasta).parts[:-1])
        ]
    else:
        ficheiros = [p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in EXT_TODAS]

    itens: list[FotoInfo] = []
    for p in ficheiros:
        meta = ler_metadados_foto(p)
        ts = meta.timestamp if meta.timestamp > 0 else _ler_data_exif(p)
        h = hashlib.sha1(str(p).encode("utf-8", errors="ignore")).hexdigest()[:10]
        try:
            sz = round(p.stat().st_size / (1024 * 1024), 2)
        except Exception:
            sz = 0.0
        dt_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else ""
        itens.append(
            FotoInfo(
                id=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', p.stem)}_{h}",
                path=p,
                nome=p.name,
                ext=p.suffix.lower(),
                is_raw=p.suffix.lower() in EXT_RAW,
                tamanho_mb=sz,
                timestamp=ts,
                data_str=dt_str,
                largura=meta.width,
                altura=meta.height,
                camara_modelo=meta.camera_label,
                perfil_camara=meta.camera_profile_id,
                iso=meta.iso,
                abertura=meta.f_number,
                exposicao_str=meta.shutter_str,
                focal_mm=meta.focal_length,
                lente=meta.lens_model,
                camera_badge=meta.camera_badge,
            )
        )
    itens.sort(key=lambda x: (x.timestamp, x.nome.lower()))
    # Agrupar por intervalo > 10 minutos entre fotos seguidas
    grupo = 1
    for i, f in enumerate(itens):
        if i > 0 and abs(f.timestamp - itens[i - 1].timestamp) > 600:
            grupo += 1
        f.grupo = grupo
    return itens


def _extrair_jpeg_embebido(raw_path: Path) -> bytes | None:
    """Fallback puro Python: extrai a maior miniatura JPEG embebida num ficheiro RAW."""
    try:
        dados = raw_path.read_bytes()
    except Exception:
        return None
    melhor: bytes | None = None
    pos = 0
    n = len(dados)
    while pos < n:
        ini = dados.find(b"\xff\xd8\xff", pos)
        if ini < 0:
            break
        fim = dados.find(b"\xff\xd9", ini + 4)
        if fim < 0:
            break
        cand = dados[ini : fim + 2]
        if 15_000 < len(cand) < 12_000_000:
            if melhor is None or len(cand) > len(melhor):
                melhor = cand
        pos = ini + 4
    return melhor


def gerar_miniatura(
    foto: FotoInfo,
    thumbs_dir: Path,
    max_lado: int = 1280,
    camera_override: str = "AUTO",
) -> Path | None:
    """
    Gera e guarda a miniatura base orientada corretamente para análise e preview.
    Para ficheiros RAW (.NEF / .ARW / .AWR), revela a base linear 16-bit calibrada
    (Dual-Illuminant Nikon Z50 / Sony A7 IV) em vez de usar o JPEG comprimido da câmara.
    """
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    suf = f"_cal_{camera_override.lower()}" if foto.is_raw else ""
    destino = thumbs_dir / f"{foto.id}{suf}.jpg"
    if destino.exists() and destino.stat().st_size > 1000:
        try:
            with Image.open(destino) as im:
                if foto.largura == 0 or foto.altura == 0:
                    foto.largura, foto.altura = im.size
            foto.thumb_path = destino
            return destino
        except Exception:
            pass

    img: Image.Image | None = None

    if not foto.is_raw:
        try:
            with Image.open(foto.path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                foto.largura, foto.altura = im.size
                im.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
                img = im.copy()
        except Exception:
            img = None
    else:
        # 1. Revelação linear 16-bit calibrada por câmara (rápida via half_size=True)
        try:
            im_cal, meta_cal, kelvin = revelar_raw_base_preview(
                foto.path,
                max_lado=max_lado,
                camera_override=camera_override,
            )
            img = im_cal
            if meta_cal.width > 0 and meta_cal.height > 0:
                foto.largura, foto.altura = meta_cal.width, meta_cal.height
            foto.kelvin_estimado = kelvin
            if not foto.camera_badge and meta_cal.camera_badge:
                foto.camera_badge = meta_cal.camera_badge
            if not foto.camara_modelo and meta_cal.camera_label:
                foto.camara_modelo = meta_cal.camera_label
        except Exception:
            img = None

        # 2. Fallback puro Python (JPEG embutido apenas em último recurso)
        if img is None:
            raw_jpg = _extrair_jpeg_embebido(foto.path)
            if raw_jpg:
                try:
                    with Image.open(io.BytesIO(raw_jpg)) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        if foto.largura == 0:
                            foto.largura, foto.altura = im.size
                        im.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
                        img = im.copy()
                except Exception:
                    img = None

    if img is None:
        return None

    img.save(destino, format="JPEG", quality=93, subsampling=0)
    foto.thumb_path = destino
    return destino


def analisar_metricas_locais(img_path: Path) -> dict:
    """Calcula métricas objetivas de exposição, gama dinâmica, cor e nitidez."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        if max(im.size) > 512:
            im.thumbnail((512, 512), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0

    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    p01, p05, p15, p50, p85, p95, p99 = [
        float(x) for x in np.percentile(luma, [1, 5, 15, 50, 85, 95, 99])
    ]
    luma_mean = float(np.mean(luma))
    luma_std = float(np.std(luma))
    clipped_high = float(np.mean(luma > 0.96) * 100.0)
    crushed_low = float(np.mean(luma < 0.03) * 100.0)

    # Saturação (HSV approximation)
    c_max = np.max(arr, axis=-1)
    c_min = np.min(arr, axis=-1)
    sat = np.where(c_max > 1e-4, (c_max - c_min) / np.maximum(c_max, 1e-4), 0.0)
    sat_mean = float(np.mean(sat))
    sat_p90 = float(np.percentile(sat, 90))

    # Balanço de brancos nos meios-tons (ignora sombras fundas e realces quase queimados)
    mask_mid = (luma >= 0.14) & (luma <= 0.84) & (sat < 0.65)
    if np.sum(mask_mid) < 100:
        mask_mid = (luma >= 0.08) & (luma <= 0.90)
    if np.sum(mask_mid) >= 20:
        r_m = float(np.mean(arr[..., 0][mask_mid]))
        g_m = float(np.mean(arr[..., 1][mask_mid]))
        b_m = float(np.mean(arr[..., 2][mask_mid]))
    else:
        r_m = float(np.mean(arr[..., 0]))
        g_m = float(np.mean(arr[..., 1]))
        b_m = float(np.mean(arr[..., 2]))

    denom = max(1e-4, (r_m + g_m + b_m) / 3.0)
    # Positivo = foto fria (azulada) precisa de aquecer; negativo = quente demais
    wb_warmth_needed = ((b_m - r_m) / denom) * 45.0
    # Positivo = foto esverdeada precisa de magenta
    wb_tint_needed = ((g_m - 0.5 * (r_m + b_m)) / denom) * 40.0

    # Nitidez simples (gradiente médio)
    gx = np.abs(luma[:, 1:] - luma[:, :-1])
    gy = np.abs(luma[1:, :] - luma[:-1, :])
    sharpness = float(0.5 * (np.mean(gx) + np.mean(gy)) * 100.0)

    return {
        "luma_mean": round(luma_mean, 4),
        "luma_median": round(p50, 4),
        "luma_std": round(luma_std, 4),
        "p01": round(p01, 4),
        "p05": round(p05, 4),
        "p15": round(p15, 4),
        "p85": round(p85, 4),
        "p95": round(p95, 4),
        "p99": round(p99, 4),
        "dynamic_range": round(p95 - p05, 4),
        "clipped_high_pct": round(clipped_high, 2),
        "crushed_low_pct": round(crushed_low, 2),
        "sat_mean": round(sat_mean, 4),
        "sat_p90": round(sat_p90, 4),
        "wb_warmth_needed": round(wb_warmth_needed, 2),
        "wb_tint_needed": round(wb_tint_needed, 2),
        "sharpness": round(sharpness, 2),
    }


def sugerir_ajustes_locais(
    m: dict,
    estilo: str = "natural",
    corrigir_wb: bool = True,
    proteger_realces: bool = True,
) -> tuple[dict[str, float], str]:
    """Traduz métricas objetivas em sliders conservadores do LightCraft."""
    cfg = ESTILOS.get(estilo, ESTILOS["natural"])
    luma_med = m["luma_median"]
    p05, p15, p85, p95, p99 = m["p05"], m["p15"], m["p85"], m["p95"], m["p99"]
    dr = m["dynamic_range"]
    clip_hi = m["clipped_high_pct"]
    crush_lo = m["crushed_low_pct"]

    # Exposição em EV (evita estourar realces se já houver margem curta)
    ratio = max(0.08, cfg["luma_alvo"]) / max(0.05, luma_med)
    ev = float(np.log2(ratio)) * 0.72
    if ev > 0 and proteger_realces:
        # Limita subida se p95 ou clip_hi já estiverem perto do teto
        margem_hi = max(0.0, 0.94 - p95)
        ev_max_seguro = 0.25 + margem_hi * 4.2
        if clip_hi > 2.5:
            ev_max_seguro = min(ev_max_seguro, 0.15)
        ev = min(ev, ev_max_seguro)
    ev = _clamp(ev, -1.8, 1.8)

    # Realces: puxa para baixo se p95 alto ou queimado
    highlights = 0.0
    if p95 > 0.82 or clip_hi > 1.0:
        highlights = -_clamp((p95 - 0.76) * 180.0 + clip_hi * 4.5, 0.0, 68.0)
    elif p95 < 0.68 and ev < 0.35:
        highlights = _clamp((0.72 - p95) * 60.0, 0.0, 18.0)

    # Sombras: levanta quando escuras ou gama dinâmica alta
    shadows = 0.0
    if p15 < 0.16 or crush_lo > 2.0:
        shadows = _clamp((0.18 - p15) * 190.0 + crush_lo * 2.5, 0.0, 62.0)
    elif p15 > 0.28 and dr < 0.45:
        shadows = -_clamp((p15 - 0.26) * 80.0, 0.0, 22.0)

    # Brancos e pretos para ancorar a gama
    whites = 0.0
    if p99 < 0.88 and clip_hi < 0.3:
        whites = _clamp((0.92 - p99) * 90.0, 0.0, 24.0)
    elif clip_hi > 3.5:
        whites = -_clamp(clip_hi * 2.5, 0.0, 25.0)

    blacks = 0.0
    if p05 > 0.10 and crush_lo < 0.5:
        blacks = -_clamp((p05 - 0.06) * 130.0, 0.0, 28.0)
    elif crush_lo > 8.0:
        blacks = _clamp((crush_lo - 5.0) * 1.6, 0.0, 22.0)

    # Contraste
    contraste = (cfg["contraste_alvo"] - m["luma_std"]) * 145.0
    if dr < 0.45:
        contraste += (0.48 - dr) * 35.0
    elif dr > 0.80:
        contraste -= (dr - 0.78) * 35.0
    contraste = _clamp(contraste, -28.0, 38.0)

    # Balanço de brancos (conservador, com zona morta para preservar atmosfera)
    wb_shift = 0.0
    tint = 0.0
    if corrigir_wb:
        if abs(m["wb_warmth_needed"]) > 4.5:
            wb_shift = _clamp(m["wb_warmth_needed"] * 0.65, -24.0, 24.0)
        if abs(m["wb_tint_needed"]) > 4.0:
            tint = _clamp(m["wb_tint_needed"] * 0.55, -18.0, 18.0)

    # Vibrance & Saturação
    sat_diff = (0.32 - m["sat_mean"]) * 40.0
    vibrance = _clamp(cfg["vib_boost"] + sat_diff * 0.6, -15.0, 38.0)
    saturation = _clamp(cfg["sat_boost"] + (sat_diff * 0.2 if m["sat_p90"] < 0.65 else -2.0), -15.0, 18.0)

    # Claridade
    clarity = cfg["claridade"]
    if m["luma_std"] < 0.15:
        clarity += 8.0
    clarity = _clamp(clarity, -15.0, 32.0)

    # Diagnóstico curto legível
    notas = []
    if luma_med < 0.28:
        notas.append("subexposta")
    elif luma_med > 0.66:
        notas.append("sobrexposta")
    if clip_hi > 2.0:
        notas.append("realces altos")
    if crush_lo > 5.0:
        notas.append("sombras fechadas")
    if dr < 0.42:
        notas.append("contraste baixo")
    if abs(wb_shift) > 6:
        notas.append("tom frio" if wb_shift > 0 else "tom quente")
    diag = ("Foto " + ", ".join(notas) + ".") if notas else "Exposição equilibrada; ajuste fino de polimento."

    aj = arredondar_ajustes(
        {
            "light.exposure": ev,
            "light.contrast": contraste,
            "light.highlights": highlights,
            "light.shadows": shadows,
            "light.whites": whites,
            "light.blacks": blacks,
            "wb_shift": wb_shift,
            "color.tint": tint,
            "color.vibrance": vibrance,
            "color.saturation": saturation,
            "effects.clarity": clarity,
        }
    )
    return aj, diag


SCHEMA_GEMINI = {
    "type": "object",
    "properties": {
        "scene_type": {"type": "string"},
        "diagnosis": {"type": "string"},
        "exposure": {"type": "number"},
        "contrast": {"type": "number"},
        "highlights": {"type": "number"},
        "shadows": {"type": "number"},
        "whites": {"type": "number"},
        "blacks": {"type": "number"},
        "wb_shift": {"type": "number"},
        "tint": {"type": "number"},
        "vibrance": {"type": "number"},
        "saturation": {"type": "number"},
        "clarity": {"type": "number"},
    },
    "required": [
        "scene_type", "diagnosis", "exposure", "contrast",
        "highlights", "shadows", "whites", "blacks",
        "wb_shift", "tint", "vibrance", "saturation", "clarity",
    ],
}


def _extrair_json_texto(txt: str) -> dict:
    txt = (txt or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    return json.loads(txt)


def chamar_gemini_foto(
    thumb_path: Path,
    metricas: dict,
    ajustes_locais: dict[str, float],
    estilo: str,
    api_key: str,
    modelo: str = "gemini-4-hydrogen",
    instrucao_extra: str = "",
    corrigir_wb: bool = True,
) -> dict | None:
    """Envia a miniatura + métricas ao Gemini Vision API e devolve sugestões estruturadas."""
    from google import genai  # type: ignore

    client = genai.Client(api_key=api_key) if api_key else genai.Client()

    # Reduz para max 768px para envio rápido e económico
    with Image.open(thumb_path) as im:
        im = im.convert("RGB")
        if max(im.size) > 768:
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    estilo_info = ESTILOS.get(estilo, ESTILOS["natural"])
    prompt = (
        "És um colorista e impressor fine-art especialista em revelação RAW a 16 bits (espaço percetual Oklab).\n"
        f"Objetivo estético: {estilo_info['nome']} — {estilo_info['desc']}\n"
        f"Corrigir balanço de brancos automaticamente: {'SIM (se houver dominante indesejada, mas preserva luz dourada/pôr-do-sol quando intencional)' if corrigir_wb else 'NÃO (mantém wb_shift=0 e tint=0)'}.\n"
        + (f"Instrução do utilizador: {instrucao_extra.strip()}\n" if instrucao_extra.strip() else "")
        + "\nMétricas medidas na imagem base já calibrada:\n"
        f"- Mediana luminância: {metricas['luma_median']:.2f} (p05={metricas['p05']:.2f}, p95={metricas['p95']:.2f})\n"
        f"- Realces >96%: {metricas['clipped_high_pct']:.1f}%, Sombras <3%: {metricas['crushed_low_pct']:.1f}%\n"
        f"- Saturação média: {metricas['sat_mean']:.2f}\n"
        f"- Referência matemática local: {json.dumps(ajustes_locais)}\n\n"
        "Analisa a cena visual (sujeito, pele, céu, contraluz, interior, noite, etc.) e devolve ajustes naturais "
        "para impressão fotográfica nas escalas:\n"
        "- exposure: -2.5 a +2.5 (EV)\n"
        "- contrast, highlights, shadows, whites, blacks, vibrance, saturation, clarity: -100 a +100\n"
        "- wb_shift: -35 (mais frio/azul) a +35 (mais quente/âmbar)\n"
        "- tint: -25 (mais verde) a +25 (mais magenta)\n"
        "- scene_type: palavra curta em português (ex: retrato, paisagem, contraluz, interior, noturna, urbana, comida)\n"
        "- diagnosis: 1 frase curta em português a explicar o que a foto precisava."
    )

    entrada = [
        {"type": "text", "text": prompt},
        {"type": "image", "data": img_b64, "mime_type": "image/jpeg"},
    ]

    try:
        interaction = client.interactions.create(
            model=modelo,
            input=entrada,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": SCHEMA_GEMINI,
            },
            store=False,
        )
        raw_txt = getattr(interaction, "output_text", None)
        if not raw_txt and getattr(interaction, "outputs", None):
            raw_txt = interaction.outputs[-1].text
        return _extrair_json_texto(raw_txt)
    except Exception as exc:
        # Compatibilidade com versões antigas do SDK google-genai (< 3.5)
        msg = str(exc).lower()
        if "response_mime_type" in msg or "unexpected keyword" in msg or "validation" in msg or "schema" in msg:
            interaction = client.interactions.create(
                model=modelo,
                input=entrada,
                response_mime_type="application/json",
                response_format=SCHEMA_GEMINI,
                store=False,
            )
            raw_txt = getattr(interaction, "output_text", None) or interaction.outputs[-1].text
            return _extrair_json_texto(raw_txt)
        raise


def fundir_local_e_ia(
    local: dict[str, float],
    ia_res: dict,
    peso_ia: float = 0.75,
    corrigir_wb: bool = True,
) -> tuple[dict[str, float], str, str]:
    """Combina a sugestão da Vision AI com os limites físicos medidos localmente."""
    mapa = {
        "light.exposure": float(ia_res.get("exposure", local.get("light.exposure", 0.0))),
        "light.contrast": float(ia_res.get("contrast", local.get("light.contrast", 0.0))),
        "light.highlights": float(ia_res.get("highlights", local.get("light.highlights", 0.0))),
        "light.shadows": float(ia_res.get("shadows", local.get("light.shadows", 0.0))),
        "light.whites": float(ia_res.get("whites", local.get("light.whites", 0.0))),
        "light.blacks": float(ia_res.get("blacks", local.get("light.blacks", 0.0))),
        "wb_shift": float(ia_res.get("wb_shift", 0.0)) if corrigir_wb else 0.0,
        "color.tint": float(ia_res.get("tint", 0.0)) if corrigir_wb else 0.0,
        "color.vibrance": float(ia_res.get("vibrance", local.get("color.vibrance", 0.0))),
        "color.saturation": float(ia_res.get("saturation", local.get("color.saturation", 0.0))),
        "effects.clarity": float(ia_res.get("clarity", local.get("effects.clarity", 0.0))),
    }
    w = _clamp(peso_ia, 0.0, 1.0)
    mistura = {
        k: (1.0 - w) * local.get(k, 0.0) + w * v
        for k, v in mapa.items()
    }
    cena = str(ia_res.get("scene_type", "")).strip()
    diag = str(ia_res.get("diagnosis", "")).strip()
    return arredondar_ajustes(mistura), cena, diag


def suavizar_coerencia_lote(fotos: list[FotoInfo], forca: float = 0.35) -> None:
    """
    Suaviza variações bruscas entre fotos consecutivas do mesmo grupo temporal
    (ex.: rajadas ou planos da mesma cena) para manter consistência visual no lote.
    """
    f = _clamp(forca, 0.0, 0.85)
    if f <= 0.01 or len(fotos) < 2:
        return
    chaves = ("light.exposure", "light.contrast", "wb_shift", "color.tint")
    originais = [dict(x.ajustes) for x in fotos]
    for i, foto in enumerate(fotos):
        vizinhos = [originais[i]]
        if i > 0 and fotos[i - 1].grupo == foto.grupo:
            vizinhos.append(originais[i - 1])
        if i + 1 < len(fotos) and fotos[i + 1].grupo == foto.grupo:
            vizinhos.append(originais[i + 1])
        if len(vizinhos) <= 1:
            continue
        for k in chaves:
            media_viz = sum(v.get(k, 0.0) for v in vizinhos) / len(vizinhos)
            foto.ajustes[k] = (1.0 - f) * originais[i].get(k, 0.0) + f * media_viz
        foto.ajustes = arredondar_ajustes(foto.ajustes)


def analisar_lote(
    fotos: list[FotoInfo],
    thumbs_dir: Path,
    opcoes: dict,
    api_key: str = "",
    log: Callable[[str], None] = print,
    progresso: Callable[[float, str], None] | None = None,
) -> dict:
    """
    Analisa todas as fotos do lote:
    1. Gera/reutiliza miniaturas
    2. Calcula métricas locais + baseline
    3. Se modo híbrido/IA estiver ativo e houver chave Gemini, refina com Vision AI
    4. Aplica suavização de coerência entre fotos do mesmo grupo
    """
    modo = opcoes.get("modo_ia", "hibrido")  # local | hibrido | gemini
    estilo = opcoes.get("estilo", "natural")
    modelo = opcoes.get("modelo_gemini", "gemini-4-hydrogen")
    peso_ia = float(opcoes.get("peso_ia", 0.75))
    corrigir_wb = bool(opcoes.get("corrigir_wb", True))
    proteger_realces = bool(opcoes.get("proteger_realces", True))
    coerencia = float(opcoes.get("coerencia_lote", 0.35))
    instrucao_extra = str(opcoes.get("instrucao_extra", "") or "")

    chave_efetiva = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    usar_gemini = modo in ("hibrido", "gemini") and bool(chave_efetiva)
    if modo in ("hibrido", "gemini") and not chave_efetiva:
        log("AVISO: Sem chave Gemini API configurada — a usar análise local em Python.")

    camera_mode = str(opcoes.get("camera_mode", "AUTO") or "AUTO")
    total = max(1, len(fotos))
    for i, f in enumerate(fotos):
        if progresso:
            progresso(5 + 40 * (i / total), f"A revelar base RAW e medir {f.nome} ({i + 1}/{total})")
        tp = gerar_miniatura(
            f,
            thumbs_dir,
            max_lado=1280,
            camera_override=camera_mode,
        )
        if not tp:
            log(f"AVISO: Não consegui ler {f.nome} — a ignorar métricas.")
            f.diagnostico = "Não foi possível extrair pré-visualização."
            f.ajustes = arredondar_ajustes({"light.exposure": 0.0})
            continue
        f.metricas = analisar_metricas_locais(tp)
        f.ajustes_locais, f.diagnostico = sugerir_ajustes_locais(
            f.metricas,
            estilo=estilo,
            corrigir_wb=corrigir_wb,
            proteger_realces=proteger_realces,
        )
        f.ajustes = dict(f.ajustes_locais)
        f.fonte_analise = "local"

    erros_ia = 0
    if usar_gemini:
        candidatas = [f for f in fotos if f.thumb_path is not None]
        if progresso:
            progresso(48, f"A analisar {len(candidatas)} fotos com {modelo}…")
        log(f"Análise Gemini Vision ({modelo}) em {len(candidatas)} fotos…")
        peso_efetivo = 1.0 if modo == "gemini" else peso_ia

        def _worker(foto: FotoInfo):
            res = chamar_gemini_foto(
                foto.thumb_path,  # type: ignore[arg-type]
                foto.metricas,
                foto.ajustes_locais,
                estilo=estilo,
                api_key=chave_efetiva,
                modelo=modelo,
                instrucao_extra=instrucao_extra,
                corrigir_wb=corrigir_wb,
            )
            return foto, res

        feitos = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, f) for f in candidatas]
            for fut in as_completed(futs):
                feitos += 1
                try:
                    foto, res = fut.result()
                    if res:
                        foto.ajustes_ia = arredondar_ajustes(
                            {
                                "light.exposure": res.get("exposure", 0.0),
                                "light.contrast": res.get("contrast", 0.0),
                                "light.highlights": res.get("highlights", 0.0),
                                "light.shadows": res.get("shadows", 0.0),
                                "light.whites": res.get("whites", 0.0),
                                "light.blacks": res.get("blacks", 0.0),
                                "wb_shift": res.get("wb_shift", 0.0) if corrigir_wb else 0.0,
                                "color.tint": res.get("tint", 0.0) if corrigir_wb else 0.0,
                                "color.vibrance": res.get("vibrance", 0.0),
                                "color.saturation": res.get("saturation", 0.0),
                                "effects.clarity": res.get("clarity", 0.0),
                            }
                        )
                        foto.ajustes, foto.cena, diag_ia = fundir_local_e_ia(
                            foto.ajustes_locais,
                            res,
                            peso_ia=peso_efetivo,
                            corrigir_wb=corrigir_wb,
                        )
                        if diag_ia:
                            foto.diagnostico = diag_ia
                        foto.fonte_analise = "gemini" if modo == "gemini" else "hibrido"
                except Exception as exc:
                    erros_ia += 1
                    log(f"AVISO Gemini numa foto: {exc}")
                if progresso:
                    progresso(48 + 46 * (feitos / max(1, len(candidatas))), f"Gemini AI: {feitos}/{len(candidatas)}")

    if coerencia > 0:
        suavizar_coerencia_lote(fotos, forca=coerencia)

    if progresso:
        progresso(100, "Análise concluída")

    return {
        "total": len(fotos),
        "grupos": len({f.grupo for f in fotos}),
        "usou_gemini": usar_gemini,
        "erros_ia": erros_ia,
    }
