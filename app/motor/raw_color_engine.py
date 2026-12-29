"""
Motor de Ciência de Cor RAW a 16 bits + Espaço Percetual Oklab.

Destaques técnicos:
1. Revelação RAW linear pura a 16 bits (DCB + FBDD Light + HighlightMode.Blend anti-magenta).
2. Calibração Dual-Illuminant (Tungsténio 2856K <-> Luz do Dia 6504K) interpolada
   automaticamente pelos multiplicadores de balanço de brancos do sensor, com perfis
   dedicados para Nikon Z50 (.NEF) e Sony Alpha 7 IV (.ARW/.AWR), mantendo brancos
   e cinzentos 100% neutros (soma de cada linha = 1.000000).
3. Suporte opcional a perfis Adobe DNG Camera Profile (.DCP).
4. Mapeamento tonal e cromático em espaço percetual Oklab (invariância de matiz,
   eliminando o efeito Abney em céus azuis e desvios alaranjados na pele humana)
   + Fast Guided Filter multiescala para recuperação de Sombras/Realces/Claridade sem halos.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from exif_raw import EXT_RAW, RawMetadata, construir_exif_saida, ler_metadados_foto

# ==============================================================================
# MATRIZES EXATAS DE ESPAÇOS DE COR (D65: sRGB <-> Adobe RGB 1998 <-> Oklab)
# ==============================================================================

_M_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

_M_ADOBE_TO_XYZ = np.array([
    [0.5766690429, 0.1855582379, 0.1882286462],
    [0.2973449753, 0.6273635663, 0.0752914585],
    [0.0270313614, 0.0706888525, 0.9913375368],
], dtype=np.float64)

# Normalização por linha no ponto branco [1, 1, 1] garante neutralidade exata
_M_ADOBE_TO_SRGB_64 = np.linalg.inv(_M_SRGB_TO_XYZ) @ _M_ADOBE_TO_XYZ
_M_ADOBE_TO_SRGB_64 /= _M_ADOBE_TO_SRGB_64.sum(axis=1, keepdims=True)
_M_SRGB_TO_ADOBE_64 = np.linalg.inv(_M_ADOBE_TO_SRGB_64)
_M_SRGB_TO_ADOBE_64 /= _M_SRGB_TO_ADOBE_64.sum(axis=1, keepdims=True)

M_ADOBE_TO_SRGB = _M_ADOBE_TO_SRGB_64.astype(np.float32)
M_SRGB_TO_ADOBE = _M_SRGB_TO_ADOBE_64.astype(np.float32)

# Matrizes Oklab (Björn Ottosson) com somas de linha normalizadas para a=0, b=0 exatos em R=G=B
_OKLAB_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995452, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)

_OKLAB_M1_INV = np.array([
    [ 4.0767416621, -3.3077115913,  0.2309699292],
    [-1.2684380046,  2.6097574011, -0.3413193965],
    [-0.0041960863, -0.7034186147,  1.7076147010],
], dtype=np.float32)

_OKLAB_M2 = np.array([
    [0.2104542553,  0.7936177850, -0.0040720403],
    [1.9779984951, -2.4285922050,  0.4505937099],
    [0.0259040371,  0.7827717662, -0.8086758033],
], dtype=np.float32)

_OKLAB_M2_INV = np.array([
    [1.0,  0.3963377774,  0.2158037573],
    [1.0, -0.1055613458, -0.0638541728],
    [1.0, -0.0894841775, -1.2914855480],
], dtype=np.float32)


# ==============================================================================
# PERFIS DUAL-ILLUMINANT (2856K TUNGSTÉNIO <-> 6504K LUZ DO DIA)
# Todas as linhas somam exatamente 1.000000 -> brancos e cinzentos 100% intactos!
# ==============================================================================

PERFIS_CAMARA = {
    "NIKON_Z50": {
        "nome": "Nikon Z50 (Calibração Natural Impressão)",
        "base_ev": 0.15,
        "base_vibrance": 0.06,
        "base_contrast": 0.15,
        "skin_hue_corr": 0.0,
        "matrix_d65": np.array([
            [ 1.024, -0.017, -0.007],
            [-0.011,  1.021, -0.010],
            [-0.006, -0.018,  1.024],
        ], dtype=np.float32),
        "matrix_stda": np.array([
            [ 0.992,  0.014, -0.006],
            [-0.016,  1.024, -0.008],
            [-0.004, -0.022,  1.026],
        ], dtype=np.float32),
    },
    "SONY_A7IV": {
        "nome": "Sony Alpha 7 IV (Calibração Natural Impressão)",
        "base_ev": 0.20,
        "base_vibrance": 0.08,
        "base_contrast": 0.16,
        # Suave rotação seletiva em Oklab para neutralizar pele amarelada da A7 IV
        "skin_hue_corr": 0.035,
        "matrix_d65": np.array([
            [ 1.038, -0.026, -0.012],
            [-0.021,  1.027, -0.006],
            [-0.008, -0.023,  1.031],
        ], dtype=np.float32),
        "matrix_stda": np.array([
            [ 1.012, -0.004, -0.008],
            [-0.028,  1.036, -0.008],
            [-0.006, -0.028,  1.034],
        ], dtype=np.float32),
    },
    "GENERIC_RAW": {
        "nome": "RAW Genérico Calibrado",
        "base_ev": 0.10,
        "base_vibrance": 0.04,
        "base_contrast": 0.12,
        "skin_hue_corr": 0.0,
        "matrix_d65": np.eye(3, dtype=np.float32),
        "matrix_stda": np.eye(3, dtype=np.float32),
    },
    "NEUTRAL": {
        "nome": "Linear Neutro Puro (Sem Curva de Câmara)",
        "base_ev": 0.0,
        "base_vibrance": 0.0,
        "base_contrast": 0.0,
        "skin_hue_corr": 0.0,
        "matrix_d65": None,
        "matrix_stda": None,
    },
    "STD_IMAGE": {
        "nome": "Imagem Padrão (JPEG/TIFF/PNG)",
        "base_ev": 0.0,
        "base_vibrance": 0.0,
        "base_contrast": 0.0,
        "skin_hue_corr": 0.0,
        "matrix_d65": None,
        "matrix_stda": None,
    },
}


# ==============================================================================
# CONVERSÕES LINEARES <-> sRGB / AdobeRGB <-> OKLAB
# ==============================================================================

def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Descodifica sRGB IEC 61966-2-1 [0..1] para luz linear [0..1] em float32."""
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        x <= 0.04045,
        x * np.float32(1.0 / 12.92),
        np.power((x + np.float32(0.055)) * np.float32(1.0 / 1.055), np.float32(2.4)),
    ).astype(np.float32, copy=False)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Codifica luz linear [0..1] para sRGB IEC 61966-2-1 exato em float32."""
    x = np.clip(lin, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        x <= 0.0031308,
        x * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(x, np.float32(0.0031308)), np.float32(1.0 / 2.4)) - np.float32(0.055),
    ).astype(np.float32, copy=False)


def linear_to_adobe_rgb(lin_adobe: np.ndarray) -> np.ndarray:
    """Codifica luz linear nos primários Adobe RGB (1998) com gama exato 563/256."""
    x = np.clip(lin_adobe, 0.0, 1.0).astype(np.float32, copy=False)
    return np.power(x, np.float32(256.0 / 563.0)).astype(np.float32, copy=False)


def linear_srgb_to_oklab(lin_srgb: np.ndarray) -> np.ndarray:
    """Converte luz linear sRGB (mesmo com valores fora de gamut <0 ou >1) para Oklab (L, a, b)."""
    lms = lin_srgb @ _OKLAB_M1.T
    lms_cbrt = np.cbrt(lms)  # np.cbrt suporta valores negativos de gamut largo sem gerar NaN!
    return (lms_cbrt @ _OKLAB_M2.T).astype(np.float32, copy=False)


def oklab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    """Converte Oklab (L, a, b) de volta para luz linear sRGB."""
    lms_cbrt = lab @ _OKLAB_M2_INV.T
    lms = lms_cbrt * lms_cbrt * lms_cbrt
    return (lms @ _OKLAB_M1_INV.T).astype(np.float32, copy=False)


# ==============================================================================
# INTERPOLAÇÃO DUAL-ILLUMINANT E SUPORTE OPCIONAL A PERFIS .DCP
# ==============================================================================

def estimar_alpha_e_kelvin_wb(cam_wb, day_wb) -> tuple[float, int]:
    """
    Estima o fator de interpolação Mired alpha in [0.0 (2856K Tungsténio) .. 1.0 (6504K D65)]
    e a temperatura em Kelvin a partir dos multiplicadores R/B do sensor.
    """
    try:
        r_c, b_c = float(cam_wb[0]), float(cam_wb[2])
        r_d, b_d = float(day_wb[0]), float(day_wb[2])
        if r_c <= 0 or b_c <= 0 or r_d <= 0 or b_d <= 0:
            return 1.0, 5500
        rho = (r_c / b_c) / (r_d / b_d)
        # rho ~ 1.0 -> D65 (6504K); rho ~ 0.38 -> StdA Tungsténio (2856K)
        ln_min = float(np.log(0.38))
        alpha = float(np.clip((np.log(max(rho, 0.20)) - ln_min) / (-ln_min), 0.0, 1.0))
        mired = (1.0 - alpha) * (1e6 / 2856.0) + alpha * (1e6 / 6504.0)
        kelvin = int(round(1e6 / mired))
        return alpha, kelvin
    except Exception:
        return 1.0, 5500


def carregar_matriz_dcp(dcp_path: str | Path, alpha_d65: float = 1.0) -> np.ndarray | None:
    """
    Lê ForwardMatrix1 (0xC714) e ForwardMatrix2 (0xC715) de um perfil Adobe .DCP (TIFF binário),
    converte XYZ D50 -> Linear sRGB D65 (adaptação Bradford) e normaliza cada linha para 1.0.
    """
    try:
        buf = Path(dcp_path).read_bytes()
        if len(buf) < 16 or buf[:2] not in (b"II", b"MM"):
            return None
        endian = "<" if buf[:2] == b"II" else ">"
        _, ifd_off = struct.unpack_from(endian + "HI", buf, 2)
        if ifd_off + 2 > len(buf):
            return None
        cnt = struct.unpack_from(endian + "H", buf, ifd_off)[0]
        pos = ifd_off + 2
        fms: dict[int, np.ndarray] = {}
        for _ in range(min(cnt, 300)):
            if pos + 12 > len(buf):
                break
            tag, typ, n_el, off = struct.unpack_from(endian + "HHII", buf, pos)
            pos += 12
            if tag in (0xC714, 0xC715) and typ == 10 and n_el == 9 and off + 72 <= len(buf):
                vals = []
                for k in range(9):
                    num, den = struct.unpack_from(endian + "ii", buf, off + k * 8)
                    vals.append(float(num) / float(den) if den != 0 else 0.0)
                fms[tag] = np.array(vals, dtype=np.float64).reshape(3, 3)

        if not fms:
            return None
        fm1 = fms.get(0xC714)
        fm2 = fms.get(0xC715, fm1)
        if fm1 is None:
            fm1 = fm2
        fm_xyz_d50 = (1.0 - alpha_d65) * fm1 + alpha_d65 * fm2  # type: ignore[operator]
        # XYZ D50 -> sRGB Linear D65 (matriz padrão DNG/Bradford)
        m_xyz_d50_to_srgb = np.array([
            [ 3.1338561, -1.6168667, -0.4906146],
            [-0.9787684,  1.9161415,  0.0334540],
            [ 0.0719453, -0.2289914,  1.4052427],
        ], dtype=np.float64)
        m = m_xyz_d50_to_srgb @ fm_xyz_d50
        row_sums = m.sum(axis=1, keepdims=True)
        if np.any(np.abs(row_sums) < 1e-4):
            return None
        m /= row_sums
        return m.astype(np.float32)
    except Exception:
        return None


# ==============================================================================
# FAST GUIDED FILTER MULTIESCALA (SOMBRAS, REALCES E CLARIDADE SEM HALOS)
# ==============================================================================

def _box_filter_2d(img: np.ndarray, r: int) -> np.ndarray:
    """Filtro de média 2D O(1) por somas cumulativas com padding refletido."""
    if r <= 0:
        return img
    p = np.pad(img, ((r, r), (r, r)), mode="reflect")
    # Horizontal
    cs_x = np.cumsum(p, axis=1, dtype=np.float64)
    w = 2 * r + 1
    h_out = np.empty((p.shape[0], img.shape[1]), dtype=np.float64)
    h_out[:, 0] = cs_x[:, w - 1]
    h_out[:, 1:] = cs_x[:, w:] - cs_x[:, :-w]
    h_out *= (1.0 / w)
    # Vertical
    cs_y = np.cumsum(h_out, axis=0, dtype=np.float64)
    v_out = np.empty((img.shape[0], img.shape[1]), dtype=np.float64)
    v_out[0, :] = cs_y[w - 1, :]
    v_out[1:, :] = cs_y[w:, :] - cs_y[:-w, :]
    v_out *= (1.0 / w)
    return v_out.astype(np.float32)


def fast_guided_base_layer(luma: np.ndarray, radius_frac: float = 0.022, eps: float = 0.014) -> np.ndarray:
    """
    Fast Guided Filter (He et al.): extrai o mapa de iluminação base preservando arestas
    fortes sem qualquer halo e em ~25-40 ms mesmo para sensores de 33 MP.
    """
    h, w = luma.shape
    max_dim = max(h, w)
    scale = max(1, max_dim // 640)
    if scale > 1:
        small = luma[::scale, ::scale]
    else:
        small = luma

    sh, sw = small.shape
    r = max(2, int(round(max(sh, sw) * radius_frac)))

    mean_i = _box_filter_2d(small, r)
    mean_ii = _box_filter_2d(small * small, r)
    var_i = np.maximum(np.float32(0.0), mean_ii - mean_i * mean_i)

    a = var_i / (var_i + np.float32(eps))
    b = (np.float32(1.0) - a) * mean_i

    mean_a = _box_filter_2d(a, r)
    mean_b = _box_filter_2d(b, r)

    if scale > 1:
        # Upsample bilinear rápido dos coeficientes suaves (a, b) para resolução total
        a_im = Image.fromarray(mean_a, mode="F").resize((w, h), Image.Resampling.BILINEAR)
        b_im = Image.fromarray(mean_b, mode="F").resize((w, h), Image.Resampling.BILINEAR)
        full_a = np.asarray(a_im, dtype=np.float32)
        full_b = np.asarray(b_im, dtype=np.float32)
    else:
        full_a = mean_a
        full_b = mean_b

    return np.clip(full_a * luma + full_b, 0.0, 1.0)


# ==============================================================================
# PIPELINE UNIFICADO DE AJUSTES EM OKLAB (PREVIEW == EXPORTAÇÃO 16-BIT)
# ==============================================================================

def _aplicar_calib_base_linear(
    lin_srgb: np.ndarray,
    perfil_id: str,
    alpha_d65: float = 1.0,
    dcp_path: str | None = None,
    wide_gamut: bool = False,
) -> np.ndarray:
    """
    Aplica a calibração base da câmara (Matriz Dual-Illuminant + Exposição base com shoulder
    + correção subtil de matiz de pele Sony A7 IV + curva fílmica natural base).
    """
    perfil = PERFIS_CAMARA.get(perfil_id, PERFIS_CAMARA["GENERIC_RAW"])
    x = lin_srgb.astype(np.float32, copy=True)

    # 1. Matriz linear Dual-Illuminant (ou .DCP personalizado)
    mat = carregar_matriz_dcp(dcp_path, alpha_d65) if dcp_path else None
    if mat is None and perfil["matrix_d65"] is not None:
        m_d65 = perfil["matrix_d65"]
        m_stda = perfil["matrix_stda"]
        a = np.float32(alpha_d65)
        mat = (np.float32(1.0) - a) * m_stda + a * m_d65

    if mat is not None:
        x = (x @ mat.T).astype(np.float32, copy=False)

    # 2. Exposição base da câmara com ombro racional protetor do ponto branco
    base_ev = float(perfil["base_ev"])
    if abs(base_ev) > 1e-4:
        g = np.float32(2.0 ** base_ev)
        pos = np.maximum(x, np.float32(0.0))
        x = ((g * pos) / (np.float32(1.0) + (g - np.float32(1.0)) * np.minimum(pos, np.float32(1.0)))).astype(
            np.float32, copy=False
        )

    # 3. Calibração percetual base em Oklab (tons de pele, vibrância natural e curva tonal base)
    base_vib = float(perfil["base_vibrance"])
    base_con = float(perfil["base_contrast"])
    skin_corr = float(perfil["skin_hue_corr"])

    if base_vib > 1e-4 or base_con > 1e-4 or abs(skin_corr) > 1e-4:
        lab = linear_srgb_to_oklab(np.maximum(x, np.float32(0.0)))
        L = lab[..., 0]
        ca = lab[..., 1]
        cb = lab[..., 2]

        # Rotação seletiva suave nos tons de pele da Sony A7 IV (retira amarelo-esverdeado excessivo)
        if abs(skin_corr) > 1e-4:
            chroma = np.sqrt(ca * ca + cb * cb) + np.float32(1e-6)
            # Zona de pele humana em Oklab: a > 0, b > 0, b ligeiramente superior a a
            cos_h = ca / chroma
            sin_h = cb / chroma
            # Peso gaussiano centrado em ~52° (pele amarelada) com largura estreita
            ang = np.arctan2(cb, ca)
            skin_w = np.exp(-0.5 * ((ang - np.float32(0.92)) / np.float32(0.32)) ** 2) * np.clip(chroma / 0.04, 0.0, 1.0)
            # Roda suavemente o ângulo (-skin_corr radianos) para tom de pele natural saudável
            theta = -np.float32(skin_corr) * skin_w
            ct = np.cos(theta)
            st = np.sin(theta)
            ca_new = ca * ct - cb * st
            cb_new = ca * st + cb * ct
            ca, cb = ca_new, cb_new

        # Vibrância base com proteção de pele e cores já saturadas
        if base_vib > 1e-4:
            chroma = np.sqrt(ca * ca + cb * cb)
            norm_c = np.clip(chroma / np.float32(0.22), 0.0, 1.0)
            is_warm = (ca > 0.005) & (cb > 0.005)
            skin_guard = np.where(is_warm, np.float32(0.45), np.float32(1.0))
            scale_c = np.float32(1.0) + np.float32(base_vib) * (np.float32(1.0) - norm_c) * skin_guard
            ca = ca * scale_c
            cb = cb * scale_c

        # Curva tonal sigmoidal suave em Oklab L (mantém sombras abertas para papel Dmax!)
        if base_con > 1e-4:
            k = np.float32(base_con * 0.115)
            two_pi = np.float32(2.0 * np.pi)
            Lc = np.clip(L, 0.0, 1.0)
            L = np.clip(Lc - k * np.sin(two_pi * Lc), 0.0, 1.0)

        lab[..., 0] = L
        lab[..., 1] = ca
        lab[..., 2] = cb
        x = oklab_to_linear_srgb(lab)

    lo_bound = -0.25 if wide_gamut else 0.0
    return np.clip(x, lo_bound, 1.0).astype(np.float32, copy=False)


def aplicar_ajustes_oklab_linear(
    lin_base_srgb: np.ndarray,
    ajustes: dict[str, float] | None = None,
    wide_gamut: bool = False,
) -> np.ndarray:
    """
    Aplica os 11 controlos do LightCraft AI Studio sobre uma imagem em luz linear sRGB,
    operando em espaço percetual Oklab + Fast Guided Filter (zero desvios de matiz, zero halos).
    Quando todos os ajustes são 0, devolve `lin_base_srgb` inalterado!
    """
    if not ajustes:
        return lin_base_srgb

    exposure = float(ajustes.get("light.exposure", 0.0) or 0.0)
    contrast = float(ajustes.get("light.contrast", 0.0) or 0.0) / 100.0
    highlights = float(ajustes.get("light.highlights", 0.0) or 0.0) / 100.0
    shadows = float(ajustes.get("light.shadows", 0.0) or 0.0) / 100.0
    whites = float(ajustes.get("light.whites", 0.0) or 0.0) / 100.0
    blacks = float(ajustes.get("light.blacks", 0.0) or 0.0) / 100.0
    wb_shift = float(ajustes.get("wb_shift", 0.0) or 0.0) / 100.0
    tint = float(ajustes.get("color.tint", 0.0) or 0.0) / 100.0
    vibrance = float(ajustes.get("color.vibrance", 0.0) or 0.0) / 100.0
    saturation = float(ajustes.get("color.saturation", 0.0) or 0.0) / 100.0
    clarity = float(ajustes.get("effects.clarity", 0.0) or 0.0) / 100.0
    dehaze = float(ajustes.get("effects.dehaze", 0.0) or 0.0) / 100.0
    vignette = float(ajustes.get("effects.vignette", 0.0) or 0.0) / 100.0

    if all(
        abs(v) < 1e-4
        for v in (
            exposure, contrast, highlights, shadows, whites, blacks,
            wb_shift, tint, vibrance, saturation, clarity, dehaze, vignette,
        )
    ):
        return lin_base_srgb

    x = lin_base_srgb.astype(np.float32, copy=True)

    # 1. Ajuste fino de Balanço de Brancos (preservando luminância média)
    if abs(wb_shift) > 1e-4 or abs(tint) > 1e-4:
        r_g = max(0.45, 1.0 + 0.22 * wb_shift + 0.07 * tint)
        g_g = max(0.45, 1.0 - 0.11 * tint)
        b_g = max(0.45, 1.0 - 0.22 * wb_shift + 0.07 * tint)
        # Normaliza ganhos pela luminância Rec.709 para não alterar a exposição global
        norm_y = 0.2126 * r_g + 0.7152 * g_g + 0.0722 * b_g
        x[..., 0] *= np.float32(r_g / norm_y)
        x[..., 1] *= np.float32(g_g / norm_y)
        x[..., 2] *= np.float32(b_g / norm_y)

    # 2. Exposição em luz linear com compressão suave de altas-luzes (roll-off fílmico)
    if abs(exposure) > 1e-4:
        gain = np.float32(2.0 ** np.clip(exposure, -4.0, 4.0))
        x *= gain
        # Ombro fílmico suave acima de 0.82 para proteger nuvens e peles claras
        hi_mask = x > np.float32(0.82)
        if np.any(hi_mask):
            over = x[hi_mask] - np.float32(0.82)
            x[hi_mask] = np.float32(0.82) + np.float32(0.18) * (over / (over + np.float32(0.18)))

    # 2b. Vinheta Ótica em luz linear (+ corrige cantos escuros da lente; - cria vinheta suave de retrato)
    if abs(vignette) > 1e-4:
        vh, vw = x.shape[:2]
        yy = np.linspace(-1.0, 1.0, vh, dtype=np.float32)[:, np.newaxis]
        xx = np.linspace(-1.0, 1.0, vw, dtype=np.float32)[np.newaxis, :]
        r2 = (xx * xx + yy * yy) * np.float32(0.5)
        vig_gain = np.maximum(np.float32(0.15), np.float32(1.0) + np.float32(vignette * 0.48) * np.power(r2, np.float32(1.35)))
        x *= vig_gain[..., np.newaxis]

    np.maximum(x, np.float32(0.0), out=x)

    # 3. Converter para espaço percetual Oklab (L in [0..1], a, b)
    lab = linear_srgb_to_oklab(x)
    del x
    L = np.clip(lab[..., 0], 0.0, 1.0)
    ca = lab[..., 1]
    cb = lab[..., 2]

    # 4. Recuperação Local de Sombras, Realces, Claridade e Dehaze via Fast Guided Filter (zero halos!)
    need_guided = abs(shadows) > 1e-4 or abs(highlights) > 1e-4 or abs(clarity) > 1e-4 or abs(dehaze) > 1e-4
    if need_guided:
        base_L = fast_guided_base_layer(L)
        detail_L = L - base_L

        if abs(dehaze) > 1e-4:
            if dehaze > 0:
                dh = np.float32(dehaze)
                base_L = np.clip((base_L - dh * np.float32(0.20) * (base_L * base_L)) / (np.float32(1.0) - dh * np.float32(0.14)), 0.0, 1.0)
                dh_c = np.float32(1.0) + dh * np.float32(0.20) * base_L
                ca = ca * dh_c
                cb = cb * dh_c
            else:
                dh = np.float32(-dehaze)
                base_L = np.clip(base_L + dh * np.float32(0.16) * (np.float32(1.0) - base_L), 0.0, 1.0)

        if abs(shadows) > 1e-4:
            sh_w = np.power(np.clip(1.0 - base_L, 0.0, 1.0), np.float32(1.75))
            base_L = base_L + np.float32(shadows * 0.24) * sh_w

        if abs(highlights) > 1e-4:
            hi_w = np.power(np.clip((base_L - 0.35) / 0.65, 0.0, 1.0), np.float32(1.65))
            base_L = base_L + np.float32(highlights * 0.23) * hi_w

        if abs(clarity) > 1e-4:
            mid_w = np.float32(1.0) - np.abs(np.float32(2.0) * base_L - np.float32(1.0))
            detail_L = detail_L * (np.float32(1.0) + np.float32(clarity * 0.70) * mid_w)

        L = np.clip(base_L + detail_L, 0.0, 1.0)

    # 5. Brancos e Pretos (ancoragem suave das extremidades sem esmagar papel Dmax)
    if abs(whites) > 1e-4:
        wh_w = np.power(np.clip((L - 0.65) / 0.35, 0.0, 1.0), np.float32(1.4))
        L = np.clip(L + np.float32(whites * 0.14) * wh_w, 0.0, 1.0)

    if abs(blacks) > 1e-4:
        bl_w = np.power(np.clip((0.35 - L) / 0.35, 0.0, 1.0), np.float32(1.4))
        L = np.clip(L + np.float32(blacks * 0.13) * bl_w, 0.0, 1.0)

    # 6. Contraste Sigmoidal em Oklab L (mantém matiz h=atan2(b,a) 100% constante!)
    if abs(contrast) > 1e-4:
        k = np.float32(contrast * 0.048)
        two_pi = np.float32(2.0 * np.pi)
        L = np.clip(L - k * np.sin(two_pi * L), 0.0, 1.0)

    # 7. Vibrance (adaptativa com proteção de pele) e Saturação (pura escala de croma Oklab C)
    if abs(vibrance) > 1e-4 or abs(saturation) > 1e-4:
        chroma = np.sqrt(ca * ca + cb * cb)
        norm_c = np.clip(chroma / np.float32(0.22), 0.0, 1.0)
        is_skin = (ca > 0.005) & (cb > 0.005)
        skin_guard = np.where(is_skin & (vibrance > 0), np.float32(0.50), np.float32(1.0))
        vib_term = np.float32(vibrance * 0.65) * (np.float32(1.0) - norm_c) * skin_guard
        sat_term = np.float32(saturation * 0.70)
        c_factor = np.maximum(np.float32(0.0), np.float32(1.0) + sat_term + vib_term)
        ca = ca * c_factor
        cb = cb * c_factor

    lab[..., 0] = L
    lab[..., 1] = ca
    lab[..., 2] = cb
    out_lin = oklab_to_linear_srgb(lab)
    lo_bound = -0.25 if wide_gamut else 0.0
    return np.clip(out_lin, lo_bound, 1.0).astype(np.float32, copy=False)


def aplicar_ajustes_oklab_srgb(img_srgb: Image.Image, ajustes: dict[str, float] | None) -> Image.Image:
    """
    Aplica exatamente o mesmo pipeline Oklab + Fast Guided Filter + Geometria sobre uma miniatura
    já na base calibrada da câmara (para paridade visual 1:1 entre Preview Web e Impressão).
    """
    im_geom = aplicar_geometria_pil(img_srgb.convert("RGB"), ajustes)
    arr = np.asarray(im_geom, dtype=np.float32) * np.float32(1.0 / 255.0)
    lin = srgb_to_linear(arr)
    lin_adj = aplicar_ajustes_oklab_linear(lin, ajustes)
    srgb_out = linear_to_srgb(lin_adj)
    u8 = np.clip(np.rint(srgb_out * 255.0), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


# ==============================================================================
# GEOMETRIA NÃO-DESTRUTIVA (ROTAÇÃO 90°, NIVELAR HORIZONTE E RECORTE DE PAPEL)
# ==============================================================================

ASPECT_RATIOS = {
    "original": 0.0,
    "3:2": 3.0 / 2.0,
    "4:3": 4.0 / 3.0,      # 15x20 cm / 30x40 cm
    "a4": 29.7 / 21.0,     # A4 / A3
    "5:4": 5.0 / 4.0,      # 20x25 cm / 40x50 cm
    "1:1": 1.0,            # Quadrado
    "16:9": 16.0 / 9.0,    # Panorâmico
}


def _calcular_caixa_recorte(w: int, h: int, ajustes: dict | None) -> tuple[int, int, int, int]:
    """Calcula a janela (x0, y0, crop_w, crop_h) para proporção de papel, zoom e enquadramento."""
    if not ajustes or w < 8 or h < 8:
        return 0, 0, w, h

    aspect_key = str(ajustes.get("geom.aspect", "original") or "original")
    zoom = float(np.clip(float(ajustes.get("geom.zoom", 1.0) or 1.0), 1.0, 2.5))
    pan_x = float(np.clip(float(ajustes.get("geom.pan_x", 0.0) or 0.0), -1.0, 1.0))
    pan_y = float(np.clip(float(ajustes.get("geom.pan_y", 0.0) or 0.0), -1.0, 1.0))

    base_r = ASPECT_RATIOS.get(aspect_key, 0.0)
    if base_r <= 0.0:
        box_w, box_h = float(w), float(h)
    else:
        target_r = base_r if w >= h else (1.0 / base_r)
        if (w / float(h)) > target_r:
            box_h = float(h)
            box_w = box_h * target_r
        else:
            box_w = float(w)
            box_h = box_w / target_r

    crop_w = max(8, min(w, int(round(box_w / zoom))))
    crop_h = max(8, min(h, int(round(box_h / zoom))))

    slack_x = max(0, w - crop_w)
    slack_y = max(0, h - crop_h)
    x0 = max(0, min(slack_x, int(round(slack_x * 0.5 * (1.0 + pan_x)))))
    y0 = max(0, min(slack_y, int(round(slack_y * 0.5 * (1.0 + pan_y)))))
    return x0, y0, crop_w, crop_h


def calcular_dimensoes_pos_geometria(largura: int, altura: int, ajustes: dict | None) -> tuple[int, int]:
    """Devolve as dimensões reais em píxeis (W, H) após rotação, nivelamento e recorte."""
    if largura <= 0 or altura <= 0 or not ajustes:
        return largura, altura
    w, h = int(largura), int(altura)
    rot90 = int(round(float(ajustes.get("geom.rotate_90", 0) or 0))) % 360
    if rot90 in (90, 270):
        w, h = h, w

    deg = float(np.clip(float(ajustes.get("geom.straighten", 0.0) or 0.0), -15.0, 15.0))
    if abs(deg) > 0.02:
        th = abs(deg) * np.pi / 180.0
        ct, st = float(np.cos(th)), float(np.sin(th))
        s = min(w / (w * ct + h * st), h / (w * st + h * ct))
        w = max(8, int(np.floor(w * s)))
        h = max(8, int(np.floor(h * s)))

    _, _, cw, ch = _calcular_caixa_recorte(w, h, ajustes)
    return cw, ch


def tem_geometria_ativa(ajustes: dict | None) -> bool:
    if not ajustes:
        return False
    rot90 = int(round(float(ajustes.get("geom.rotate_90", 0) or 0))) % 360
    deg = float(ajustes.get("geom.straighten", 0.0) or 0.0)
    asp = str(ajustes.get("geom.aspect", "original") or "original")
    zoom = float(ajustes.get("geom.zoom", 1.0) or 1.0)
    return rot90 != 0 or abs(deg) > 0.02 or (asp != "original" and asp != "") or zoom > 1.005


def aplicar_geometria_pil(im: Image.Image, ajustes: dict | None) -> Image.Image:
    """Aplica rotação 90°, nivelamento de horizonte inscrito (sem cantos pretos) e recorte numa imagem Pillow."""
    if not tem_geometria_ativa(ajustes):
        return im
    assert ajustes is not None

    out = im
    rot90 = int(round(float(ajustes.get("geom.rotate_90", 0) or 0))) % 360
    if rot90 == 90:
        out = out.transpose(Image.Transpose.ROTATE_270)  # 90° sentido horário
    elif rot90 == 180:
        out = out.transpose(Image.Transpose.ROTATE_180)
    elif rot90 == 270:
        out = out.transpose(Image.Transpose.ROTATE_90)   # 90° sentido anti-horário

    deg = float(np.clip(float(ajustes.get("geom.straighten", 0.0) or 0.0), -15.0, 15.0))
    if abs(deg) > 0.02:
        w, h = out.size
        out = out.rotate(-deg, resample=Image.Resampling.BICUBIC, expand=False)
        th = abs(deg) * np.pi / 180.0
        ct, st = float(np.cos(th)), float(np.sin(th))
        s = min(w / (w * ct + h * st), h / (w * st + h * ct))
        cw, ch = max(8, int(np.floor(w * s))), max(8, int(np.floor(h * s)))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        out = out.crop((x0, y0, x0 + cw, y0 + ch))

    w, h = out.size
    x0, y0, cw, ch = _calcular_caixa_recorte(w, h, ajustes)
    if (x0, y0, cw, ch) != (0, 0, w, h):
        out = out.crop((x0, y0, x0 + cw, y0 + ch))
    return out


def aplicar_geometria_float(arr: np.ndarray, ajustes: dict | None) -> np.ndarray:
    """Aplica exatamente a mesma geometria a uma matriz float32 (H, W, 3) a 16-bit/32-bit sem perda."""
    if not tem_geometria_ativa(ajustes):
        return arr
    assert ajustes is not None

    out = arr
    rot90 = int(round(float(ajustes.get("geom.rotate_90", 0) or 0))) % 360
    if rot90 == 90:
        out = np.rot90(out, k=-1, axes=(0, 1))
    elif rot90 == 180:
        out = np.rot90(out, k=2, axes=(0, 1))
    elif rot90 == 270:
        out = np.rot90(out, k=1, axes=(0, 1))

    deg = float(np.clip(float(ajustes.get("geom.straighten", 0.0) or 0.0), -15.0, 15.0))
    if abs(deg) > 0.02:
        h, w = out.shape[:2]
        chs = [
            np.asarray(
                Image.fromarray(np.ascontiguousarray(out[..., c]), mode="F").rotate(
                    -deg, resample=Image.Resampling.BICUBIC, expand=False
                ),
                dtype=np.float32,
            )
            for c in range(3)
        ]
        out = np.stack(chs, axis=-1)
        th = abs(deg) * np.pi / 180.0
        ct, st = float(np.cos(th)), float(np.sin(th))
        s = min(w / (w * ct + h * st), h / (w * st + h * ct))
        cw, ch = max(8, int(np.floor(w * s))), max(8, int(np.floor(h * s)))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        out = out[y0 : y0 + ch, x0 : x0 + cw]

    h, w = out.shape[:2]
    x0, y0, cw, ch = _calcular_caixa_recorte(w, h, ajustes)
    if (x0, y0, cw, ch) != (0, 0, w, h):
        out = out[y0 : y0 + ch, x0 : x0 + cw]
    return np.ascontiguousarray(out, dtype=np.float32)


def calcular_wb_contagotas(
    thumb_base_path: Path,
    norm_x: float,
    norm_y: float,
    ajustes_atuais: dict | None = None,
) -> dict:
    """
    Amostra uma vizinhança 9x9 na imagem base (após geometria, antes de WB extra)
    e resolve analiticamente wb_shift e color.tint para tornar o ponto 100% neutro (R = G = B).
    """
    with Image.open(thumb_base_path) as im:
        im_g = aplicar_geometria_pil(im.convert("RGB"), ajustes_atuais)
        arr = np.asarray(im_g, dtype=np.float32) * np.float32(1.0 / 255.0)

    h, w = arr.shape[:2]
    cx = int(round(np.clip(norm_x, 0.0, 1.0) * (w - 1)))
    cy = int(round(np.clip(norm_y, 0.0, 1.0) * (h - 1)))
    patch = arr[max(0, cy - 4) : min(h, cy + 5), max(0, cx - 4) : min(w, cx + 5)]
    lin_p = srgb_to_linear(patch)

    r_m = float(np.mean(lin_p[..., 0]))
    g_m = float(np.mean(lin_p[..., 1]))
    b_m = float(np.mean(lin_p[..., 2]))

    if max(r_m, g_m, b_m) >= 0.97:
        return {"erro": "Esse ponto está demasiado queimado (branco saturado). Clica num cinzento ou branco com detalhe."}
    if min(r_m, g_m, b_m) <= 0.004:
        return {"erro": "Esse ponto é demasiado escuro para medir o balanço de brancos."}

    # Inversão analítica exata dos ganhos lineares de wb_shift e color.tint
    mu = (2.0 * r_m * b_m) / max(1e-6, r_m + b_m)
    m = (g_m - mu) / max(1e-6, 0.07 * mu + 0.11 * g_m)
    t = ((b_m - r_m) * (1.0 + 0.07 * m)) / max(1e-6, 0.22 * (r_m + b_m))

    wb_shift = round(float(np.clip(t * 100.0, -60.0, 60.0)), 1)
    tint = round(float(np.clip(m * 100.0, -50.0, 50.0)), 1)
    return {"ok": True, "wb_shift": wb_shift, "color.tint": tint}


# ==============================================================================
# DESCODIFICAÇÃO RAW 16-BIT COMPLETA E PREVIEW CALIBRADO RÁPIDO
# ==============================================================================

def carregar_imagem_linear_calibrada(
    path: Path,
    camera_override: str = "AUTO",
    color_space: str = "sRGB",
    half_size: bool = False,
    dcp_path: str | None = None,
) -> tuple[np.ndarray, RawMetadata, bytes | None, int]:
    """
    Lê um ficheiro RAW (.NEF / .ARW / .AWR / ...) ou imagem padrão (JPEG/TIFF/PNG),
    aplica a calibração base Dual-Illuminant da câmara em 16-bit/float32 linear,
    e devolve:
        (lin_srgb_float32, metadata, exif_bytes, kelvin_estimado)
    Nota: `lin_srgb_float32` usa primários lineares sRGB (mesmo que `color_space == "AdobeRGB"`,
    preservando gamut para conversão final exata via M_SRGB_TO_ADOBE no mastering).
    """
    meta = ler_metadados_foto(path)
    ext = path.suffix.lower()

    if ext not in EXT_RAW:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            meta.width, meta.height = im.size
            arr = np.asarray(im, dtype=np.float32) * np.float32(1.0 / 255.0)
        lin = srgb_to_linear(arr)
        exif_bytes = None if half_size else construir_exif_saida(meta, color_space=color_space, src_path=path)
        return lin, meta, exif_bytes, 5500

    import rawpy  # type: ignore

    perfil_id = meta.camera_profile_id if camera_override == "AUTO" else camera_override
    usar_adobe_raw = color_space == "AdobeRGB"

    with rawpy.imread(str(path)) as raw:
        try:
            sz = raw.sizes
            meta.width = int(getattr(sz, "width", 0) or meta.width)
            meta.height = int(getattr(sz, "height", 0) or meta.height)
        except Exception:
            pass

        alpha_d65, kelvin = estimar_alpha_e_kelvin_wb(
            getattr(raw, "camera_whitebalance", [2.0, 1.0, 1.5, 1.0]),
            getattr(raw, "daylight_whitebalance", [2.0, 1.0, 1.5, 1.0]),
        )
        exif_bytes = None if half_size else construir_exif_saida(meta, raw_obj=raw, color_space=color_space)

        common_kw = dict(
            use_camera_wb=True,
            no_auto_bright=True,
            output_color=rawpy.ColorSpace.Adobe if usar_adobe_raw else rawpy.ColorSpace.sRGB,
            gamma=(1.0, 1.0),
            output_bps=16,
            highlight_mode=rawpy.HighlightMode.Blend,
        )

        if half_size:
            rgb16 = raw.postprocess(half_size=True, **common_kw)
        else:
            try:
                rgb16 = raw.postprocess(
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.DCB,
                    dcb_iterations=2,
                    dcb_enhance=True,
                    fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Light,
                    **common_kw,
                )
            except Exception:
                rgb16 = raw.postprocess(
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                    **common_kw,
                )

    lin = rgb16.astype(np.float32) * np.float32(1.0 / 65535.0)
    del rgb16

    if usar_adobe_raw:
        # Transporta Adobe RGB linear -> sRGB linear sem cortar negativos (preserva gamut esmeralda/ciano!)
        lin = (lin @ M_ADOBE_TO_SRGB.T).astype(np.float32, copy=False)

    lin_cal = _aplicar_calib_base_linear(
        lin,
        perfil_id=perfil_id,
        alpha_d65=alpha_d65,
        dcp_path=dcp_path,
        wide_gamut=usar_adobe_raw,
    )
    if half_size:
        meta.height, meta.width = int(lin_cal.shape[0] * 2), int(lin_cal.shape[1] * 2)
    else:
        meta.height, meta.width = int(lin_cal.shape[0]), int(lin_cal.shape[1])
    return lin_cal, meta, exif_bytes, kelvin


def revelar_raw_base_preview(
    path: Path,
    max_lado: int = 1280,
    camera_override: str = "AUTO",
) -> tuple[Image.Image, RawMetadata, int]:
    """
    Revela rapidamente (`half_size=True`) a base RAW calibrada da Nikon Z50 / Sony A7 IV
    para análise fiel de exposição/cor e pré-visualização Antes/Depois sem vícios do JPEG da câmara.
    """
    lin_cal, meta, _, kelvin = carregar_imagem_linear_calibrada(
        path,
        camera_override=camera_override,
        color_space="sRGB",
        half_size=True,
    )
    srgb = linear_to_srgb(lin_cal)
    u8 = np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    if max(im.size) > max_lado:
        im.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
    return im, meta, kelvin
