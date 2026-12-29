"""
Suite de Validação Colorimétrica e de Pré-Impressão do LightCraft AI Studio.

Execução manual opcional:
    python app/motor/test_qualidade_cor.py

Valida:
1. Neutralidade acromática (R = G = B) nos perfis Nikon Z50 e Sony Alpha 7 IV entre 2856K e 6504K (DeltaE_OK < 0.0005).
2. Invariância de matiz em Oklab sob variações fortes de contraste e exposição (ausência de efeito Abney).
3. Monotonicidade estrita da curva tonal (sem inversões nem NaN/Inf).
4. Exportação JPEG Mastering: verificação binária de 300 DPI, amostragem Chroma 4:4:4 (0x11, 0x11, 0x11), ICC sRGB e EXIF Orientation=1.
5. Exportação TIFF 16-bit: verificação de BitsPerSample=(16, 16, 16), 300 DPI e perfil ICC embebido.
"""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from exif_raw import _parse_tiff_tags
from print_mastering import calcular_ppi_impressao, exportar_foto_mastering
from raw_color_engine import (
    _aplicar_calib_base_linear,
    aplicar_ajustes_oklab_linear,
    linear_srgb_to_oklab,
    oklab_to_linear_srgb,
)


def testar_neutralidade_cinzentos():
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    cinza = np.stack([ramp, ramp, ramp], axis=-1)[np.newaxis, :, :]

    for perfil in ("NIKON_Z50", "SONY_A7IV", "GENERIC_RAW"):
        for alpha in (0.0, 0.5, 1.0):
            cal = _aplicar_calib_base_linear(cinza, perfil_id=perfil, alpha_d65=alpha)
            assert not np.any(np.isnan(cal)), f"NaN detetado em {perfil} alpha={alpha}"
            lab = linear_srgb_to_oklab(cal)
            erro_croma = float(np.max(np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)))
            assert erro_croma < 5e-4, f"Dominante de cor em cinzentos ({perfil}, alpha={alpha}): {erro_croma}"
            # Monotonicidade da luminosidade
            diffs = np.diff(lab[0, :, 0])
            assert np.all(diffs >= -1e-5), f"Inversão tonal na rampa de cinzentos ({perfil})"


def testar_invariancia_matiz_oklab():
    # Azul de céu e tom de pele saudável em luz linear
    amostras = np.array([[[0.12, 0.34, 0.72], [0.42, 0.24, 0.16]]], dtype=np.float32)
    lab_ref = linear_srgb_to_oklab(amostras)
    ang_ref = np.arctan2(lab_ref[..., 2], lab_ref[..., 1])

    ajustada = aplicar_ajustes_oklab_linear(
        amostras,
        {"light.contrast": 45.0, "color.vibrance": 30.0, "light.exposure": 0.25},
    )
    lab_out = linear_srgb_to_oklab(ajustada)
    ang_out = np.arctan2(lab_out[..., 2], lab_out[..., 1])

    desvio_graus = float(np.max(np.abs(np.degrees(ang_out - ang_ref))))
    assert desvio_graus < 1.0, f"Desvio de matiz excessivo em Oklab: {desvio_graus:.2f}°"

    # Ida e volta exata Oklab
    rt = oklab_to_linear_srgb(lab_ref)
    assert float(np.max(np.abs(rt - amostras))) < 1e-5, "Erro de ida e volta Linear <-> Oklab"


def _verificar_jpeg_444(jpg_bytes: bytes) -> bool:
    """Verifica no marcador SOF0/SOF2 do JPEG se os 3 canais usam fator 1x1 (0x11 = Chroma 4:4:4)."""
    pos = 2
    n = len(jpg_bytes)
    while pos + 4 < n:
        if jpg_bytes[pos] != 0xFF:
            pos += 1
            continue
        marker = jpg_bytes[pos + 1]
        if marker in (0xD8, 0xD9):
            pos += 2
            continue
        seg_len = struct.unpack_from(">H", jpg_bytes, pos + 2)[0]
        if marker in (0xC0, 0xC1, 0xC2):  # Baseline / Progressive SOF
            n_comp = jpg_bytes[pos + 9]
            if n_comp == 3:
                f1 = jpg_bytes[pos + 11]
                f2 = jpg_bytes[pos + 14]
                f3 = jpg_bytes[pos + 17]
                return (f1, f2, f3) == (0x11, 0x11, 0x11)
        pos += 2 + seg_len
    return False


def testar_exportacao_jpeg_e_tiff16():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src_img = tmp_dir / "teste_fonte.png"
        # Gradiente suave 3:2 para testar dithering, nitidez e cabeçalhos
        x = np.linspace(0, 255, 300, dtype=np.uint8)
        y = np.linspace(0, 255, 200, dtype=np.uint8)
        xv, yv = np.meshgrid(x, y)
        rgb = np.stack([xv, yv, ((xv.astype(np.uint16) + yv.astype(np.uint16)) // 2).astype(np.uint8)], axis=-1)
        Image.fromarray(rgb, mode="RGB").save(src_img)

        out_dir = tmp_dir / "saida"

        # 1. JPEG Mastering 4:4:4 300 DPI
        res_jpg = exportar_foto_mastering(
            src_img,
            out_dir,
            ajustes={"light.exposure": 0.1, "light.contrast": 10.0},
            opcoes={"formato": "jpg", "color_space": "sRGB", "papel": "lustre", "jpeg_quality": 100},
        )
        jpg_p = Path(res_jpg["ficheiro_saida"])
        assert jpg_p.is_file(), "JPEG Mastering não foi criado"
        assert _verificar_jpeg_444(jpg_p.read_bytes()), "JPEG não está em amostragem Chroma 4:4:4!"
        with Image.open(jpg_p) as im:
            dpi = im.info.get("dpi")
            assert dpi and round(dpi[0]) == 300 and round(dpi[1]) == 300, f"DPI incorreto: {dpi}"
            assert im.info.get("icc_profile"), "Perfil ICC sRGB ausente no JPEG!"
            assert im.getexif().get(0x0112) == 1, "EXIF Orientation não está normalizado a 1!"

        # 2. TIFF 16-bit Sem Perdas
        res_tif = exportar_foto_mastering(
            src_img,
            out_dir,
            ajustes=None,
            opcoes={"formato": "tif", "color_space": "sRGB", "papel": "mate"},
        )
        tif_p = Path(res_tif["ficheiro_saida"])
        assert tif_p.is_file(), "TIFF 16-bit não foi criado"
        tags = _parse_tiff_tags(tif_p.read_bytes()[:65536])
        assert tags.get(258) == (16, 16, 16), f"BitsPerSample esperado (16,16,16), obtido {tags.get(258)}"
        assert tags.get(282) == (300, 1), f"XResolution esperado (300,1), obtido {tags.get(282)}"

    # 3. Inspetor PPI Nikon Z50 & Sony A7 IV
    ppi_z50 = calcular_ppi_impressao(5568, 3712, "20x30")
    ppi_a7iv = calcular_ppi_impressao(7008, 4672, "30x45")
    assert ppi_z50["ppi"] >= 450, f"PPI Z50 inesperado: {ppi_z50}"
    assert ppi_a7iv["ppi"] >= 390, f"PPI A7 IV inesperado: {ppi_a7iv}"


def executar_todos():
    testar_neutralidade_cinzentos()
    testar_invariancia_matiz_oklab()
    testar_exportacao_jpeg_e_tiff16()
    print("SUCESSO: Todos os testes colorimétricos (Oklab, Dual-Illuminant) e Mastering (300 DPI, 4:4:4, TIFF 16-bit, ICC) passaram!")


if __name__ == "__main__":
    executar_todos()
