"""
Leitor e escritor puro-Python de metadados TIFF / EXIF para ficheiros RAW
(.NEF Nikon Z50, .ARW/.AWR Sony Alpha 7 IV, .DNG, .CR2, etc.) e imagens padrão.

Extrai:
- Marca, Modelo e identificação automática do perfil colorimétrico (NIKON_Z50 / SONY_A7IV)
- Objetiva (LensModel), Distância Focal (mm), Abertura (f/), Velocidade, ISO real
- Data/Hora real de disparo (DateTimeOriginal) para agrupamento cronológico exato
- Construção limpa de bytes EXIF para JPEG/TIFF com Orientation = 1 (evita dupla rotação)
"""

from __future__ import annotations

import io
import os
import struct
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.TiffImagePlugin import IFDRational

EXT_STD = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
EXT_RAW = {
    ".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".awr", ".srf", ".sr2",
    ".raf", ".orf", ".rw2", ".pef", ".gpr", ".iiq", ".srw", ".3fr",
}
EXT_TODAS = EXT_STD | EXT_RAW


@dataclass
class RawMetadata:
    make: str = ""
    model: str = ""
    lens_model: str = ""
    iso: int = 0
    exposure_time: float = 0.0
    shutter_str: str = ""
    f_number: float = 0.0
    focal_length: float = 0.0
    focal_35mm: int = 0
    datetime_str: str = ""
    timestamp: float = 0.0
    orientation: int = 1
    artist: str = ""
    copyright_str: str = ""
    width: int = 0
    height: int = 0
    camera_profile_id: str = "GENERIC_RAW"
    camera_label: str = ""
    camera_badge: str = ""

    def to_dict(self) -> dict:
        return {
            "make": self.make,
            "model": self.model,
            "lens_model": self.lens_model,
            "iso": self.iso,
            "exposure_time": self.exposure_time,
            "shutter_str": self.shutter_str,
            "f_number": self.f_number,
            "focal_length": self.focal_length,
            "focal_35mm": self.focal_35mm,
            "datetime_str": self.datetime_str,
            "timestamp": self.timestamp,
            "orientation": self.orientation,
            "width": self.width,
            "height": self.height,
            "camera_profile_id": self.camera_profile_id,
            "camera_label": self.camera_label,
            "camera_badge": self.camera_badge,
        }


def identificar_perfil_camara(make: str, model: str, ext: str) -> tuple[str, str]:
    """Identifica o perfil de calibração dedicado para Nikon Z50 e Sony Alpha 7 IV."""
    mk = (make or "").upper()
    md = (model or "").upper()
    ex = (ext or "").lower()

    if "ILCE-7M4" in md or "A7M4" in md or "ALPHA 7 IV" in md:
        return "SONY_A7IV", "Sony Alpha 7 IV"
    if "Z 50" in md or "Z50" in md:
        return "NIKON_Z50", "Nikon Z50"

    if "SONY" in mk or "ILCE" in md or ex in (".arw", ".awr", ".srf", ".sr2"):
        lbl = model.strip() if model.strip() else "Sony Alpha (ARW)"
        return "SONY_A7IV", lbl
    if "NIKON" in mk or ex in (".nef", ".nrw"):
        lbl = model.strip() if model.strip() else "Nikon Z / NEF"
        return "NIKON_Z50", lbl

    if ex in EXT_RAW:
        return "GENERIC_RAW", (model.strip() or f"RAW {ex.upper().lstrip('.')}")
    return "STD_IMAGE", (model.strip() or ex.upper().lstrip("."))


def _formatar_velocidade(exp_s: float) -> str:
    if exp_s <= 0:
        return ""
    if exp_s < 0.4:
        denom = int(round(1.0 / exp_s))
        if denom >= 2:
            return f"1/{denom}s"
    if exp_s >= 1.0 and abs(exp_s - round(exp_s)) < 0.05:
        return f"{int(round(exp_s))}s"
    return f"{exp_s:.1f}s"


def _montar_badge_tecnico(meta: RawMetadata) -> str:
    partes = []
    if meta.camera_label:
        partes.append(meta.camera_label)
    if meta.focal_length > 0:
        fl_txt = f"{int(round(meta.focal_length))}mm" if abs(meta.focal_length - round(meta.focal_length)) < 0.1 else f"{meta.focal_length:.1f}mm"
        partes.append(fl_txt)
    if meta.f_number > 0:
        partes.append(f"f/{meta.f_number:.1f}".replace(".0", ""))
    if meta.shutter_str:
        partes.append(meta.shutter_str)
    if meta.iso > 0:
        partes.append(f"ISO {meta.iso}")
    return " · ".join(partes)


def _extrair_bloco_tiff(buf: bytes) -> bytes | None:
    """Devolve o bloco TIFF a partir do início do ficheiro (RAW/TIFF) ou segmento APP1 de um JPEG."""
    if len(buf) < 16:
        return None
    if buf[:2] in (b"II", b"MM"):
        return buf
    # Caso JPEG: procurar marcador APP1 (FF E1) com assinatura Exif\x00\x00
    if buf[:2] == b"\xff\xd8":
        pos = 2
        n = len(buf)
        while pos + 4 <= n:
            if buf[pos] != 0xFF:
                break
            marker = buf[pos + 1]
            if marker == 0xDA:  # SOS (início dos dados comprimidos)
                break
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                pos += 2
                continue
            seg_len = struct.unpack_from(">H", buf, pos + 2)[0]
            if seg_len < 2 or pos + 2 + seg_len > n:
                break
            if marker == 0xE1 and seg_len >= 14 and buf[pos + 4 : pos + 10] == b"Exif\x00\x00":
                return buf[pos + 10 : pos + 2 + seg_len]
            pos += 2 + seg_len
    return None


def _parse_tiff_tags(tiff_buf: bytes) -> dict[int, object]:
    """Analisa IFD0 e ExifIFD (0x8769) num bloco TIFF binário."""
    out: dict[int, object] = {}
    if len(tiff_buf) < 12:
        return out

    bo = tiff_buf[:2]
    if bo == b"II":
        endian = "<"
    elif bo == b"MM":
        endian = ">"
    else:
        return out

    magic, ifd0_off = struct.unpack_from(endian + "HI", tiff_buf, 2)
    # 42 = TIFF/NEF/ARW/DNG/CR2; 85 = Panasonic RW2; 0x4F52/0x5352 = Olympus ORF
    if magic not in (42, 85, 0x4F52, 0x5352):
        return out

    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}

    def read_ifd(offset: int) -> dict[int, object]:
        tags: dict[int, object] = {}
        if offset < 0 or offset + 2 > len(tiff_buf):
            return tags
        count = struct.unpack_from(endian + "H", tiff_buf, offset)[0]
        pos = offset + 2
        for _ in range(min(count, 250)):
            if pos + 12 > len(tiff_buf):
                break
            tag, typ, cnt = struct.unpack_from(endian + "HHI", tiff_buf, pos)
            raw4 = tiff_buf[pos + 8 : pos + 12]
            pos += 12

            unit = type_sizes.get(typ)
            if not unit or cnt <= 0 or cnt > 65536:
                continue
            nbytes = unit * cnt
            if nbytes <= 4:
                data = raw4[:nbytes]
            else:
                val_off = struct.unpack_from(endian + "I", raw4)[0]
                if val_off + nbytes > len(tiff_buf):
                    continue
                data = tiff_buf[val_off : val_off + nbytes]

            try:
                if typ == 2:  # ASCII
                    s = data.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                    if s:
                        tags[tag] = s
                elif typ == 3:  # SHORT
                    vals = struct.unpack_from(endian + f"{cnt}H", data)
                    tags[tag] = vals[0] if cnt == 1 else vals
                elif typ == 4:  # LONG
                    vals = struct.unpack_from(endian + f"{cnt}I", data)
                    tags[tag] = vals[0] if cnt == 1 else vals
                elif typ == 9:  # SLONG
                    vals = struct.unpack_from(endian + f"{cnt}i", data)
                    tags[tag] = vals[0] if cnt == 1 else vals
                elif typ == 5:  # RATIONAL
                    num, den = struct.unpack_from(endian + "II", data)
                    tags[tag] = (num, den)
                elif typ == 10:  # SRATIONAL
                    num, den = struct.unpack_from(endian + "ii", data)
                    tags[tag] = (num, den)
            except Exception:
                continue
        return tags

    ifd0 = read_ifd(ifd0_off)
    out.update(ifd0)

    exif_ptr = ifd0.get(0x8769)
    if isinstance(exif_ptr, int):
        exif_tags = read_ifd(exif_ptr)
        out.update(exif_tags)

    return out


def _rational_to_float(val: object) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        if den != 0:
            return float(num) / float(den)
    elif isinstance(val, (int, float)):
        return float(val)
    return 0.0


def ler_metadados_foto(path: Path) -> RawMetadata:
    """Lê metadados completos de qualquer ficheiro RAW (.NEF/.ARW/.AWR/...) ou JPEG/TIFF."""
    meta = RawMetadata()
    ext = path.suffix.lower()

    try:
        with open(path, "rb") as f:
            head = f.read(524288)  # 512 KB cobrem IFD0 e ExifIFD de NEF, ARW e JPEG
        tiff_blk = _extrair_bloco_tiff(head)
        tags = _parse_tiff_tags(tiff_blk) if tiff_blk else {}
    except Exception:
        tags = {}

    if isinstance(tags.get(0x010F), str):
        meta.make = str(tags[0x010F]).strip()
    if isinstance(tags.get(0x0110), str):
        meta.model = str(tags[0x0110]).strip()
    if isinstance(tags.get(0xA434), str):
        meta.lens_model = str(tags[0xA434]).strip()
    if isinstance(tags.get(0x013B), str):
        meta.artist = str(tags[0x013B]).strip()
    if isinstance(tags.get(0x8298), str):
        meta.copyright_str = str(tags[0x8298]).strip()

    ori = tags.get(0x0112)
    if isinstance(ori, int) and 1 <= ori <= 8:
        meta.orientation = ori

    # ISO (ISOSpeedRatings 0x8827 ou RecommendedExposureIndex 0x8832 em Sony A7 IV)
    iso_val = tags.get(0x8827)
    if isinstance(iso_val, tuple) and iso_val:
        iso_val = iso_val[0]
    rei_val = tags.get(0x8832)
    if isinstance(iso_val, int) and 0 < iso_val < 65535:
        meta.iso = iso_val
    elif isinstance(rei_val, int) and rei_val > 0:
        meta.iso = rei_val
    elif isinstance(iso_val, int) and iso_val > 0:
        meta.iso = iso_val

    exp_t = _rational_to_float(tags.get(0x829A))
    if exp_t > 0:
        meta.exposure_time = exp_t
        meta.shutter_str = _formatar_velocidade(exp_t)

    fn = _rational_to_float(tags.get(0x829D))
    if fn > 0:
        meta.f_number = round(fn, 1)

    fl = _rational_to_float(tags.get(0x920A))
    if fl > 0:
        meta.focal_length = round(fl, 1)

    fl35 = tags.get(0xA405)
    if isinstance(fl35, int) and fl35 > 0:
        meta.focal_35mm = fl35

    w_tag = tags.get(0xA002) or tags.get(0x0100)
    h_tag = tags.get(0xA003) or tags.get(0x0101)
    if isinstance(w_tag, int) and isinstance(h_tag, int):
        meta.width, meta.height = w_tag, h_tag

    # Data/hora real de disparo
    dt_raw = tags.get(0x9003) or tags.get(0x9004) or tags.get(0x0132)
    if isinstance(dt_raw, str) and len(dt_raw.strip()) >= 19:
        meta.datetime_str = dt_raw.strip()[:19]
        try:
            dt_obj = datetime.strptime(meta.datetime_str, "%Y:%m:%d %H:%M:%S")
            meta.timestamp = dt_obj.timestamp()
        except Exception:
            pass

    if meta.timestamp <= 0:
        try:
            meta.timestamp = path.stat().st_mtime
            meta.datetime_str = time.strftime("%Y:%m:%d %H:%M:%S", time.localtime(meta.timestamp))
        except Exception:
            meta.timestamp = 0.0

    prof_id, cam_lbl = identificar_perfil_camara(meta.make, meta.model, ext)
    meta.camera_profile_id = prof_id
    meta.camera_label = cam_lbl
    meta.camera_badge = _montar_badge_tecnico(meta)
    return meta


def construir_exif_saida(
    meta: RawMetadata,
    raw_obj=None,
    color_space: str = "sRGB",
    src_path: Path | None = None,
) -> bytes | None:
    """
    Constrói bloco EXIF limpo e compatível com laboratórios fotográficos,
    forçando Orientation = 1 para que fotos verticais nunca sejam rodadas em duplicado.
    """
    exif = Image.Exif()

    # Tenta aproveitar tags padrão da imagem original ou da miniatura JPEG do RAW
    if src_path is not None and src_path.suffix.lower() in EXT_STD:
        try:
            with Image.open(src_path) as im:
                src_exif = im.getexif()
                for k, v in src_exif.items():
                    if k not in (0x927C, 0x014A, 0x0201, 0x0202, 0xC4A5):
                        exif[k] = v
        except Exception:
            pass
    elif raw_obj is not None:
        try:
            import rawpy  # type: ignore

            thumb = raw_obj.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as t_im:
                    t_exif = t_im.getexif()
                    for k, v in t_exif.items():
                        if k not in (0x927C, 0x014A, 0x0201, 0x0202, 0xC4A5):
                            exif[k] = v
        except Exception:
            pass

    if meta.make:
        exif[0x010F] = meta.make
    if meta.model:
        exif[0x0110] = meta.model
    if meta.datetime_str:
        exif[0x0132] = meta.datetime_str
    if meta.artist:
        exif[0x013B] = meta.artist
    if meta.copyright_str:
        exif[0x8298] = meta.copyright_str

    # Píxeis já saem orientados na posição final; Orientation = 1 evita dupla rotação
    exif[0x0112] = 1
    exif[0x0131] = "LightCraft AI Studio · Mastering RAW 16-bit"

    # Preencher sub-bloco ExifIFD (0x8769) quando suportado pela versão do Pillow
    try:
        exif_ifd = exif.get_ifd(0x8769)
        if isinstance(exif_ifd, dict):
            exif_ifd[0xA001] = 65535 if color_space == "AdobeRGB" else 1  # 1 = sRGB, 65535 = Uncalibrated/AdobeRGB
            if meta.datetime_str:
                exif_ifd[0x9003] = meta.datetime_str
            if meta.iso > 0:
                exif_ifd[0x8827] = min(65535, int(meta.iso))
            if meta.exposure_time > 0:
                if meta.exposure_time < 1.0:
                    exif_ifd[0x829A] = IFDRational(1, max(1, int(round(1.0 / meta.exposure_time))))
                else:
                    exif_ifd[0x829A] = IFDRational(int(round(meta.exposure_time * 1000)), 1000)
            if meta.f_number > 0:
                exif_ifd[0x829D] = IFDRational(int(round(meta.f_number * 10)), 10)
            if meta.focal_length > 0:
                exif_ifd[0x920A] = IFDRational(int(round(meta.focal_length * 10)), 10)
            if meta.lens_model:
                exif_ifd[0xA434] = meta.lens_model
    except Exception:
        pass

    try:
        dados = exif.tobytes()
        if dados and len(dados) < 60000:
            return dados
    except Exception:
        pass

    # Fallback minimalista garantido
    try:
        min_exif = Image.Exif()
        if meta.make:
            min_exif[0x010F] = meta.make
        if meta.model:
            min_exif[0x0110] = meta.model
        if meta.datetime_str:
            min_exif[0x0132] = meta.datetime_str
        min_exif[0x0112] = 1
        return min_exif.tobytes()
    except Exception:
        return None
