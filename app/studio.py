"""
Estúdio Fotográfico Autónomo RAW & Impressão Pro (Nikon Z50 & Sony Alpha 7 IV).

100% independente de software externo:
- Revelação linear 16-bit Dual-Illuminant + Espaço percetual Oklab + Fast Guided Filter
- Conta-gotas analítico de Balanço de Brancos, Rotação/Nivelamento de Horizonte e Recorte por Papel
- Seleção rápida de fotografias (Escolhidas p/ Imprimir + Estrelas 1-5) e Presets Pessoais
- Análise Híbrida opcional (Física Local + Gemini Vision AI)
- Exportação Mastering autónoma (JPEG 300 DPI Chroma 4:4:4 · TIFF 16-bit · PNG · WebP · ICC · Margem Fine-Art)
"""

from __future__ import annotations

import io
import json
import mimetypes
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
MOTOR = APP / "motor"
PROJETOS = RAIZ / "Projetos"
CONFIG_F = RAIZ / "config.json"
PRESETS_F = RAIZ / "presets_pessoais.json"
REGISTO = RAIZ / "registo_studio.txt"
sys.path.insert(0, str(MOTOR))

if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

for _s in (sys.stdout, sys.stderr):
    try:
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from analisador_luz import (  # noqa: E402
    ESTILOS,
    FotoInfo,
    analisar_lote,
    arredondar_ajustes,
    listar_fotos,
)
from print_mastering import (  # noqa: E402
    PAPEL_IMPRESSAO,
    TAMANHOS_IMPRESSAO,
    calcular_ppi_impressao,
    exportar_lote_mastering,
    gerar_recorte_lupa_100,
)
from raw_color_engine import (  # noqa: E402
    PERFIS_CAMARA,
    calcular_dimensoes_pos_geometria,
    calcular_wb_contagotas,
)
from simulador_preview import (  # noqa: E402
    calcular_histograma_preview,
    gerar_preview_bytes,
)

PRESETS_INICIAIS = {
    "Retrato Suave Impressão": {
        "light.exposure": 0.15,
        "light.contrast": 6.0,
        "light.highlights": -16.0,
        "light.shadows": 18.0,
        "color.vibrance": 8.0,
        "effects.clarity": -6.0,
        "effects.vignette": -12.0,
    },
    "Paisagem & Mar Nítido": {
        "light.contrast": 14.0,
        "light.highlights": -26.0,
        "light.shadows": 20.0,
        "color.vibrance": 18.0,
        "effects.clarity": 14.0,
        "effects.dehaze": 15.0,
    },
    "Contraluz / Recuperação Natural": {
        "light.exposure": 0.25,
        "light.highlights": -48.0,
        "light.shadows": 46.0,
        "light.whites": 8.0,
        "light.blacks": -8.0,
        "effects.clarity": 8.0,
    },
    "Preto & Branco Fine-Art": {
        "light.contrast": 24.0,
        "light.highlights": -18.0,
        "light.blacks": -10.0,
        "color.saturation": -100.0,
        "effects.clarity": 18.0,
        "effects.vignette": -14.0,
    },
}


def registo(msg: str) -> None:
    try:
        with open(REGISTO, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except Exception:
        pass


def config_padrao() -> dict:
    return {
        "gemini_api_key": "",
        "modelo_gemini": "gemini-4-hydrogen",
        "ultima_pasta_fotos": "",
        "ultima_pasta_saida": "",
        "icc_prova_path": "",
        "dcp_custom_path": "",
    }


def ler_config() -> dict:
    c = config_padrao()
    try:
        raw = json.loads(CONFIG_F.read_text(encoding="utf-8"))
        for k in c:
            if k in raw:
                c[k] = raw[k]
    except Exception:
        pass
    return c


def gravar_config(c: dict) -> None:
    limpo = {k: c.get(k, v) for k, v in config_padrao().items()}
    CONFIG_F.write_text(json.dumps(limpo, ensure_ascii=False, indent=2), encoding="utf-8")


def ler_presets_pessoais() -> dict[str, dict]:
    if not PRESETS_F.exists():
        try:
            PRESETS_F.write_text(json.dumps(PRESETS_INICIAIS, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        return dict(PRESETS_INICIAIS)
    try:
        dados = json.loads(PRESETS_F.read_text(encoding="utf-8"))
        if isinstance(dados, dict):
            return {str(k): arredondar_ajustes(v) for k, v in dados.items() if isinstance(v, dict)}
    except Exception:
        pass
    return dict(PRESETS_INICIAIS)


def gravar_presets_pessoais(presets: dict[str, dict]) -> None:
    PRESETS_F.write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")


def config_publica(c: dict) -> dict:
    tem_env = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    tem_cfg = bool((c.get("gemini_api_key") or "").strip())
    out = dict(c)
    out["gemini_api_key"] = ""
    out["gemini_key_definida"] = tem_cfg or tem_env
    out["gemini_key_fonte"] = "config" if tem_cfg else ("ambiente" if tem_env else "nenhuma")
    return out


class Trabalho:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset("")

    def reset(self, tipo: str, projeto: str = "", pasta_saida: str = ""):
        self.tipo = tipo
        self.projeto = projeto
        self.pasta_saida = pasta_saida
        self.ativo = False
        self.etapa = ""
        self.progresso = 0.0
        self.linhas: list[str] = []
        self.erro = None
        self.resultado: dict = {}
        self.inicio = time.time()
        self.fim = None

    def estado(self) -> dict:
        return {
            "tipo": self.tipo,
            "projeto": self.projeto,
            "pasta_saida": self.pasta_saida,
            "ativo": self.ativo,
            "etapa": self.etapa,
            "progresso": round(self.progresso, 1),
            "linhas": self.linhas[-250:],
            "erro": self.erro,
            "resultado": self.resultado,
            "segundos": round((self.fim or time.time()) - self.inicio),
        }


JOB = Trabalho()
ULTIMO_PING = [time.time()]
PING_RECEBIDO = [False]
_tk_lock = threading.Lock()


def nome_seguro(s: str) -> str:
    return re.sub(r"[^\w\- ]+", "_", s).strip(" _") or "Lote_Fotos"


def _foto_para_dict(f: FotoInfo) -> dict:
    return {
        "id": f.id,
        "path": str(f.path),
        "nome": f.nome,
        "ext": f.ext,
        "is_raw": f.is_raw,
        "tamanho_mb": f.tamanho_mb,
        "timestamp": f.timestamp,
        "data_str": f.data_str,
        "largura": f.largura,
        "altura": f.altura,
        "thumb": f.thumb_path.name if f.thumb_path else "",
        "grupo": f.grupo,
        "metricas": f.metricas,
        "ajustes_locais": f.ajustes_locais,
        "ajustes_ia": f.ajustes_ia,
        "ajustes": f.ajustes,
        "cena": f.cena,
        "diagnostico": f.diagnostico,
        "fonte_analise": f.fonte_analise,
        "aplicado": f.aplicado,
        "camara_modelo": f.camara_modelo,
        "perfil_camara": f.perfil_camara,
        "iso": f.iso,
        "abertura": f.abertura,
        "exposicao_str": f.exposicao_str,
        "focal_mm": f.focal_mm,
        "lente": f.lente,
        "kelvin_estimado": f.kelvin_estimado,
        "camera_badge": f.camera_badge,
        "selecionada": f.selecionada,
        "estrelas": f.estrelas,
    }


def _dict_para_foto(d: dict, thumbs_dir: Path) -> FotoInfo:
    tname = d.get("thumb") or ""
    tp = (thumbs_dir / tname) if tname and (thumbs_dir / tname).exists() else None
    return FotoInfo(
        id=d["id"],
        path=Path(d["path"]),
        nome=d["nome"],
        ext=d.get("ext", Path(d["path"]).suffix.lower()),
        is_raw=bool(d.get("is_raw", False)),
        tamanho_mb=float(d.get("tamanho_mb", 0.0)),
        timestamp=float(d.get("timestamp", 0.0)),
        data_str=d.get("data_str", ""),
        largura=int(d.get("largura", 0)),
        altura=int(d.get("altura", 0)),
        thumb_path=tp,
        grupo=int(d.get("grupo", 1)),
        metricas=dict(d.get("metricas") or {}),
        ajustes_locais=dict(d.get("ajustes_locais") or {}),
        ajustes_ia=dict(d.get("ajustes_ia") or {}),
        ajustes=dict(d.get("ajustes") or {}),
        cena=d.get("cena", ""),
        diagnostico=d.get("diagnostico", ""),
        fonte_analise=d.get("fonte_analise", "local"),
        aplicado=bool(d.get("aplicado", False)),
        camara_modelo=d.get("camara_modelo", ""),
        perfil_camara=d.get("perfil_camara", "AUTO"),
        iso=int(d.get("iso", 0) or 0),
        abertura=float(d.get("abertura", 0.0) or 0.0),
        exposicao_str=d.get("exposicao_str", ""),
        focal_mm=float(d.get("focal_mm", 0.0) or 0.0),
        lente=d.get("lente", ""),
        kelvin_estimado=int(d.get("kelvin_estimado", 0) or 0),
        camera_badge=d.get("camera_badge", ""),
        selecionada=bool(d.get("selecionada", True)),
        estrelas=int(d.get("estrelas", 0) or 0),
    )


def carregar_projeto_json(nome: str) -> dict | None:
    p = PROJETOS / nome / "projeto.json"
    if not p.exists():
        return None
    try:
        pj = json.loads(p.read_text(encoding="utf-8"))
        for f in pj.get("fotos") or []:
            if "selecionada" not in f:
                f["selecionada"] = True
            if "estrelas" not in f:
                f["estrelas"] = 0
        return pj
    except Exception:
        return None


def gravar_projeto_json(nome: str, dados: dict) -> None:
    base = PROJETOS / nome
    base.mkdir(parents=True, exist_ok=True)
    (base / "projeto.json").write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")


def listar_projetos() -> list[dict]:
    if not PROJETOS.exists():
        return []
    res = []
    for d in sorted(PROJETOS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        pj = carregar_projeto_json(d.name)
        if not pj:
            continue
        fotos = pj.get("fotos") or []
        capa = next((x.get("thumb") for x in fotos if x.get("thumb")), "")
        sel_cnt = sum(1 for x in fotos if x.get("selecionada", True))
        res.append(
            {
                "nome": d.name,
                "total_fotos": len(fotos),
                "selecionadas": sel_cnt,
                "analisado": bool(pj.get("analisado_em")),
                "aplicado": bool(pj.get("ultimo_apply")),
                "gerado": pj.get("analisado_em") or pj.get("criado_em") or "",
                "capa": capa,
            }
        )
    return res


def escanear_pasta_fotos(pasta: str, recursivo: bool = False) -> dict:
    p = Path(pasta)
    if not p.is_dir():
        return {"erro": "Pasta inválida."}
    fotos = listar_fotos(p, recursivo=recursivo)
    raws = sum(1 for f in fotos if f.is_raw)
    nikon = sum(1 for f in fotos if f.perfil_camara == "NIKON_Z50")
    sony = sum(1 for f in fotos if f.perfil_camara == "SONY_A7IV")
    return {
        "pasta": str(p),
        "nome": nome_seguro(p.name),
        "total": len(fotos),
        "raws": raws,
        "stds": len(fotos) - raws,
        "nikon": nikon,
        "sony": sony,
        "grupos": len({f.grupo for f in fotos}),
        "fotos": [
            {
                "id": f.id,
                "nome": f.nome,
                "ext": f.ext,
                "is_raw": f.is_raw,
                "tamanho_mb": f.tamanho_mb,
                "data_str": f.data_str,
                "grupo": f.grupo,
                "camara_modelo": f.camara_modelo,
                "perfil_camara": f.perfil_camara,
                "iso": f.iso,
                "camera_badge": f.camera_badge,
            }
            for f in fotos
        ],
    }


def correr_conversao_direta(pasta: str, pasta_saida: str, recursivo: bool, opcoes: dict):
    """Modo Rápido 1-Clique: Revela todos os RAWs (Nikon Z50 / Sony A7 IV) diretamente para impressão."""
    JOB.reset("direto", nome_seguro(Path(pasta).name), pasta_saida=pasta_saida)
    JOB.ativo = True
    try:
        cfg = ler_config()
        JOB.etapa = "A identificar fotografias e perfis de câmara…"
        fotos = listar_fotos(Path(pasta), recursivo=recursivo)
        if not fotos:
            JOB.erro = "Não encontrei fotografias suportadas na pasta selecionada."
            return

        ev_extra = float(opcoes.get("ev_global", 0.0) or 0.0)
        aj_global = {"light.exposure": ev_extra} if abs(ev_extra) > 1e-3 else None
        if cfg.get("dcp_custom_path") and not opcoes.get("dcp_path"):
            opcoes["dcp_path"] = cfg["dcp_custom_path"]

        itens = [(f.path, aj_global) for f in fotos]
        out_dir = Path(pasta_saida)

        def log_fn(msg: str):
            JOB.linhas.append(str(msg))

        def prog_fn(pct: float, etapa: str):
            JOB.progresso = pct
            JOB.etapa = etapa

        res = exportar_lote_mastering(
            itens,
            out_dir=out_dir,
            opcoes=opcoes,
            log=log_fn,
            progresso=prog_fn,
        )
        JOB.resultado = res
        cfg["ultima_pasta_fotos"] = pasta
        cfg["ultima_pasta_saida"] = pasta_saida
        gravar_config(cfg)
        JOB.progresso = 100.0
        JOB.etapa = f"Conversão concluída ({res.get('exportadas_ok', 0)} fotos em {pasta_saida})"
    except Exception as exc:
        JOB.erro = str(exc) or "Erro na conversão direta para impressão"
        JOB.linhas.append(traceback.format_exc())
        registo(traceback.format_exc())
    finally:
        JOB.ativo = False
        JOB.fim = time.time()


def correr_analise(pasta: str, projeto: str, opcoes: dict):
    JOB.reset("analise", projeto)
    JOB.ativo = True
    try:
        cfg = ler_config()
        recursivo = bool(opcoes.get("recursivo", False))
        JOB.etapa = "A listar fotografias e ler EXIF RAW…"
        fotos = listar_fotos(Path(pasta), recursivo=recursivo)
        if not fotos:
            JOB.erro = "Não encontrei fotografias suportadas nessa pasta."
            return

        base = PROJETOS / projeto
        thumbs_dir = base / "thumbs"

        def log_fn(msg: str):
            JOB.linhas.append(str(msg))

        def prog_fn(pct: float, etapa: str):
            JOB.progresso = pct
            JOB.etapa = etapa

        res = analisar_lote(
            fotos,
            thumbs_dir,
            opcoes=opcoes,
            api_key=cfg.get("gemini_api_key", ""),
            log=log_fn,
            progresso=prog_fn,
        )

        dados = {
            "nome": projeto,
            "pasta_fotos": pasta,
            "recursivo": recursivo,
            "opcoes": opcoes,
            "criado_em": time.strftime("%Y-%m-%d %H:%M"),
            "analisado_em": time.strftime("%Y-%m-%d %H:%M"),
            "resumo": res,
            "fotos": [_foto_para_dict(f) for f in fotos],
        }
        gravar_projeto_json(projeto, dados)
        cfg["ultima_pasta_fotos"] = pasta
        gravar_config(cfg)
        JOB.progresso = 100
        JOB.etapa = f"Análise concluída ({len(fotos)} fotos)"
    except Exception:
        JOB.erro = "Erro durante a análise do lote"
        JOB.linhas.append(traceback.format_exc())
        registo(traceback.format_exc())
    finally:
        JOB.ativo = False
        JOB.fim = time.time()


def correr_exportacao_mastering_projeto(
    projeto: str,
    pasta_saida: str,
    opcoes_export: dict,
    foto_id: str | None = None,
):
    """Exporta as fotografias escolhidas através do Motor Mastering 16-bit autónomo."""
    JOB.reset("mastering", projeto, pasta_saida=pasta_saida)
    JOB.ativo = True
    try:
        pj = carregar_projeto_json(projeto)
        if not pj:
            JOB.erro = "Projeto não encontrado."
            return
        cfg = ler_config()
        base = PROJETOS / projeto
        thumbs_dir = base / "thumbs"
        fotos = [_dict_para_foto(d, thumbs_dir) for d in (pj.get("fotos") or [])]

        if foto_id:
            alvo = [f for f in fotos if f.id == foto_id]
        else:
            filtro = str(opcoes_export.get("filtro_selecao", "selecionadas") or "selecionadas")
            if filtro == "selecionadas":
                alvo = [f for f in fotos if f.selecionada]
            elif filtro == "estrelas_3":
                alvo = [f for f in fotos if f.estrelas >= 3]
            elif filtro == "estrelas_4":
                alvo = [f for f in fotos if f.estrelas >= 4]
            elif filtro == "estrelas_5":
                alvo = [f for f in fotos if f.estrelas >= 5]
            else:
                alvo = fotos

        if not alvo:
            JOB.erro = "Nenhuma fotografia cumpre o filtro escolhido (marca fotos com ✓ ou estrelas, ou escolhe 'Todas')."
            return

        if cfg.get("dcp_custom_path") and not opcoes_export.get("dcp_path"):
            opcoes_export["dcp_path"] = cfg["dcp_custom_path"]

        def log_fn(msg: str):
            JOB.linhas.append(str(msg))

        def prog_fn(pct: float, etapa: str):
            JOB.progresso = pct
            JOB.etapa = etapa

        itens = [(f.path, f.ajustes) for f in alvo]
        res = exportar_lote_mastering(
            itens,
            out_dir=Path(pasta_saida),
            opcoes=opcoes_export,
            log=log_fn,
            progresso=prog_fn,
        )

        ids_alvo = {f.id for f in alvo}
        for d in pj["fotos"]:
            if d["id"] in ids_alvo:
                d["aplicado"] = True
        pj["ultimo_apply"] = {
            "em": time.strftime("%Y-%m-%d %H:%M"),
            "modo": "mastering_autonomo",
            **res,
        }
        gravar_projeto_json(projeto, pj)
        cfg["ultima_pasta_saida"] = pasta_saida
        gravar_config(cfg)

        JOB.resultado = res
        JOB.progresso = 100.0
        JOB.etapa = f"Exportação Mastering concluída ({res.get('exportadas_ok', 0)} fotos)"
    except Exception as exc:
        JOB.erro = str(exc) or "Erro na exportação Mastering"
        JOB.linhas.append(traceback.format_exc())
        registo(traceback.format_exc())
    finally:
        JOB.ativo = False
        JOB.fim = time.time()


def dialogo(tipo: str, inicial: str = "", titulo: str = "", filtro: str = "") -> str:
    with _tk_lock:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            kw = {"title": titulo or "Estúdio RAW & Impressão Pro"}
            if inicial and Path(inicial).exists():
                kw["initialdir"] = inicial if Path(inicial).is_dir() else str(Path(inicial).parent)
            if tipo == "pasta":
                r = filedialog.askdirectory(**kw)
            else:
                if filtro == "icc":
                    ft = [("Perfis de Cor ICC / ICM", "*.icc *.icm *.ICC *.ICM"), ("Todos", "*.*")]
                elif filtro == "dcp":
                    ft = [("Perfis de Câmara Adobe DCP", "*.dcp *.DCP"), ("Todos", "*.*")]
                else:
                    ft = [("Todos os ficheiros", "*.*")]
                r = filedialog.askopenfilename(filetypes=ft, **kw)
            root.destroy()
            return r or ""
        except Exception:
            registo(traceback.format_exc())
            return ""


def abrir_no_explorador(p: Path):
    try:
        if os.name == "nt":
            if p.is_file():
                subprocess.Popen(["explorer", "/select,", str(p)])
            elif p.is_dir():
                os.startfile(str(p))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception:
        registo(traceback.format_exc())


class Handler(BaseHTTPRequestHandler):
    server_version = "RAWPrintStudioPro/3.0-Standalone"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _bytes(self, dados: bytes, mime: str):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(dados)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(dados)

    def _corpo(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception:
            return {}

    def _ficheiro(self, p: Path):
        if not p.exists() or not p.is_file():
            self.send_error(404)
            return
        tipo = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if p.suffix.lower() in (".html", ".json", ".txt", ".xmp"):
            tipo += "; charset=utf-8"
        self._bytes(p.read_bytes(), tipo)

    def do_GET(self):
        u = urlparse(self.path)
        caminho = unquote(u.path)
        ULTIMO_PING[0] = time.time()

        if caminho in ("/", "/index.html"):
            return self._ficheiro(APP / "interface.html")

        if caminho == "/api/estado":
            cfg = ler_config()
            return self._json(
                {
                    "config": config_publica(cfg),
                    "projetos": listar_projetos(),
                    "estilos": ESTILOS,
                    "presets": ler_presets_pessoais(),
                    "papeis": {k: v["nome"] for k, v in PAPEL_IMPRESSAO.items()},
                    "tamanhos_papel": {k: v[2] for k, v in TAMANHOS_IMPRESSAO.items()},
                    "perfis_camara": {k: v["nome"] for k, v in PERFIS_CAMARA.items() if k != "STD_IMAGE"},
                    "job": JOB.estado(),
                    "raiz": str(RAIZ),
                }
            )

        if caminho == "/api/job":
            return self._json(JOB.estado())

        if caminho == "/api/ping":
            PING_RECEBIDO[0] = True
            return self._json({"ok": True})

        m = re.match(r"^/api/projeto/([^/]+)$", caminho)
        if m:
            pj = carregar_projeto_json(nome_seguro(m.group(1)))
            if not pj:
                return self._json({"erro": "Projeto não encontrado"}, 404)
            return self._json(pj)

        m = re.match(r"^/thumb/([^/]+)/([^/]+)$", caminho)
        if m:
            proj = nome_seguro(m.group(1))
            base = (PROJETOS / proj / "thumbs").resolve()
            alvo = (base / m.group(2)).resolve()
            if base not in alvo.parents:
                return self.send_error(403)
            return self._ficheiro(alvo)

        m = re.match(r"^/preview/([^/]+)/([^/]+)$", caminho)
        if m:
            proj = nome_seguro(m.group(1))
            fid = m.group(2)
            pj = carregar_projeto_json(proj)
            if not pj:
                return self.send_error(404)
            foto_d = next((x for x in (pj.get("fotos") or []) if x.get("id") == fid), None)
            if not foto_d or not foto_d.get("thumb"):
                return self.send_error(404)
            thumb_p = PROJETOS / proj / "thumbs" / foto_d["thumb"]
            if not thumb_p.exists():
                return self.send_error(404)
            qs = parse_qs(u.query)
            aj = dict(foto_d.get("ajustes") or {})
            if "aj" in qs:
                try:
                    aj = json.loads(qs["aj"][0])
                except Exception:
                    pass
            base_only = qs.get("base_only", ["0"])[0] == "1"
            papel = qs.get("papel", [""])[0]
            zebras = qs.get("zebras", ["0"])[0] == "1"
            cfg = ler_config()
            return self._bytes(
                gerar_preview_bytes(
                    thumb_p,
                    aj,
                    papel=papel,
                    zebras=zebras,
                    icc_prova_path=cfg.get("icc_prova_path", ""),
                    apenas_geometria_base=base_only,
                ),
                "image/jpeg",
            )

        m = re.match(r"^/api/histograma/([^/]+)/([^/]+)$", caminho)
        if m:
            proj = nome_seguro(m.group(1))
            fid = m.group(2)
            pj = carregar_projeto_json(proj)
            if not pj:
                return self._json({"erro": "Projeto não encontrado"}, 404)
            foto_d = next((x for x in (pj.get("fotos") or []) if x.get("id") == fid), None)
            if not foto_d or not foto_d.get("thumb"):
                return self._json({"erro": "Miniatura não encontrada"}, 404)
            thumb_p = PROJETOS / proj / "thumbs" / foto_d["thumb"]
            if not thumb_p.exists():
                return self._json({"erro": "Miniatura inexistente"}, 404)
            qs = parse_qs(u.query)
            aj = dict(foto_d.get("ajustes") or {})
            if "aj" in qs:
                try:
                    aj = json.loads(qs["aj"][0])
                except Exception:
                    pass
            tam = qs.get("tam", ["20x30"])[0]
            hist = calcular_histograma_preview(thumb_p, aj)
            cw, ch = calcular_dimensoes_pos_geometria(
                int(foto_d.get("largura") or 0),
                int(foto_d.get("altura") or 0),
                aj,
            )
            ppi = calcular_ppi_impressao(cw, ch, tam)
            ppi["largura_efetiva"] = cw
            ppi["altura_efetiva"] = ch
            return self._json({"histograma": hist, "ppi": ppi})

        m = re.match(r"^/api/wb_contagotas/([^/]+)/([^/]+)$", caminho)
        if m:
            proj = nome_seguro(m.group(1))
            fid = m.group(2)
            pj = carregar_projeto_json(proj)
            if not pj:
                return self._json({"erro": "Projeto não encontrado"}, 404)
            foto_d = next((x for x in (pj.get("fotos") or []) if x.get("id") == fid), None)
            if not foto_d or not foto_d.get("thumb"):
                return self._json({"erro": "Miniatura não encontrada"}, 404)
            thumb_p = PROJETOS / proj / "thumbs" / foto_d["thumb"]
            qs = parse_qs(u.query)
            nx = float(qs.get("nx", ["0.5"])[0])
            ny = float(qs.get("ny", ["0.5"])[0])
            aj = dict(foto_d.get("ajustes") or {})
            if "aj" in qs:
                try:
                    aj = json.loads(qs["aj"][0])
                except Exception:
                    pass
            return self._json(calcular_wb_contagotas(thumb_p, nx, ny, aj))

        m = re.match(r"^/api/lupa/([^/]+)/([^/]+)$", caminho)
        if m:
            proj = nome_seguro(m.group(1))
            fid = m.group(2)
            pj = carregar_projeto_json(proj)
            if not pj:
                return self.send_error(404)
            foto_d = next((x for x in (pj.get("fotos") or []) if x.get("id") == fid), None)
            if not foto_d or not foto_d.get("path"):
                return self.send_error(404)
            src_p = Path(foto_d["path"])
            if not src_p.is_file():
                return self.send_error(404)
            qs = parse_qs(u.query)
            nx = float(qs.get("nx", ["0.5"])[0])
            ny = float(qs.get("ny", ["0.5"])[0])
            papel = qs.get("papel", ["lustre"])[0] or "lustre"
            cam = qs.get("cam", ["AUTO"])[0] or "AUTO"
            aj = dict(foto_d.get("ajustes") or {})
            if "aj" in qs:
                try:
                    aj = json.loads(qs["aj"][0])
                except Exception:
                    pass
            try:
                jpg_crop = gerar_recorte_lupa_100(src_p, norm_x=nx, norm_y=ny, ajustes=aj, papel=papel, camera_mode=cam)
                return self._bytes(jpg_crop, "image/jpeg")
            except Exception:
                registo(traceback.format_exc())
                return self.send_error(500)

        self.send_error(404)

    def do_POST(self):
        caminho = unquote(urlparse(self.path).path)
        d = self._corpo()
        ULTIMO_PING[0] = time.time()
        try:
            if caminho == "/api/escolher":
                cfg = ler_config()
                alvo_cfg = d.get("campo") or ""
                if alvo_cfg == "saida":
                    ini = d.get("inicial") or cfg.get("ultima_pasta_saida") or cfg.get("ultima_pasta_fotos") or str(Path.home())
                else:
                    ini = d.get("inicial") or cfg.get("ultima_pasta_fotos") or str(Path.home())
                escolhido = dialogo(
                    d.get("tipo", "pasta"),
                    ini,
                    d.get("titulo", ""),
                    filtro=d.get("filtro", ""),
                )
                if escolhido and alvo_cfg == "saida":
                    cfg["ultima_pasta_saida"] = escolhido
                    gravar_config(cfg)
                return self._json({"caminho": escolhido})

            if caminho == "/api/fotos":
                return self._json(escanear_pasta_fotos(d.get("pasta", ""), bool(d.get("recursivo", False))))

            if caminho == "/api/converter_direto":
                if JOB.ativo:
                    return self._json({"erro": "Já existe uma tarefa em execução."}, 409)
                pasta = str(d.get("pasta") or "").strip()
                pasta_saida = str(d.get("pasta_saida") or "").strip()
                if not pasta or not Path(pasta).is_dir():
                    return self._json({"erro": "Escolhe primeiro uma pasta de fotografias válida."}, 400)
                if not pasta_saida:
                    return self._json({"erro": "Escolhe primeiro a pasta de saída onde guardar as fotos convertidas."}, 400)
                recursivo = bool(d.get("recursivo", False))
                opcoes = dict(d.get("opcoes") or {})
                threading.Thread(
                    target=correr_conversao_direta,
                    args=(pasta, pasta_saida, recursivo, opcoes),
                    daemon=True,
                ).start()
                return self._json({"ok": True})

            if caminho == "/api/analisar":
                if JOB.ativo:
                    return self._json({"erro": "Já existe uma tarefa a correr."}, 409)
                pasta = d.get("pasta", "")
                projeto = nome_seguro(d.get("projeto") or Path(pasta).name)
                threading.Thread(
                    target=correr_analise, args=(pasta, projeto, d.get("opcoes") or {}), daemon=True
                ).start()
                return self._json({"ok": True, "projeto": projeto})

            if caminho == "/api/foto/ajustes":
                proj = nome_seguro(d.get("projeto", ""))
                fid = d.get("foto_id", "")
                aj = arredondar_ajustes(d.get("ajustes") or {})
                pj = carregar_projeto_json(proj)
                if not pj:
                    return self._json({"erro": "Projeto não encontrado"}, 404)
                atualizadas = 0
                escopo = str(d.get("escopo") or ("grupo" if d.get("grupo") else "foto"))
                grupo_alvo = None
                for x in pj.get("fotos") or []:
                    if x.get("id") == fid:
                        grupo_alvo = x.get("grupo")
                        x["ajustes"] = dict(aj)
                        x["fonte_analise"] = "manual"
                        atualizadas += 1
                        break
                if escopo == "grupo" and grupo_alvo is not None:
                    for x in pj.get("fotos") or []:
                        if x.get("grupo") == grupo_alvo and x.get("id") != fid:
                            x["ajustes"] = dict(aj)
                            x["fonte_analise"] = "grupo"
                            atualizadas += 1
                elif escopo == "todas":
                    for x in pj.get("fotos") or []:
                        if x.get("id") != fid:
                            x["ajustes"] = dict(aj)
                            x["fonte_analise"] = "lote"
                            atualizadas += 1
                gravar_projeto_json(proj, pj)
                return self._json({"ok": True, "atualizadas": atualizadas, "ajustes": aj})

            if caminho == "/api/foto/meta":
                proj = nome_seguro(d.get("projeto", ""))
                pj = carregar_projeto_json(proj)
                if not pj:
                    return self._json({"erro": "Projeto não encontrado"}, 404)
                acao_lote = d.get("acao_lote")
                if acao_lote:
                    for x in pj.get("fotos") or []:
                        if acao_lote == "todas":
                            x["selecionada"] = True
                        elif acao_lote == "nenhuma":
                            x["selecionada"] = False
                        elif acao_lote == "inverter":
                            x["selecionada"] = not bool(x.get("selecionada", True))
                else:
                    fid = d.get("foto_id", "")
                    for x in pj.get("fotos") or []:
                        if x.get("id") == fid:
                            if "selecionada" in d:
                                x["selecionada"] = bool(d["selecionada"])
                            if "estrelas" in d:
                                x["estrelas"] = max(0, min(5, int(d["estrelas"])))
                            break
                gravar_projeto_json(proj, pj)
                sel_cnt = sum(1 for x in (pj.get("fotos") or []) if x.get("selecionada", True))
                return self._json({"ok": True, "selecionadas": sel_cnt})

            if caminho == "/api/presets/guardar":
                nome_p = str(d.get("nome") or "").strip()[:60]
                if not nome_p:
                    return self._json({"erro": "Indica um nome para o preset."}, 400)
                presets = ler_presets_pessoais()
                presets[nome_p] = arredondar_ajustes(d.get("ajustes") or {})
                gravar_presets_pessoais(presets)
                return self._json({"ok": True, "presets": presets})

            if caminho == "/api/presets/apagar":
                nome_p = str(d.get("nome") or "").strip()
                presets = ler_presets_pessoais()
                if nome_p in presets:
                    del presets[nome_p]
                    gravar_presets_pessoais(presets)
                return self._json({"ok": True, "presets": presets})

            if caminho == "/api/exportar_mastering":
                if JOB.ativo:
                    return self._json({"erro": "Já existe uma tarefa a correr."}, 409)
                proj = nome_seguro(d.get("projeto", ""))
                pasta_saida = str(d.get("pasta_saida") or "").strip()
                if not pasta_saida:
                    return self._json({"erro": "Escolhe primeiro a pasta de saída para guardar as fotografias."}, 400)
                threading.Thread(
                    target=correr_exportacao_mastering_projeto,
                    args=(proj, pasta_saida, d.get("opcoes_export") or {}, d.get("foto_id")),
                    daemon=True,
                ).start()
                return self._json({"ok": True})

            if caminho == "/api/config":
                cfg = ler_config()
                for k in ("modelo_gemini", "ultima_pasta_saida", "icc_prova_path", "dcp_custom_path"):
                    if k in d and d[k] is not None:
                        cfg[k] = str(d[k]).strip()
                if d.get("gemini_api_key"):
                    cfg["gemini_api_key"] = str(d["gemini_api_key"]).strip()
                if d.get("limpar_gemini_key"):
                    cfg["gemini_api_key"] = ""
                gravar_config(cfg)
                return self._json({"ok": True, "config": config_publica(cfg)})

            if caminho == "/api/abrir":
                proj = nome_seguro(d.get("projeto", "")) if d.get("projeto") else ""
                p = Path(d["caminho"]) if d.get("caminho") else (PROJETOS / proj / d.get("sub", "") if proj else RAIZ)
                abrir_no_explorador(p)
                return self._json({"ok": True})

            if caminho == "/api/sair":
                threading.Thread(target=lambda: (time.sleep(0.4), os._exit(0)), daemon=True).start()
                return self._json({"ok": True})
        except Exception as exc:
            registo(traceback.format_exc())
            return self._json({"erro": str(exc)}, 500)
        self.send_error(404)


def porta_livre(pref: int = 8775) -> int:
    for p in range(pref, pref + 30):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return 0


def abrir_janela(url: str):
    if "--sem-janela" in sys.argv:
        return
    try:
        (RAIZ / "endereco.txt").write_text(url, encoding="utf-8")
    except Exception:
        pass
    if os.name == "nt":
        candidatos = [
            Path(os.environ.get(v, "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
            if os.environ.get(v)
        ]
        for edge in candidatos:
            if edge.exists():
                try:
                    subprocess.Popen([str(edge), f"--app={url}", "--window-size=1540,950"])
                    return
                except Exception:
                    pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


def vigia():
    while True:
        time.sleep(20)
        if (
            not JOB.ativo
            and time.time() - ULTIMO_PING[0] > (600 if not PING_RECEBIDO[0] else 180)
            and "--sem-janela" not in sys.argv
        ):
            os._exit(0)


def main():
    PROJETOS.mkdir(exist_ok=True)
    porta = porta_livre()
    srv = ThreadingHTTPServer(("127.0.0.1", porta), Handler)
    url = f"http://127.0.0.1:{porta}/"
    registo(f"Estúdio RAW & Impressão Pro (100% Autónomo) a correr em {url}")
    print(f"Estúdio RAW & Impressão Pro: {url}")
    threading.Thread(target=vigia, daemon=True).start()
    threading.Timer(0.6, abrir_janela, args=(url,)).start()
    srv.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        registo(traceback.format_exc())
        raise
