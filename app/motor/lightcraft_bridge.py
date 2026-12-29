"""
Ponte entre o LightCraft AI Studio e o software LightCraft (storytold/lightcraft).

Funcionalidades:
- Deteção automática de `lightcraft.exe`, `lightcraft-cli.exe` e da biblioteca no Windows
- Consulta dinâmica de `lightcraft-cli controls --json` para obter IDs e limites reais
- Geração de ficheiros `.json` (settings), `.lcpreset` e sidecars `.xmp` (`crs:`)
- Aplicação não-destrutiva na biblioteca (`--library`) ou na app aberta (`--connect`)
- Renderização / exportação em lote via `lightcraft-cli render`
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape as xml_escape

DEFAULT_PORT = 7980

CONTROLES_PADRAO = {
    "light.exposure": {"min": -5.0, "max": 5.0, "default": 0.0},
    "light.contrast": {"min": -100.0, "max": 100.0, "default": 0.0},
    "light.highlights": {"min": -100.0, "max": 100.0, "default": 0.0},
    "light.shadows": {"min": -100.0, "max": 100.0, "default": 0.0},
    "light.whites": {"min": -100.0, "max": 100.0, "default": 0.0},
    "light.blacks": {"min": -100.0, "max": 100.0, "default": 0.0},
    "color.temperature": {"min": -100.0, "max": 100.0, "default": 0.0},
    "color.tint": {"min": -100.0, "max": 100.0, "default": 0.0},
    "color.vibrance": {"min": -100.0, "max": 100.0, "default": 0.0},
    "color.saturation": {"min": -100.0, "max": 100.0, "default": 0.0},
    "effects.clarity": {"min": -100.0, "max": 100.0, "default": 0.0},
}


def _candidatos_executavel(nome: str) -> list[Path]:
    cands: list[Path] = []
    w = shutil.which(nome)
    if w:
        cands.append(Path(w))
    ext = ".exe" if os.name == "nt" and not nome.endswith(".exe") else ""
    fn = nome + ext
    pastas = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ArtCraft" / "LightCraft",
        Path(os.environ.get("ProgramFiles", "")) / "ArtCraft" / "LightCraft",
        Path(os.environ.get("ProgramFiles(x86)", "")) / "ArtCraft" / "LightCraft",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "LightCraft",
        Path(os.environ.get("ProgramFiles", "")) / "LightCraft",
        Path.home() / ".cargo" / "bin",
    ]
    for p in pastas:
        if str(p):
            cands.append(p / fn)
    return cands


def porta_controlo_ativa(port: int = DEFAULT_PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=0.4):
            return True
    except OSError:
        return False


def _biblioteca_em_uso(lib_dir: Path) -> bool:
    """
    O LightCraft mantém o ficheiro `catalog.lock` no disco mesmo após fechar,
    usando um lock exclusivo do sistema operativo enquanto está aberto.
    """
    lock_file = lib_dir / "catalog.lock"
    if not lock_file.exists():
        return False
    if os.name == "nt":
        try:
            import msvcrt

            with open(lock_file, "r+b") as fh:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    return False
                except OSError:
                    return True
        except PermissionError:
            return True
        except OSError:
            return False
    try:
        import fcntl  # type: ignore

        with open(lock_file, "r+b") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
            except OSError:
                return True
    except Exception:
        return False


def _processo_lightcraft_ativo() -> bool:
    """Deteta se `lightcraft.exe` está em execução no Windows (mesmo no LightCraft 0.23+ sem msvcrt lock)."""
    if os.name != "nt":
        return False
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq lightcraft.exe", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return "lightcraft.exe" in (proc.stdout or "").lower()
    except Exception:
        return False


def descobrir_lightcraft(cfg: dict | None = None) -> dict:
    """Deteta executáveis, biblioteca padrão e estado de ligação ao LightCraft."""
    cfg = cfg or {}
    cli_path = ""
    gui_path = ""

    if cfg.get("lightcraft_cli") and Path(cfg["lightcraft_cli"]).is_file():
        cli_path = str(Path(cfg["lightcraft_cli"]))
    else:
        for c in _candidatos_executavel("lightcraft-cli"):
            if c.is_file():
                cli_path = str(c)
                break

    if cfg.get("lightcraft_exe") and Path(cfg["lightcraft_exe"]).is_file():
        gui_path = str(Path(cfg["lightcraft_exe"]))
    else:
        for c in _candidatos_executavel("lightcraft"):
            if c.is_file():
                gui_path = str(c)
                break

    # Se encontrou um na mesma pasta do outro, tenta o irmão
    if gui_path and not cli_path:
        irmao = Path(gui_path).with_name("lightcraft-cli.exe" if os.name == "nt" else "lightcraft-cli")
        if irmao.is_file():
            cli_path = str(irmao)
    if cli_path and not gui_path:
        irmao = Path(cli_path).with_name("lightcraft.exe" if os.name == "nt" else "lightcraft")
        if irmao.is_file():
            gui_path = str(irmao)

    lib_padrao = Path.home() / "Pictures" / "LightCraft Library"
    lib_path = cfg.get("lightcraft_library") or (str(lib_padrao) if lib_padrao.exists() else str(lib_padrao))
    port = int(cfg.get("lightcraft_port") or DEFAULT_PORT)
    live = porta_controlo_ativa(port)
    app_running = _processo_lightcraft_ativo()
    locked = _biblioteca_em_uso(Path(lib_path)) or (app_running and not live)

    return {
        "cli_path": cli_path,
        "cli_ok": bool(cli_path),
        "gui_path": gui_path,
        "gui_ok": bool(gui_path),
        "library_path": lib_path,
        "library_exists": Path(lib_path).exists(),
        "library_locked": locked,
        "app_running": app_running,
        "control_port": port,
        "live_connected": live,
    }


def ler_controlos_lightcraft(cli_path: str) -> dict[str, dict]:
    """Consulta `lightcraft-cli controls --json` para obter nomes e limites reais."""
    res_map = {k: dict(v) for k, v in CONTROLES_PADRAO.items()}
    if not cli_path or not Path(cli_path).is_file():
        return res_map
    try:
        proc = subprocess.run(
            [cli_path, "controls", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return res_map
        data = json.loads(proc.stdout)
        itens = data if isinstance(data, list) else data.get("controls", [])
        if isinstance(itens, dict):
            itens = [{"id": k, **(v if isinstance(v, dict) else {})} for k, v in itens.items()]
        for item in itens:
            if not isinstance(item, dict):
                continue
            cid = item.get("id") or item.get("name") or item.get("key")
            if not cid:
                continue
            lo = item.get("min", item.get("min_value"))
            hi = item.get("max", item.get("max_value"))
            df = item.get("default", item.get("default_value", 0.0))
            if lo is not None and hi is not None:
                res_map[str(cid)] = {"min": float(lo), "max": float(hi), "default": float(df or 0.0)}
    except Exception:
        pass
    return res_map


def abrir_lightcraft_control(gui_path: str, port: int = DEFAULT_PORT) -> tuple[bool, str]:
    """Abre o LightCraft com `--control <port>` para receber comandos em direto."""
    if porta_controlo_ativa(port):
        return True, f"LightCraft já está ligado na porta {port}."
    if not gui_path or not Path(gui_path).is_file():
        return False, "Executável lightcraft.exe não encontrado."
    try:
        subprocess.Popen([gui_path, "--control", str(port)])
        for _ in range(25):
            if porta_controlo_ativa(port):
                return True, f"LightCraft aberto e ligado na porta {port}."
            time.sleep(0.3)
        return True, f"LightCraft lançado com --control {port} (a inicializar)."
    except Exception as exc:
        return False, str(exc)


def para_lightcraft_develop(
    ajustes: dict[str, float],
    is_raw: bool = False,
    controlos: dict[str, dict] | None = None,
    base_kelvin: float | None = None,
) -> dict[str, float]:
    """Converte ajustes internos do Studio para IDs reais do LightCraft dentro dos limites."""
    specs = controlos or CONTROLES_PADRAO
    clarity_key = "effects.clarity" if "effects.clarity" in specs else (
        "effect.clarity" if "effect.clarity" in specs else "effects.clarity"
    )

    out: dict[str, float] = {}
    diretos = (
        "light.exposure",
        "light.contrast",
        "light.highlights",
        "light.shadows",
        "light.whites",
        "light.blacks",
        "color.tint",
        "color.vibrance",
        "color.saturation",
    )
    for k in diretos:
        if k in ajustes:
            v = float(ajustes[k])
            if k in specs:
                v = max(specs[k]["min"], min(specs[k]["max"], v))
            out[k] = round(v, 2) if k == "light.exposure" else round(v, 1)

    if "effects.clarity" in ajustes:
        v = float(ajustes["effects.clarity"])
        if clarity_key in specs:
            v = max(specs[clarity_key]["min"], min(specs[clarity_key]["max"], v))
        out[clarity_key] = round(v, 1)

    wb_shift = float(ajustes.get("wb_shift", 0.0) or 0.0)
    if abs(wb_shift) >= 0.5:
        temp_spec = specs.get("color.temperature", {"min": -100.0, "max": 100.0})
        if not is_raw and temp_spec["min"] < 0:
            v = max(temp_spec["min"], min(temp_spec["max"], wb_shift))
            out["color.temperature"] = round(v, 1)
        elif is_raw and base_kelvin:
            k_val = max(2000.0, min(12000.0, base_kelvin + wb_shift * 22.0))
            out["color.temperature"] = round(k_val)

    return out


def gerar_xmp_conteudo(ajustes: dict[str, float]) -> str:
    """Gera conteúdo XMP padrão (`crs:` Camera Raw Settings) compatível com LightCraft."""
    exp = float(ajustes.get("light.exposure", 0.0))
    con = int(round(float(ajustes.get("light.contrast", 0.0))))
    hi = int(round(float(ajustes.get("light.highlights", 0.0))))
    sh = int(round(float(ajustes.get("light.shadows", 0.0))))
    wh = int(round(float(ajustes.get("light.whites", 0.0))))
    bl = int(round(float(ajustes.get("light.blacks", 0.0))))
    vib = int(round(float(ajustes.get("color.vibrance", 0.0))))
    sat = int(round(float(ajustes.get("color.saturation", 0.0))))
    cla = int(round(float(ajustes.get("effects.clarity", 0.0))))
    tint = int(round(float(ajustes.get("color.tint", 0.0))))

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
        f'    crs:Tint="{tint:+d}"\n'
        '    crs:HasSettings="True"/>\n'
        ' </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n'
    )


def exportar_sidecars_e_scripts(
    fotos: list,
    pasta_projeto: Path,
    cli_path: str = "",
    controlos: dict[str, dict] | None = None,
    escrever_xmp_ao_lado: bool = False,
) -> dict:
    """
    Escreve ficheiros `.json`, `.lcpreset`, `.xmp` e um script `.bat` pronto para o LightCraft.
    """
    presets_dir = pasta_projeto / "presets"
    xmp_dir = pasta_projeto / "xmp"
    presets_dir.mkdir(parents=True, exist_ok=True)
    xmp_dir.mkdir(parents=True, exist_ok=True)

    bat_linhas = [
        "@echo off",
        "chcp 65001 >nul",
        f'set CLI="{cli_path or "lightcraft-cli.exe"}"',
        f'set OUT="{pasta_projeto / "exportadas"}"',
        "if not exist %OUT% mkdir %OUT%",
        "",
    ]

    escritos = 0
    for f in fotos:
        dev = para_lightcraft_develop(f.ajustes, is_raw=f.is_raw, controlos=controlos)
        json_p = presets_dir / f"{f.id}.json"
        lc_p = presets_dir / f"{f.id}.lcpreset"
        json_txt = json.dumps(dev, ensure_ascii=False, indent=2)
        json_p.write_text(json_txt, encoding="utf-8")
        lc_p.write_text(
            json.dumps({"name": f"AI - {f.nome}", "settings": dev}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        xmp_txt = gerar_xmp_conteudo(f.ajustes)
        (xmp_dir / f"{f.path.stem}.xmp").write_text(xmp_txt, encoding="utf-8")
        if escrever_xmp_ao_lado:
            try:
                f.path.with_suffix(".xmp").write_text(xmp_txt, encoding="utf-8")
            except Exception:
                pass
        bat_linhas.append(
            f'%CLI% render "{f.path}" -o "%OUT%\\{xml_escape(f.path.stem)}.jpg" --settings "{json_p}"'
        )
        escritos += 1

    bat_linhas.append("echo Concluido!")
    bat_linhas.append("pause")
    bat_p = pasta_projeto / "render_lote_lightcraft.bat"
    bat_p.write_text("\r\n".join(bat_linhas) + "\r\n", encoding="utf-8")
    return {
        "presets_dir": str(presets_dir),
        "xmp_dir": str(xmp_dir),
        "bat_path": str(bat_p),
        "total": escritos,
    }


def _extrair_id_import(stdout: str) -> int | None:
    """Procura o ID da foto devolvido pelo JSON de `lightcraft-cli run`."""
    for linha in stdout.splitlines():
        linha = linha.strip()
        if not linha.startswith("{") and not linha.startswith("["):
            continue
        try:
            obj = json.loads(linha)
        except Exception:
            continue
        if isinstance(obj, dict):
            for k in ("ids", "imported", "photos"):
                val = obj.get(k)
                if isinstance(val, list) and val:
                    first = val[0]
                    if isinstance(first, int):
                        return first
                    if isinstance(first, dict) and "id" in first:
                        return int(first["id"])
            res = obj.get("result")
            if isinstance(res, dict):
                for k in ("ids", "imported", "photos"):
                    val = res.get(k)
                    if isinstance(val, list) and val:
                        first = val[0]
                        if isinstance(first, int):
                            return first
                        if isinstance(first, dict) and "id" in first:
                            return int(first["id"])
            if "id" in obj and isinstance(obj["id"], int):
                return obj["id"]
    return None


def aplicar_lote_lightcraft(
    fotos: list,
    pasta_projeto: Path,
    info_lc: dict,
    modo_destino: str = "ambos",  # biblioteca | exportar | ambos | sidecars
    opcoes_export: dict | None = None,
    log: Callable[[str], None] = print,
    progresso: Callable[[float, str], None] | None = None,
) -> dict:
    """
    Aplica os tratamentos no LightCraft:
    - Gera sempre os presets/sidecars em `pasta_projeto/presets` e `xmp`
    - Se `modo_destino` incluir `biblioteca`, importa e aplica `develop.set` via `--connect` ou `--library`
    - Se `modo_destino` incluir `exportar`, renderiza com `lightcraft-cli render` para `pasta_projeto/exportadas`
    """
    opcoes_export = opcoes_export or {}
    cli = info_lc.get("cli_path", "")
    controlos = ler_controlos_lightcraft(cli) if cli else CONTROLES_PADRAO

    sidecars = exportar_sidecars_e_scripts(
        fotos,
        pasta_projeto,
        cli_path=cli,
        controlos=controlos,
        escrever_xmp_ao_lado=bool(opcoes_export.get("xmp_ao_lado", False)),
    )
    log(f"Presets e sidecars gravados ({sidecars['total']} ficheiros).")

    if modo_destino == "sidecars":
        return {"sidecars": sidecars, "biblioteca_ok": 0, "exportadas_ok": 0, "erros": 0}

    if not cli or not Path(cli).is_file():
        raise RuntimeError(
            "lightcraft-cli.exe não encontrado. Os presets (.json / .lcpreset / .xmp) foram criados, "
            "mas indica o caminho do lightcraft-cli.exe nas definições para aplicar/renderizar diretamente."
        )

    fazer_bib = modo_destino in ("biblioteca", "ambos")
    fazer_exp = modo_destino in ("exportar", "ambos")

    bib_ok = 0
    exp_ok = 0
    erros = 0
    total = max(1, len(fotos))

    if fazer_bib:
        live = porta_controlo_ativa(int(info_lc.get("control_port") or DEFAULT_PORT))
        lib_dir = info_lc.get("library_path") or str(Path.home() / "Pictures" / "LightCraft Library")
        if live:
            alvo_args = ["--connect", f"127.0.0.1:{int(info_lc.get('control_port') or DEFAULT_PORT)}"]
            log(f"Ligado ao LightCraft em direto (127.0.0.1:{info_lc.get('control_port') or DEFAULT_PORT}).")
        else:
            if _biblioteca_em_uso(Path(lib_dir)) or _processo_lightcraft_ativo():
                raise RuntimeError(
                    f"A biblioteca '{lib_dir}' está atualmente aberta no LightCraft Desktop. "
                    "Usa a opção 'Exportação Direta Impressão 16-bit (Motor Interno)' para exportar já sem fechar nada, "
                    "OU fecha o LightCraft, OU abre-o com 'Abrir LightCraft ligado (--control)'."
                )
            Path(lib_dir).mkdir(parents=True, exist_ok=True)
            alvo_args = ["--library", lib_dir]
            log(f"A aplicar na biblioteca LightCraft: {lib_dir}")

        for i, f in enumerate(fotos):
            if progresso:
                pct = 10 + (40 if fazer_exp else 85) * (i / total)
                progresso(pct, f"A aplicar na biblioteca: {f.nome} ({i + 1}/{total})")
            dev = para_lightcraft_develop(f.ajustes, is_raw=f.is_raw, controlos=controlos)
            # 1. Importar a foto (ou obter ID se já existir na biblioteca)
            imp_cmd = [cli, "run", *alvo_args, "library.import", f'paths={json.dumps([str(f.path)])}']
            r_imp = subprocess.run(imp_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
            if r_imp.returncode != 0:
                msg_err = (r_imp.stderr or r_imp.stdout or "").strip()
                if "lock" in msg_err.lower() or "already open" in msg_err.lower() or "in use" in msg_err.lower():
                    raise RuntimeError(
                        f"A biblioteca '{lib_dir}' está em uso pelo LightCraft aberto ({msg_err}). "
                        "Fecha o LightCraft OU usa 'Abrir LightCraft ligado (--control)'."
                    )
                erros += 1
                log(f"ERRO ao importar {f.nome}: {msg_err}")
                continue
            pid = _extrair_id_import(r_imp.stdout)
            cmd_set = [cli, "run", *alvo_args]
            if pid is not None:
                cmd_set += ["library.select", f"ids=[{pid}]"]
            for k, v in dev.items():
                cmd_set += ["develop.set", f"control={k}", f"value={v}"]
            r_set = subprocess.run(cmd_set, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
            if r_set.returncode == 0:
                bib_ok += 1
                f.aplicado = True
            else:
                erros += 1
                log(f"ERRO develop.set em {f.nome}: {r_set.stderr.strip() or r_set.stdout.strip()}")

    if fazer_exp:
        fmt = str(opcoes_export.get("formato", "jpg")).lower().lstrip(".")
        if fmt not in ("jpg", "jpeg", "png", "tif", "tiff", "webp", "avif"):
            fmt = "jpg"
        long_edge = int(opcoes_export.get("long_edge", 0) or 0)
        out_dir = Path(opcoes_export.get("pasta_saida") or (pasta_projeto / "exportadas"))
        out_dir.mkdir(parents=True, exist_ok=True)
        log(f"A exportar {len(fotos)} fotos via lightcraft-cli render → {out_dir}")

        for i, f in enumerate(fotos):
            if progresso:
                base_p = 52 if fazer_bib else 10
                span_p = 45 if fazer_bib else 85
                progresso(base_p + span_p * (i / total), f"A renderizar {f.nome} ({i + 1}/{total})")
            preset_json = Path(sidecars["presets_dir"]) / f"{f.id}.json"
            out_file = out_dir / f"{f.path.stem}.{fmt}"
            cmd = [cli, "render", str(f.path), "-o", str(out_file), "--settings", str(preset_json)]
            if long_edge > 0:
                cmd += ["--size", str(long_edge)]
            r_exp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
            if r_exp.returncode == 0 and out_file.exists():
                exp_ok += 1
                f.aplicado = True
            else:
                erros += 1
                log(f"ERRO render em {f.nome}: {r_exp.stderr.strip() or r_exp.stdout.strip()}")

    if progresso:
        progresso(100, "Aplicação no LightCraft concluída")

    return {
        "sidecars": sidecars,
        "biblioteca_ok": bib_ok,
        "exportadas_ok": exp_ok,
        "erros": erros,
        "pasta_export": str(opcoes_export.get("pasta_saida") or (pasta_projeto / "exportadas")) if fazer_exp else "",
    }
