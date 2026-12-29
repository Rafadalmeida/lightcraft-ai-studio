"""Arranque direto do LightCraft AI Studio sem ficheiro .bat (compatível com Controlo Inteligente de Aplicações)."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
APP = RAIZ / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import studio  # noqa: E402

if __name__ == "__main__":
    try:
        studio.main()
    except Exception:
        studio.registo(traceback.format_exc())
        raise
