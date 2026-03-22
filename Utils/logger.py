"""
logger.py — Logger partagé pour tous les agents et le graph
------------------------------------------------------------
Usage depuis n'importe quel agent ou nœud du graph :

    from Utils.logger import log, log_router, log_state, log_error

    log("orchestrator", "INFO",  "Analyse de la mission...")
    log("orchestrator", "OK",    "Équipe créée : 3 agents")
    log("runner",       "WARN",  "Agent 2/3 — retry")
    log("runner",       "ERROR", "Outil introuvable")

    log_router("runner", "runner", "agent suivant 2/3")
    log_router("runner", "synthesizer", "tous les agents terminés")

    log_state(state)   # snapshot lisible du state courant

Sortie : console (couleurs ANSI) + fichier runs/workflow.log (texte brut)
"""

import re
import sys
from datetime import datetime
from pathlib import Path

# --- Fichier de log ---
LOG_DIR = Path(__file__).parent.parent / "runs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "workflow.log"

# --- Couleurs ANSI ---
R = "\033[0m"       # reset
B = "\033[1m"       # bold

AGENT_COLORS = {
    "orchestrator": "\033[95m",   # violet
    "runner":       "\033[92m",   # vert
    "synthesizer":  "\033[96m",   # cyan
    "graph":        "\033[97m",   # blanc brillant
    "router":       "\033[96m",   # cyan
}

LEVEL_COLORS = {
    "INFO":   "\033[37m",    # gris clair
    "OK":     "\033[92m",    # vert
    "WARN":   "\033[93m",    # jaune
    "ERROR":  "\033[91m",    # rouge
    "ROUTER": "\033[96m",    # cyan
    "STATE":  "\033[90m",    # gris foncé
    "START":  "\033[97m",    # blanc brillant
    "END":    "\033[97m",    # blanc brillant
    "AGENT":  "\033[94m",    # bleu — pour les agents dynamiques
}

LEVEL_ICONS = {
    "INFO":   "·",
    "OK":     "✓",
    "WARN":   "⚠",
    "ERROR":  "✗",
    "ROUTER": "→",
    "STATE":  "≡",
    "START":  "┌",
    "END":    "└",
    "AGENT":  "▶",
}


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _strip_ansi(text: str) -> str:
    """Supprime les codes ANSI pour l'écriture dans le fichier."""
    return re.sub(r"\033\[[0-9;]*m", "", text)


def _write(line_console: str, line_file: str | None = None):
    """Écrit une ligne sur la console et dans le fichier de log."""
    print(line_console)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write((line_file or _strip_ansi(line_console)) + "\n")


# ===========================================================================
# FONCTIONS PUBLIQUES
# ===========================================================================

def log(agent: str, level: str, message: str):
    """
    Log principal — utilisé par les agents et les nœuds du graph.

    Args:
        agent   : nom de l'agent ("orchestrator", "runner", "agent_id", ...)
        level   : "INFO" | "OK" | "WARN" | "ERROR" | "START" | "END" | "AGENT"
        message : texte libre

    Exemples :
        log("orchestrator", "START", "Démarrage")
        log("orchestrator", "OK",    "Équipe de 3 agents créée")
        log("runner",       "AGENT", "tester (1/3) — démarrage")
        log("runner",       "OK",    "tester terminé — 2847 chars")
    """
    level = level.upper()
    agent_col  = AGENT_COLORS.get(agent.lower(), "\033[94m")  # bleu par défaut (agent dynamique)
    level_col  = LEVEL_COLORS.get(level, "\033[37m")
    icon       = LEVEL_ICONS.get(level, "·")
    agent_label = agent.upper().ljust(14)

    line = (
        f"{level_col}{icon}{R} "
        f"[{_now()}] "
        f"{agent_col}{B}{agent_label}{R} "
        f"{level_col}{message}{R}"
    )
    _write(line)


def log_router(from_node: str, to_node: str, reason: str = ""):
    """
    Log une décision de routing — visible d'un coup d'œil.

    Exemples :
        log_router("runner", "runner",      "agent suivant 2/3")
        log_router("runner", "synthesizer", "tous les agents terminés")
    """
    reason_txt = f" ({reason})" if reason else ""
    line = (
        f"{LEVEL_COLORS['ROUTER']}→{R} "
        f"[{_now()}] "
        f"{AGENT_COLORS.get('router', '')}{B}ROUTER        {R}"
        f"{AGENT_COLORS.get(from_node, '')}{from_node}{R}"
        f"{LEVEL_COLORS['ROUTER']} ──▶ {B}{to_node}{R}"
        f"{LEVEL_COLORS['STATE']}{reason_txt}{R}"
    )
    _write(line)


def log_state(state: dict):
    """
    Affiche un snapshot lisible des champs clés de l'AgentBuilderState.
    À appeler à la fin d'un nœud ou après un routing pour voir l'état courant.
    """
    sep = f"{LEVEL_COLORS['STATE']}{'─' * 55}{R}"
    _write(sep)
    _write(f"{LEVEL_COLORS['STATE']}≡ [{_now()}] STATE SNAPSHOT{R}")

    team_plan = state.get("team_plan", {})
    team = team_plan.get("team", [])
    idx = state.get("current_agent_index", 0)

    fields = [
        ("mission",        team_plan.get("mission_summary", "—")[:60]),
        ("agents_total",   len(team)),
        ("current_index",  idx),
        ("agents_done",    ", ".join(o.get("agent_id", "?") for o in state.get("agent_outputs", [])) or "—"),
        ("errors",         len(state.get("errors", []))),
        ("team_log",       len(state.get("team_log", []))),
    ]

    for key, val in fields:
        line = (
            f"  {LEVEL_COLORS['STATE']}{key:<20}{R}"
            f"{LEVEL_COLORS['INFO']}{val}{R}"
        )
        _write(line)

    _write(sep)


def log_error(agent: str, error: Exception | str):
    """
    Log une erreur avec message.
    Raccourci pour log(agent, "ERROR", ...).
    """
    log(agent, "ERROR", str(error))


def log_separator(label: str = ""):
    """Séparateur visuel entre les grandes étapes du pipeline."""
    if label:
        pad = max(0, 50 - len(label))
        txt = f"── {label} {'─' * pad}"
    else:
        txt = "─" * 55
    line = f"\n{LEVEL_COLORS['STATE']}{txt}{R}\n"
    _write(line)
