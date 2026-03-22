"""
tools.py — Registre des outils disponibles pour les agents dynamiques
-----------------------------------------------------------------------
Ce fichier centralise TOUS les outils que l'OrchestratorAgent peut assigner
aux agents de l'équipe. Chaque outil est une fonction LangChain (@tool).

PRINCIPE :
    L'OrchestratorAgent choisit les outils par nom (strings).
    Le Runner les récupère ici via get_tool_registry() et les instancie.

OUTILS DISPONIBLES :
    Fichiers & Dossiers :
        - list_project_files    : lister les fichiers d'un répertoire
        - read_project_file     : lire le contenu d'un fichier
        - write_project_file    : créer ou modifier un fichier
        - search_in_files       : chercher un pattern dans les fichiers

    Exécution :
        - run_shell_command     : exécuter une commande shell (tests, lint...)

    Mémoire / Partage :
        - save_result           : sauvegarder un résultat structuré dans runs/

POUR AJOUTER UN OUTIL :
    1. Définir la fonction avec @tool
    2. L'ajouter dans TOOL_REGISTRY
    3. L'OrchestratorAgent pourra immédiatement l'assigner aux agents
"""

import os
import json
import subprocess
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool


# ===========================================================================
# OUTILS FICHIERS & DOSSIERS
# ===========================================================================

@tool
def list_project_files(directory: str) -> str:
    """
    Liste tous les fichiers d'un répertoire de façon récursive.
    Utile pour explorer la structure d'un projet avant de le modifier.

    Args:
        directory: Chemin absolu ou relatif du répertoire à explorer.

    Returns:
        Liste formatée des fichiers avec leur taille, ou un message d'erreur.
    """
    path = Path(directory)
    if not path.exists():
        return f"[ERREUR] Répertoire introuvable : {directory}"
    if not path.is_dir():
        return f"[ERREUR] Ce chemin n'est pas un répertoire : {directory}"

    # Extensions ignorées (binaires, caches, etc.)
    ignored_dirs = {
        "node_modules", ".git", ".expo", "dist", "build",
        "__pycache__", ".venv", "venv", ".next", "coverage",
    }

    files = []
    for p in sorted(path.rglob("*")):
        if p.is_file() and not any(part in ignored_dirs for part in p.parts):
            rel = p.relative_to(path)
            size = p.stat().st_size
            files.append(f"{rel}  ({size:,} bytes)")

    if not files:
        return f"[INFO] Répertoire vide : {directory}"

    return f"Répertoire : {path.resolve()}\n\n" + "\n".join(files)


@tool
def read_project_file(file_path: str) -> str:
    """
    Lit et retourne le contenu complet d'un fichier texte.
    Utile pour analyser du code, lire des configs ou des données.

    Args:
        file_path: Chemin absolu ou relatif du fichier à lire.

    Returns:
        Contenu complet du fichier, ou un message d'erreur.
    """
    path = Path(file_path)
    if not path.exists():
        return f"[ERREUR] Fichier introuvable : {file_path}"
    if path.is_dir():
        return f"[ERREUR] C'est un répertoire, pas un fichier : {file_path}"

    try:
        content = path.read_text(encoding="utf-8")
        lines = content.splitlines()
        n = len(lines)
        return f"Fichier : {path.resolve()} ({n} lignes)\n\n{content}"
    except UnicodeDecodeError:
        return f"[ERREUR] Fichier binaire non lisible : {file_path}"
    except Exception as e:
        return f"[ERREUR] Impossible de lire '{file_path}' : {e}"


@tool
def write_project_file(file_path: str, content: str) -> str:
    """
    Crée ou remplace un fichier texte avec le contenu fourni.
    Crée automatiquement les dossiers parents si nécessaires.

    Args:
        file_path: Chemin absolu ou relatif du fichier à créer/modifier.
        content:   Contenu complet à écrire dans le fichier.

    Returns:
        Confirmation avec le chemin absolu, ou un message d'erreur.
    """
    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"[OK] Fichier écrit ({len(content):,} chars) : {path.resolve()}"
    except Exception as e:
        return f"[ERREUR] Impossible d'écrire '{file_path}' : {e}"


@tool
def search_in_files(directory: str, pattern: str, file_extension: str = "") -> str:
    """
    Recherche un pattern (texte ou regex) dans tous les fichiers d'un répertoire.
    Utile pour trouver des usages d'une fonction, des TODO, des erreurs, etc.

    Args:
        directory:       Répertoire dans lequel chercher (récursif).
        pattern:         Texte ou regex à rechercher (case-insensitive).
        file_extension:  Filtrer par extension (ex: ".py", ".ts"). Vide = tous.

    Returns:
        Liste des fichiers et lignes correspondantes, ou un message si rien trouvé.
    """
    import re
    path = Path(directory)
    if not path.exists():
        return f"[ERREUR] Répertoire introuvable : {directory}"

    ignored_dirs = {"node_modules", ".git", "__pycache__", ".venv", "venv"}
    results = []

    for p in sorted(path.rglob("*")):
        if not p.is_file():
            continue
        if any(part in ignored_dirs for part in p.parts):
            continue
        if file_extension and p.suffix != file_extension:
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            matches = [
                f"  L{i+1}: {line.strip()}"
                for i, line in enumerate(lines)
                if re.search(pattern, line, re.IGNORECASE)
            ]
            if matches:
                rel = p.relative_to(path)
                results.append(f"\n{rel}:\n" + "\n".join(matches))
        except Exception:
            continue

    if not results:
        return f"[INFO] Pattern '{pattern}' non trouvé dans {directory}"

    return f"Résultats pour '{pattern}' dans {path.resolve()}:" + "".join(results)


# ===========================================================================
# OUTILS D'EXÉCUTION
# ===========================================================================

@tool
def run_shell_command(command: str, working_dir: str = ".") -> str:
    """
    Exécute une commande shell dans un répertoire donné.
    Utile pour lancer des tests (pytest, npm test), du lint (eslint, mypy), etc.

    Args:
        command:     La commande à exécuter (ex: "npm test", "pytest -v").
        working_dir: Répertoire de travail (défaut: répertoire courant).

    Returns:
        Sortie de la commande (stdout + stderr combinés), avec le code de retour.

    ATTENTION : N'exécuter que des commandes de lecture/analyse (tests, lint).
                Éviter les commandes destructives.
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=working_dir,
            capture_output=True,
            text=True,
            timeout=120,  # 2 min max
            encoding="utf-8",
            errors="replace",
        )
        output = (result.stdout or "") + (result.stderr or "")
        status = "OK" if result.returncode == 0 else f"ERREUR (code {result.returncode})"
        return f"[{status}] Commande : {command}\nRépertoire : {working_dir}\n\n{output[:5000]}"
    except subprocess.TimeoutExpired:
        return f"[TIMEOUT] La commande a dépassé 2 minutes : {command}"
    except Exception as e:
        return f"[ERREUR] Impossible d'exécuter '{command}' : {e}"


# ===========================================================================
# OUTILS DE SAUVEGARDE
# ===========================================================================

@tool
def save_result(result_name: str, content: str, output_dir: str = "./runs/outputs") -> str:
    """
    Sauvegarde un résultat structuré dans le dossier de sorties.
    Utile pour qu'un agent enregistre son rapport, tableau ou analyse.

    Args:
        result_name: Nom du fichier de sortie (ex: "rapport_tests", "acceptance_table").
                     L'extension sera ajoutée automatiquement (.md si content contient #, .json sinon).
        content:     Contenu à sauvegarder.
        output_dir:  Répertoire de destination (créé automatiquement si nécessaire).

    Returns:
        Chemin absolu du fichier créé, ou un message d'erreur.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Détecter le format (Markdown ou JSON)
    ext = ".md" if content.strip().startswith("#") or "|" in content[:200] else ".txt"
    # Vérifier si c'est un JSON valide
    try:
        json.loads(content)
        ext = ".json"
    except (json.JSONDecodeError, ValueError):
        pass

    file_path = out_dir / f"{result_name}{ext}"
    try:
        file_path.write_text(content, encoding="utf-8")
        return f"[OK] Résultat sauvegardé : {file_path.resolve()}"
    except Exception as e:
        return f"[ERREUR] Impossible de sauvegarder '{result_name}' : {e}"


# ===========================================================================
# REGISTRE CENTRAL
# ===========================================================================

TOOL_REGISTRY: dict = {
    # Fichiers & Dossiers
    "list_project_files":  list_project_files,
    "read_project_file":   read_project_file,
    "write_project_file":  write_project_file,
    "search_in_files":     search_in_files,
    # Exécution
    "run_shell_command":   run_shell_command,
    # Sauvegarde
    "save_result":         save_result,
}


def get_tool_registry() -> dict:
    """
    Retourne le registre complet des outils disponibles.

    Usage depuis graph.py :
        registry = get_tool_registry()
        tools = [registry[name] for name in agent_def["tools"] if name in registry]
    """
    return TOOL_REGISTRY


def list_available_tools() -> str:
    """
    Retourne une description lisible de tous les outils disponibles.
    Injectée dans le prompt de l'OrchestratorAgent pour qu'il sache quoi assigner.
    """
    descriptions = []
    for name, func in TOOL_REGISTRY.items():
        doc = (func.__doc__ or "").strip().splitlines()[0]
        descriptions.append(f"  - {name:<25}: {doc}")
    return "\n".join(descriptions)
