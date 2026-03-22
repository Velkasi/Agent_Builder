"""
main.py — Point d'entrée du Agent Builder
------------------------------------------
Lance le pipeline LangGraph Agent Builder depuis la CLI.

USAGE :
    python main.py

    L'interface pose deux questions :
      1. Quelle est votre mission ? (langage naturel)
      2. Contexte additionnel ? (chemin de projet, contraintes, etc.)

    Ensuite, le pipeline :
      1. OrchestratorAgent (ReAct LangGraph) → interprète la mission → construit l'équipe
      2. Runner (boucle dynamique)           → exécute chaque agent de l'équipe
      3. SynthesizerAgent                    → consolide les outputs → fichier final

EXEMPLES DE MISSIONS :
    "Tester et corriger une application Python en créant un tableau de recette"
    "Analyser la qualité du code d'un projet et produire un rapport"
    "Générer la documentation complète d'une API REST"
    "Résumer et indexer tous les fichiers d'un dossier"

RÉSULTAT :
    Le fichier final est sauvegardé dans runs/outputs/
    Le log complet est dans runs/workflow.log
"""

import sys
import uuid
from pathlib import Path

# UTF-8 pour la console Windows
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from Graph.graph import build_graph
from Utils.logger import log, log_separator


# ===========================================================================
# HELPERS
# ===========================================================================

SEPARATOR = "=" * 60


def print_banner():
    """Affiche la bannière de bienvenue."""
    print(f"\n{SEPARATOR}")
    print("  🤖  Agent Builder — Powered by LangGraph")
    print("  Décris ta mission → une équipe d'agents est créée à la volée")
    print(f"{SEPARATOR}\n")


def ask(question: str, required: bool = True, default: str = "") -> str:
    """Pose une question et retourne la réponse (avec validation si required)."""
    hint = f" (Entrée pour passer)" if not required else ""
    while True:
        try:
            print(f"\n{question}{hint}")
            answer = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nAu revoir.")
            sys.exit(0)

        if answer.lower() in ("exit", "quit", "sortir"):
            print("Au revoir.")
            sys.exit(0)

        if answer:
            return answer
        elif not required:
            return default
        else:
            print("  (réponse obligatoire — décris ta mission)")


def print_final_output(result: dict):
    """Affiche proprement le résultat final."""
    final = result.get("final_output", {})
    team_plan = result.get("team_plan", {})
    agent_outputs = result.get("agent_outputs", [])
    errors = result.get("errors", [])

    print(f"\n{SEPARATOR}")
    print("  ✅  MISSION ACCOMPLIE")
    print(f"{SEPARATOR}")

    # Résumé de l'équipe
    team = team_plan.get("team", [])
    if team:
        print(f"\n📋 Équipe de {len(team)} agents :")
        for i, a in enumerate(team, 1):
            status = "✓" if any(o.get("agent_id") == a["agent_id"] and o.get("status") == "ok"
                                for o in agent_outputs) else "✗"
            print(f"   {i}. {status} {a.get('name', a['agent_id'])} — {a.get('role', '')}")

    # Erreurs éventuelles
    if errors:
        print(f"\n⚠️  Erreurs rencontrées ({len(errors)}) :")
        for err in errors:
            print(f"   · {err[:100]}")

    # Résultat final
    if final.get("content"):
        print(f"\n📄 Résultat final (format : {final.get('format', '?')}) :")
        print(f"{'─' * 60}")
        print(final["content"][:2000])
        if len(final.get("content", "")) > 2000:
            print(f"\n... (tronqué — voir runs/outputs/ pour le fichier complet)")

    print(f"\n📁 Fichiers générés dans : ./runs/outputs/")
    print(f"📝 Log complet dans       : ./runs/workflow.log")
    print(f"{SEPARATOR}\n")


# ===========================================================================
# POINT D'ENTRÉE
# ===========================================================================

def main():
    print_banner()

    # ── Étape 1 : Saisie de la mission ────────────────────────────────────
    print("Exemples de missions :")
    print("  · Tester et corriger une application Python, créer un tableau de recette")
    print("  · Analyser la qualité du code d'un projet et produire un rapport")
    print("  · Générer la documentation d'une API REST depuis les fichiers sources")
    print("  · Résumer et indexer tous les fichiers d'un dossier\n")

    user_prompt = ask("🎯 Quelle est ta mission ? (langage naturel)", required=True)

    context = ask(
        "📂 Contexte additionnel ? (chemin du projet, contraintes, format souhaité...)",
        required=False,
        default="",
    )

    # ── Étape 2 : Confirmation ────────────────────────────────────────────
    print(f"\n{SEPARATOR}")
    print(f"  Mission  : {user_prompt}")
    if context:
        print(f"  Contexte : {context}")
    print(f"{SEPARATOR}")

    try:
        confirm = input("\nLancer le pipeline ? [Entrée pour confirmer / 'non' pour annuler] > ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nAu revoir.")
        sys.exit(0)

    if confirm.lower() in ("non", "no", "n", "annuler", "cancel"):
        print("Pipeline annulé.")
        sys.exit(0)

    # ── Étape 3 : Lancement du pipeline ───────────────────────────────────
    print(f"\n{SEPARATOR}")
    print("  Lancement du pipeline Agent Builder...")
    print(f"{SEPARATOR}\n")

    log_separator("DÉMARRAGE")
    log("graph", "START", f"Mission : {user_prompt[:80]}")

    try:
        graph = build_graph()
        thread_id = f"session-{uuid.uuid4().hex[:8]}"

        result = graph.invoke(
            {
                "user_prompt": user_prompt,
                "context": context,
                "agent_outputs": [],
                "team_log": [],
                "errors": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )

        log_separator("TERMINÉ")
        log("graph", "OK", f"Pipeline terminé — thread : {thread_id}")

        print_final_output(result)

    except KeyboardInterrupt:
        print("\n\nPipeline interrompu par l'utilisateur.")
        sys.exit(0)
    except Exception as e:
        log("graph", "ERROR", str(e))
        print(f"\n❌ Erreur critique : {e}")
        print("Vérifiez les clés API dans Config/ et les logs dans runs/workflow.log")
        raise


if __name__ == "__main__":
    main()
