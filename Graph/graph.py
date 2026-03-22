"""
graph.py — Agent Builder : pipeline LangGraph avec runner dynamique
--------------------------------------------------------------------
Définit le graphe d'exécution du système "agent builder".

ARCHITECTURE :

    [START]
       │
       ▼
  [orchestrator]   OrchestratorAgent (ReAct LangGraph) → produit team_plan
       │
       ▼
  [runner]         Instancie et exécute UN agent de la liste (create_react_agent)
       │
       ├─ plus d'agents dans team_plan.team ? ──────────────────▶ [runner]  (boucle)
       │
       └─ tous les agents terminés ? ──────────────────────────▶ [synthesizer]
                                                                       │
                                                                       ▼
                                                                    [END]

PRINCIPE DU RUNNER DYNAMIQUE :
    Le runner_node lit team_plan["team"][current_agent_index].
    Il instancie un agent LangGraph (create_react_agent) à la volée avec :
      - le system_prompt défini par l'orchestrateur
      - les outils sélectionnés par l'orchestrateur
      - le contexte des agents précédents (agent_outputs)
    Il stocke l'output dans agent_outputs et incrémente current_agent_index.
    LangGraph route ensuite vers runner (boucle) ou synthesizer (fin).

ÉTAT PARTAGÉ :
    AgentBuilderState = tableau blanc accessible à tous les nœuds.

PERSISTENCE SQLite :
    LangGraph sauvegarde l'état après CHAQUE nœud.
    thread_id = identifiant de session → reprise possible après crash.
"""

import sqlite3
from datetime import datetime
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage

from Graph.state import AgentBuilderState
from Utils.logger import log, log_router, log_state, log_separator

# Dossier de persistence SQLite
PERSISTENCE_DIR = Path(__file__).parent.parent / "runs"
PERSISTENCE_DIR.mkdir(exist_ok=True)
DB_PATH = str(PERSISTENCE_DIR / "agent_builder_memory.db")


# ===========================================================================
# HELPERS
# ===========================================================================

def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _log_entry(agent: str, action: str, detail: str = "") -> dict:
    """Crée une entrée de journal pour team_log."""
    return {"agent": agent, "action": action, "detail": detail, "time": _now()}


# ===========================================================================
# NŒUD 1 : ORCHESTRATOR
# ===========================================================================

def orchestrator_node(state: AgentBuilderState) -> dict:
    """
    OrchestratorAgent — analyse la mission et construit dynamiquement le team_plan.

    Lit    : user_prompt, context
    Écrit  : team_plan, current_agent_index (reset à 0)
    Modèle : Claude Sonnet (raisonnement + ReAct loop)

    C'est le seul nœud qui utilise un LLM pour décider de la STRUCTURE du pipeline.
    Tous les autres nœuds exécutent ce que l'orchestrateur a décidé.
    """
    log_separator("ORCHESTRATOR")
    log("orchestrator", "START", f"Mission reçue : {state['user_prompt'][:80]}...")

    try:
        from Agents.Agent_Orchestrator.agent import AgentOrchestrator
        agent = AgentOrchestrator()
        team_plan = agent.run(
            user_prompt=state["user_prompt"],
            context=state.get("context", ""),
        )

        team = team_plan.get("team", [])
        mission = team_plan.get("mission_summary", "?")
        agent_ids = " → ".join(a.get("agent_id", "?") for a in team)

        log("orchestrator", "OK",
            f"Équipe de {len(team)} agents : {agent_ids}")
        log_state(state)

        return {
            "team_plan": team_plan,
            "current_agent_index": 0,
            "team_log": [_log_entry("orchestrator", "team_plan_created",
                                    f"{len(team)} agents: {agent_ids}")],
        }

    except Exception as e:
        log("orchestrator", "ERROR", str(e))
        return {
            "team_plan": {"team": [], "mission_summary": state["user_prompt"], "output_format": "texte"},
            "current_agent_index": 0,
            "errors": [f"OrchestratorAgent: {e}"],
            "team_log": [_log_entry("orchestrator", "error", str(e))],
        }


# ===========================================================================
# NŒUD 2 : RUNNER (dynamique)
# ===========================================================================

def runner_node(state: AgentBuilderState) -> dict:
    """
    Runner dynamique — instancie et exécute UN agent de l'équipe.

    Lit    : team_plan, current_agent_index, agent_outputs (contexte précédent)
    Écrit  : agent_outputs (+ 1 entrée), current_agent_index (+ 1)

    Principe :
        1. Récupère la définition de l'agent courant dans team_plan["team"]
        2. Charge les outils définis par l'orchestrateur depuis le registre
        3. Construit le contexte (mission + outputs précédents)
        4. Instancie un create_react_agent LangGraph à la volée
        5. Exécute l'agent et stocke le résultat dans agent_outputs
    """
    from Agents.Agent_Orchestrator.tools import get_tool_registry
    from Agents.base_agent import BaseAgent

    idx       = state["current_agent_index"]
    team      = state["team_plan"].get("team", [])
    agent_def = team[idx]
    agent_id  = agent_def.get("agent_id", f"agent_{idx}")
    agent_name = agent_def.get("name", agent_id)
    total     = len(team)

    log_separator(f"RUNNER [{idx + 1}/{total}] {agent_name.upper()}")
    log("runner", "AGENT", f"{agent_name} — rôle : {agent_def.get('role', '?')}")

    # ── 1. Charger les outils depuis le registre ──────────────────────────
    registry = get_tool_registry()
    requested_tools = agent_def.get("tools", [])
    tools = []
    for tool_name in requested_tools:
        if tool_name in registry:
            tools.append(registry[tool_name])
        else:
            log("runner", "WARN", f"Outil '{tool_name}' non trouvé dans le registre — ignoré")

    log("runner", "INFO",
        f"Outils chargés : {', '.join(requested_tools) if requested_tools else '(aucun)'}")

    # ── 2. Construire le contexte complet ─────────────────────────────────
    mission     = state["team_plan"].get("mission_summary", "?")
    out_format  = state["team_plan"].get("output_format", "texte")
    out_path    = state["team_plan"].get("output_path", "./runs/outputs")
    context     = state.get("context", "")
    prev_outputs = state.get("agent_outputs", [])

    context_parts = [
        f"MISSION GLOBALE : {mission}",
        f"FORMAT DE SORTIE FINALE : {out_format}",
        f"DOSSIER DE SORTIE : {out_path}",
    ]
    if context.strip():
        context_parts.append(f"CONTEXTE : {context}")

    if prev_outputs:
        context_parts.append("\nOUTPUTS DES AGENTS PRÉCÉDENTS :")
        for prev in prev_outputs:
            prev_id     = prev.get("agent_id", "?")
            prev_output = prev.get("output", "")
            context_parts.append(
                f"\n{'─' * 40}\n{prev_id.upper()} :\n{'─' * 40}\n{prev_output[:3000]}"
                + ("..." if len(prev_output) > 3000 else "")
            )

    context_parts.append(
        f"\n{'─' * 40}\n"
        f"TON RÔLE : {agent_def.get('role', '?')}\n"
        f"Commence maintenant ta tâche."
    )
    full_context = "\n\n".join(context_parts)

    # ── 3. Instancier et exécuter l'agent dynamiquement ───────────────────
    try:
        config_name = agent_def.get("config", "config_claude")
        base = BaseAgent(config_name, agent_name=agent_id)

        system_prompt = agent_def.get("system_prompt", f"Tu es {agent_name}. {agent_def.get('role', '')}")

        react_agent = create_react_agent(
            model=base.llm,
            tools=tools,
            prompt=SystemMessage(content=system_prompt),
        )

        log("runner", "INFO", f"Agent instancié — modèle : {base.config.get('model', '?')}")
        log("runner", "INFO", "Exécution en cours...")

        result = react_agent.invoke(
            {"messages": [("human", full_context)]},
            config={"recursion_limit": 50},
        )

        last_message = result["messages"][-1].content
        log("runner", "OK",
            f"{agent_name} terminé — {len(last_message):,} chars de sortie")

        return {
            "current_agent_index": idx + 1,
            "agent_outputs": [{"agent_id": agent_id, "output": last_message, "status": "ok"}],
            "team_log": [_log_entry(agent_id, "completed",
                                    f"output: {len(last_message)} chars")],
        }

    except Exception as e:
        log("runner", "ERROR", f"{agent_name} — {e}")
        error_output = f"[ERREUR] {agent_name} a échoué : {e}"
        return {
            "current_agent_index": idx + 1,
            "agent_outputs": [{"agent_id": agent_id, "output": error_output, "status": "error"}],
            "errors": [f"{agent_id}: {e}"],
            "team_log": [_log_entry(agent_id, "error", str(e))],
        }


# ===========================================================================
# NŒUD 3 : SYNTHESIZER
# ===========================================================================

def synthesizer_node(state: AgentBuilderState) -> dict:
    """
    SynthesizerAgent — consolide tous les agent_outputs en résultat final.

    Lit    : team_plan, agent_outputs, context
    Écrit  : final_output
    Modèle : Claude Sonnet (consolidation + save_result)
    """
    log_separator("SYNTHESIZER")
    log("synthesizer", "START", "Consolidation des outputs de l'équipe...")

    try:
        from Agents.Agent_Orchestrator.agent import AgentSynthesizer
        agent = AgentSynthesizer()
        final = agent.run(
            team_plan=state["team_plan"],
            agent_outputs=state.get("agent_outputs", []),
            context=state.get("context", ""),
        )

        out_format = final.get("format", "texte")
        log("synthesizer", "OK", f"Résultat final produit — format : {out_format}")
        log_state(state)

        return {
            "final_output": final,
            "team_log": [_log_entry("synthesizer", "output_produced", out_format)],
        }

    except Exception as e:
        log("synthesizer", "ERROR", str(e))
        return {
            "final_output": {"content": f"[ERREUR synthesizer] {e}", "format": "error"},
            "errors": [f"SynthesizerAgent: {e}"],
            "team_log": [_log_entry("synthesizer", "error", str(e))],
        }


# ===========================================================================
# ROUTEURS — CONDITIONAL EDGES
# ===========================================================================

def route_after_runner(state: AgentBuilderState) -> str:
    """
    Routeur après le runner_node.

    Si current_agent_index < len(team) → "runner"  (il reste des agents à exécuter)
    Sinon                              → "synthesizer" (tous les agents sont terminés)

    C'est ce routeur qui crée la BOUCLE DYNAMIQUE du pipeline.
    Le nombre d'itérations dépend de la taille de team_plan["team"],
    décidée dynamiquement par l'OrchestratorAgent.
    """
    idx  = state.get("current_agent_index", 0)
    team = state.get("team_plan", {}).get("team", [])
    total = len(team)

    if idx < total:
        next_agent = team[idx].get("agent_id", f"agent_{idx}")
        log_router("runner", "runner",
                   f"agent suivant : {next_agent} ({idx + 1}/{total})")
        return "runner"

    log_router("runner", "synthesizer",
               f"tous les {total} agents terminés → consolidation")
    return "synthesizer"


# ===========================================================================
# CONSTRUCTION DU GRAPHE
# ===========================================================================

def build_graph():
    """
    Construit et compile le graphe LangGraph Agent Builder.

    Nœuds :
        orchestrator → runner (boucle) → synthesizer

    Le nombre de passages dans runner_node est dynamique :
    il dépend du team_plan produit par l'OrchestratorAgent.

    Usage :
        graph = build_graph()
        result = graph.invoke(
            {
                "user_prompt": "Tester une app et créer un tableau de recette",
                "context": "Le projet est dans /chemin/vers/app",
            },
            config={"configurable": {"thread_id": "session-001"}}
        )
        print(result["final_output"]["content"])
    """
    builder = StateGraph(AgentBuilderState)

    # --- Nœuds ---
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("runner",       runner_node)
    builder.add_node("synthesizer",  synthesizer_node)

    # --- Edges fixes ---
    builder.add_edge(START,           "orchestrator")
    builder.add_edge("orchestrator",  "runner")
    builder.add_edge("synthesizer",   END)

    # --- Edge conditionnel : boucle runner → runner | synthesizer ---
    builder.add_conditional_edges(
        "runner",
        route_after_runner,
        {
            "runner":      "runner",      # il reste des agents → boucle
            "synthesizer": "synthesizer", # tous terminés → consolidation
        }
    )

    # --- Persistence SQLite ---
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    graph = builder.compile(checkpointer=checkpointer)
    log("graph", "OK", f"Agent Builder compilé — persistence : {DB_PATH}")
    return graph
