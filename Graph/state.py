"""
state.py — État partagé du workflow Agent Builder
--------------------------------------------------
Le STATE est le "tableau blanc" que tout le pipeline partage.
Il suit la construction et l'exécution de l'équipe d'agents dynamiques.

FLUX DU PIPELINE :

    [START]
       │
       ▼
  [orchestrator]   ← LLM ReAct → produit team_plan (qui sont les agents, dans quel ordre)
       │
       ▼
  [runner]         ← LangGraph node → exécute UN agent de la liste
       │
       ├── plus d'agents ?  → [runner]      (boucle via conditional edge)
       │
       └── tous terminés ?  → [synthesizer]
                                  │
                                  ▼
                               [END]

MÉMOIRE DE L'ÉQUIPE :
    - team_plan          = le plan produit par l'orchestrateur (liste des agents)
    - current_agent_index = curseur → quel agent du plan est en cours
    - agent_outputs       = sorties accumulées de chaque agent
    - final_output        = résultat consolidé produit par le synthesizer

Annotation `Annotated[list, add]` :
    Ces champs s'ACCUMULENT — chaque agent AJOUTE ses éléments sans écraser.
    Utilisé pour agent_outputs, team_log, errors.
"""

from typing import TypedDict, Annotated
from operator import add


class AgentBuilderState(TypedDict):
    """
    État global du pipeline Agent Builder — mémoire partagée.

    ┌─────────────────────────────────────────────────────────────┐
    │  ENTRÉES UTILISATEUR                                        │
    │    user_prompt    : mission en langage naturel              │
    │    context        : informations contextuelles optionnelles  │
    └─────────────────────────────────────────────────────────────┘
    ┌─────────────────────────────────────────────────────────────┐
    │  PLAN DE L'ORCHESTRATEUR                                    │
    │    team_plan      : {"mission_summary", "team": [...], ...} │
    └─────────────────────────────────────────────────────────────┘
    ┌─────────────────────────────────────────────────────────────┐
    │  ÉTAT DU RUNNER (dynamique)                                 │
    │    current_agent_index : curseur → index dans team_plan.team│
    │    agent_outputs       : sorties accumulées de chaque agent │
    └─────────────────────────────────────────────────────────────┘
    ┌─────────────────────────────────────────────────────────────┐
    │  RÉSULTAT FINAL                                             │
    │    final_output   : résultat consolidé par le synthesizer   │
    └─────────────────────────────────────────────────────────────┘
    ┌─────────────────────────────────────────────────────────────┐
    │  SUIVI DU PIPELINE                                          │
    │    team_log       : journal de bord accumulé (qui/quoi/why) │
    │    errors         : erreurs rencontrées (liste accumulée)   │
    └─────────────────────────────────────────────────────────────┘
    """

    # --- ENTRÉES UTILISATEUR ---
    user_prompt: str
    context: str    # Ex: "Le projet est dans /chemin/app", contraintes, etc.

    # --- PLAN DE L'ORCHESTRATEUR ---
    # Produit par OrchestratorAgent (ReAct LangGraph)
    # Format : {
    #   "mission_summary": "Tester et corriger l'app, produire un tableau de recette",
    #   "output_format": "acceptance_table",
    #   "output_path": "./runs/outputs",
    #   "team": [
    #     {
    #       "agent_id": "tester",
    #       "name": "Agent Testeur",
    #       "role": "Analyse le code et identifie les bugs",
    #       "config": "config_claude",
    #       "system_prompt": "...",
    #       "tools": ["list_project_files", "read_project_file"],
    #       "depends_on": []
    #     },
    #     { "agent_id": "table_writer", ..., "depends_on": ["tester"] }
    #   ]
    # }
    team_plan: dict

    # --- ÉTAT DU RUNNER ---
    # Index de l'agent actuellement en cours dans team_plan["team"]
    # Démarre à 0, incrémenté par chaque runner_node
    # Quand current_agent_index == len(team), on route vers synthesizer
    current_agent_index: int

    # Sorties accumulées — chaque runner_node en ajoute une entrée
    # Format : [{"agent_id": "tester", "output": "...", "status": "ok"}]
    agent_outputs: Annotated[list[dict], add]

    # --- RÉSULTAT FINAL ---
    # Produit par SynthesizerAgent après tous les agents de l'équipe
    # Format : {"content": "...", "format": "acceptance_table", "mission": "..."}
    final_output: dict

    # --- SUIVI DU PIPELINE ---
    # Journal de bord accumulé — chaque nœud y ajoute une entrée
    # Format : {"agent": "runner", "action": "completed", "detail": "...", "time": "..."}
    team_log: Annotated[list[dict], add]

    # Erreurs rencontrées (liste accumulée — jamais écrasée)
    errors: Annotated[list[str], add]
