"""
agent.py — OrchestratorAgent + SynthesizerAgent
-------------------------------------------------
ORCHESTRATORAGENT :
    L'orchestrateur EST un agent LangGraph (create_react_agent) avec des outils
    spécialisés pour construire un team_plan. Il analyse la mission, consulte
    les outils disponibles, et assemble l'équipe agent par agent via ses tools.

    POURQUOI UN REACT AGENT (LangGraph) ET PAS UN SIMPLE LLM.INVOKE() ?
    ─────────────────────────────────────────────────────────────────────
    Un simple llm.invoke() produit un JSON en un seul shot → pas de vérification.
    Un ReAct agent LangGraph peut ITÉRER :
      - Tour 1 : appeler get_available_tools() pour voir ce qui est disponible
      - Tour 2 : ajouter les agents un par un via add_agent_to_team()
      - Tour 3 : valider la cohérence puis finalize_team()
    C'est plus fiable, plus flexible, et on peut ajouter des tools de validation.

    POURQUOI PAS UN GRAPHE STATIQUE POUR ORCHESTRER ?
    ───────────────────────────────────────────────────
    Un graphe LangGraph statique a des nœuds FIXES décidés à la compilation.
    On ne peut pas créer dynamiquement un nœud "Agent_Testeur_Nouveau" à partir
    d'un input CLI. C'est pour ça qu'un LLM est nécessaire à cette étape :
    il interprète l'intention et génère la configuration de l'équipe.

    Résumé de l'architecture :
        LLM ReAct (Orchestrateur) → produit le team_plan
        LangGraph (graph.py)      → exécute ce plan dynamiquement

    Input  : user_prompt (langage naturel) + context (optionnel)
    Output : team_plan JSON (structure + agents + outils)

SYNTHESIZERAGENT :
    Dernier nœud du graphe. Consolide les sorties de tous les agents de l'équipe
    en un résultat final (tableau, rapport, analyse, code, etc.).

MODÈLE : config_claude (Claude Sonnet) — meilleur pour le raisonnement complexe
"""

import json
import re
from pathlib import Path
from typing import Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from Agents.base_agent import BaseAgent
from Agents.Agent_Orchestrator.tools import list_available_tools, save_result
from Utils.logger import log, log_error


# ===========================================================================
# OUTILS SPÉCIFIQUES À L'ORCHESTRATEUR
# Ces outils permettent à l'OrchestratorAgent de construire le team_plan
# de façon ITÉRATIVE plutôt qu'en un seul appel LLM non vérifié.
# ===========================================================================

# Accumulateur partagé — rempli par les tool calls de l'OrchestratorAgent
_team_plan_accumulator: dict = {}


@tool
def get_available_tools() -> str:
    """
    Retourne la liste complète des outils disponibles pour les agents.
    À appeler en premier pour savoir quoi assigner à chaque agent de l'équipe.
    """
    return f"OUTILS DISPONIBLES POUR LES AGENTS :\n{list_available_tools()}"


@tool
def add_agent_to_team(
    agent_id: Annotated[str, "Identifiant unique snake_case (ex: 'tester', 'doc_writer')"],
    name: Annotated[str, "Nom lisible de l'agent (ex: 'Agent Testeur')"],
    role: Annotated[str, "Rôle de l'agent dans l'équipe (1 phrase claire)"],
    system_prompt: Annotated[str, "System prompt complet donné à l'agent. Précise ses inputs, outputs, et format de réponse."],
    tools: Annotated[list[str], "Liste des noms d'outils à donner à cet agent (doit être dans get_available_tools)"],
    config: Annotated[str, "Config LLM à utiliser : 'config_claude' (défaut) ou 'config_groq' (rapide)"] = "config_claude",
) -> str:
    """
    Ajoute un agent à l'équipe en cours de construction.
    Les agents seront exécutés dans l'ordre où ils sont ajoutés.
    Chaque agent reçoit automatiquement les outputs des agents précédents.
    """
    global _team_plan_accumulator
    if "team" not in _team_plan_accumulator:
        _team_plan_accumulator["team"] = []

    agent_def = {
        "agent_id": agent_id,
        "name": name,
        "role": role,
        "config": config,
        "system_prompt": system_prompt,
        "tools": tools,
        "depends_on": [a["agent_id"] for a in _team_plan_accumulator["team"]],
    }
    _team_plan_accumulator["team"].append(agent_def)

    idx = len(_team_plan_accumulator["team"])
    return (
        f"[OK] Agent '{agent_id}' ajouté en position {idx} de l'équipe.\n"
        f"  Rôle   : {role}\n"
        f"  Outils : {', '.join(tools) if tools else '(aucun)'}\n"
        f"  Dépend de : {', '.join(agent_def['depends_on']) or '(premier agent)'}"
    )


@tool
def finalize_team(
    mission_summary: Annotated[str, "Résumé concis de la mission en 1-2 phrases"],
    output_format: Annotated[str, "Format du résultat final (ex: acceptance_table, rapport, analyse, code)"],
    output_path: Annotated[str, "Dossier de sortie pour les fichiers produits"] = "./runs/outputs",
) -> str:
    """
    Finalise le team_plan et retourne le JSON complet.
    À appeler après avoir ajouté tous les agents avec add_agent_to_team.
    """
    global _team_plan_accumulator
    team = _team_plan_accumulator.get("team", [])

    _team_plan_accumulator.update({
        "mission_summary": mission_summary,
        "output_format": output_format,
        "output_path": output_path,
    })

    n = len(team)
    agent_ids = " → ".join(a["agent_id"] for a in team)
    return (
        f"[OK] Team plan finalisé — {n} agent(s) : {agent_ids}\n"
        f"Mission   : {mission_summary}\n"
        f"Format    : {output_format}\n"
        f"Sortie    : {output_path}\n\n"
        f"JSON complet :\n{json.dumps(_team_plan_accumulator, ensure_ascii=False, indent=2)}"
    )


ORCHESTRATOR_TOOLS = [get_available_tools, add_agent_to_team, finalize_team]


# ===========================================================================
# SYSTEM PROMPT ORCHESTRATEUR
# ===========================================================================

ORCHESTRATOR_SYSTEM_PROMPT = """Tu es OrchestratorAgent, le chef d'orchestre d'un système multi-agents générique.

TON RÔLE :
Analyser une mission utilisateur et construire dynamiquement l'équipe d'agents la plus adaptée.
Tu utilises tes outils pour assembler l'équipe étape par étape.

SÉQUENCE OBLIGATOIRE :
1. Appelle get_available_tools() pour voir les outils disponibles
2. Réfléchis à la meilleure équipe d'agents pour la mission
3. Ajoute chaque agent avec add_agent_to_team() dans l'ordre d'exécution
4. Finalise avec finalize_team() pour valider le plan

PRINCIPE FONDAMENTAL :
Tu crées librement la bonne équipe selon la mission. Pas d'agents pré-définis.
- Mission "tester et corriger une app" → tester, fixer, table_writer
- Mission "analyser la qualité du code" → code_reader, analyzer, reporter
- Mission "documenter une API" → api_reader, doc_generator, readme_writer
- Mission "traiter des données CSV" → data_reader, transformer, summarizer

RÈGLES DE CONCEPTION :
1. Chaque agent a UNE seule responsabilité claire
2. L'ordre = ordre d'exécution (les agents lisent les outputs précédents)
3. Donne seulement les outils NÉCESSAIRES (principe du moindre privilège)
4. Le system_prompt de chaque agent doit préciser :
   - Son rôle exact et ce qu'il reçoit en entrée (outputs des agents précédents)
   - Ce qu'il doit produire (format de sortie concret)
5. Minimum 1 agent, maximum 6 agents par équipe"""


# ===========================================================================
# ORCHESTRATOR AGENT
# ===========================================================================

class AgentOrchestrator(BaseAgent):
    """
    OrchestratorAgent — construit le team_plan via un ReAct agent LangGraph.

    Contrairement à un simple llm.invoke(), ce ReAct agent peut ITÉRER :
    - Il appelle get_available_tools() pour voir ce qui est disponible
    - Il ajoute chaque agent un par un via add_agent_to_team()
    - Il finalise le plan avec finalize_team()

    Cela rend la construction du plan plus fiable et vérifiable.

    Usage depuis graph.py (orchestrator_node) :
        agent = AgentOrchestrator()
        team_plan = agent.run(
            user_prompt="Tester et corriger une application en créant un tableau de recette",
            context="Le projet est dans /chemin/vers/app"
        )
    """

    def __init__(self):
        super().__init__("config_claude", agent_name="orchestrator")

        # Le ReAct agent LangGraph — utilise les tools d'orchestration
        self._react_agent = create_react_agent(
            model=self.llm,
            tools=ORCHESTRATOR_TOOLS,
            prompt=SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
        )
        log("orchestrator", "INFO", f"Prêt (ReAct LangGraph) — {len(ORCHESTRATOR_TOOLS)} outils d'orchestration")

    def run(self, user_prompt: str, context: str = "") -> dict:
        """
        Analyse la mission et génère le team_plan via le ReAct loop LangGraph.

        Args:
            user_prompt : description de la mission en langage naturel
            context     : informations contextuelles (chemin de projet, contraintes, etc.)

        Returns:
            dict — team_plan complet avec la liste des agents à instancier
        """
        global _team_plan_accumulator
        _team_plan_accumulator = {}  # Reset pour chaque nouvelle mission

        # Message envoyé au ReAct agent
        message_parts = [f"MISSION : {user_prompt}"]
        if context.strip():
            message_parts.append(f"CONTEXTE : {context}")
        message_parts.append(
            "\nConstruit l'équipe d'agents la plus adaptée pour cette mission. "
            "Commence par get_available_tools(), puis add_agent_to_team() pour chaque agent, "
            "puis finalize_team()."
        )
        full_message = "\n\n".join(message_parts)

        log("orchestrator", "INFO", "Construction de l'équipe en cours (ReAct loop)...")
        result = self._react_agent.invoke(
            {"messages": [("human", full_message)]},
            config={"recursion_limit": 30},
        )

        # Le team_plan est dans l'accumulateur global (rempli par les tool calls)
        team_plan = dict(_team_plan_accumulator)

        # Fallback si l'accumulateur est vide (parse erreur du ReAct)
        if not team_plan.get("team"):
            log("orchestrator", "WARN", "Accumul­ateur vide — tentative d'extraction du JSON de la réponse")
            last_msg = result["messages"][-1].content
            team_plan = _extract_json_fallback(last_msg)

        # Log du résultat
        team = team_plan.get("team", [])
        if team:
            agent_names = " → ".join(a.get("agent_id", "?") for a in team)
            log("orchestrator", "OK",
                f"Équipe de {len(team)} agents prête : {agent_names}")
        else:
            log("orchestrator", "WARN", "Aucun agent dans le team_plan")

        return team_plan


def _extract_json_fallback(text: str) -> dict:
    """Fallback : tente d'extraire un JSON de la réponse texte."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for pattern in [
        r"```(?:json)?\s*(\{.*?\})\s*```",
        r"\{.*\}",
    ]:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1) if "(" in pattern else match.group(0))
            except json.JSONDecodeError:
                continue
    return {"mission_summary": "Mission inconnue", "team": [], "output_format": "texte"}


# ===========================================================================
# SYNTHESIZER AGENT
# ===========================================================================

SYNTHESIZER_SYSTEM_PROMPT = """Tu es SynthesizerAgent, le dernier maillon du pipeline multi-agents.

TON RÔLE :
Consolider les outputs de tous les agents de l'équipe en un résultat final
cohérent, structuré et directement utilisable.

SÉQUENCE :
1. Analyse la mission et le format de sortie attendu
2. Lis les outputs de chaque agent précédent
3. Produis un document final de haute qualité dans le format demandé :
   - acceptance_table → tableau Markdown avec colonnes : ID | Fonctionnalité | Scénario | Attendu | Observé | Statut | Notes
   - rapport         → rapport structuré avec sections (Résumé, Analyse, Recommandations)
   - analyse         → synthèse analytique avec données et conclusions
   - code            → code propre et commenté
4. Utilise save_result pour sauvegarder le fichier final

RÈGLE : Ne réinvente pas ce qui a déjà été fait par les agents. Consolide et structure."""


class AgentSynthesizer(BaseAgent):
    """
    SynthesizerAgent — consolide tous les agent_outputs en résultat final.

    Usage depuis graph.py (synthesizer_node) :
        agent = AgentSynthesizer()
        final = agent.run(
            team_plan={"mission_summary": "...", "output_format": "acceptance_table"},
            agent_outputs=[{"agent_id": "tester", "output": "..."}, ...],
            context="..."
        )
    """

    def __init__(self):
        super().__init__("config_claude", agent_name="synthesizer")
        self._react_agent = create_react_agent(
            model=self.llm,
            tools=[save_result],
            prompt=SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
        )
        log("synthesizer", "INFO", "Prêt (ReAct LangGraph) — outil : save_result")

    def run(
        self,
        team_plan: dict,
        agent_outputs: list[dict],
        context: str = "",
    ) -> dict:
        """
        Produit le résultat final consolidé depuis tous les agent_outputs.

        Args:
            team_plan      : plan de l'équipe (mission_summary, output_format, output_path)
            agent_outputs  : outputs de chaque agent [{"agent_id": "...", "output": "..."}]
            context        : contexte additionnel

        Returns:
            dict — {"content": "...", "format": "...", "mission": "..."}
        """
        # Construire le contexte complet pour le synthesizer
        outputs_text = ""
        for out in agent_outputs:
            agent_id = out.get("agent_id", "?")
            output   = out.get("output", "")
            outputs_text += f"\n\n{'─'*50}\nOUTPUT DE {agent_id.upper()} :\n{'─'*50}\n{output}"

        out_path = team_plan.get("output_path", "./runs/outputs")
        out_format = team_plan.get("output_format", "rapport")
        mission = team_plan.get("mission_summary", "Mission inconnue")

        message = (
            f"MISSION : {mission}\n"
            f"FORMAT ATTENDU : {out_format}\n"
            f"DOSSIER DE SORTIE : {out_path}"
            + (f"\nCONTEXTE : {context}" if context else "")
            + f"\n\nOUTPUTS DES AGENTS :{outputs_text}"
            + f"\n\nProduis maintenant le résultat final en format '{out_format}'. "
              f"Utilise save_result avec output_dir='{out_path}' pour sauvegarder."
        )

        log("synthesizer", "INFO", "Consolidation des outputs en cours...")
        result = self._react_agent.invoke(
            {"messages": [("human", message)]},
            config={"recursion_limit": 20},
        )

        last_message = result["messages"][-1].content
        log("synthesizer", "OK", f"Résultat final produit — {len(last_message)} chars")

        return {
            "content": last_message,
            "format": out_format,
            "mission": mission,
        }
