#!/usr/bin/env python3
"""
French LLM Inference Benchmark for Ollama Models

This script tests various small LLM models for French conversation quality.
It evaluates:
- Response speed (tokens/second)
- French language quality
- Conversation coherence (staying on topic)
- Response relevance

Each model is tested with 10 different French conversation topics,
with 8 turns per conversation maintaining full conversation history.
"""

import os
import json
import time
import subprocess
import statistics
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import re

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Warning: ollama package not installed. Run: pip install ollama")

try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
    from rich.panel import Panel
    from rich.markdown import Markdown
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Warning: rich package not installed. Run: pip install rich")

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0  # For consistent results
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    print("Warning: langdetect not installed. Run: pip install langdetect")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not installed. Run: pip install pandas")

# Initialize console for rich output
console = Console() if RICH_AVAILABLE else None


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

MODELS_TO_TEST = [
    # DeepSeek
    {"name": "deepseek-r1:1.5b", "family": "deepseek-r1", "size_b": 1.5},

    # Gemma 3
    {"name": "gemma3:1b", "family": "gemma3", "size_b": 1.0},
    {"name": "gemma3:4b", "family": "gemma3", "size_b": 4.0},

    # Gemma 3n (edge models)
    {"name": "gemma3n:e2b", "family": "gemma3n", "size_b": 2.0},
    {"name": "gemma3n:e4b", "family": "gemma3n", "size_b": 4.0},

    # Qwen 3
    {"name": "qwen3:0.6b", "family": "qwen3", "size_b": 0.6},
    {"name": "qwen3:1.7b", "family": "qwen3", "size_b": 1.7},
    {"name": "qwen3:4b", "family": "qwen3", "size_b": 4.0},

    # Llama 3.2
    {"name": "llama3.2:1b", "family": "llama3.2", "size_b": 1.0},
    {"name": "llama3.2:3b", "family": "llama3.2", "size_b": 3.0},

    # Llama 3.1
    {"name": "llama3.1:8b", "family": "llama3.1", "size_b": 8.0},

    # Llama 3
    {"name": "llama3:8b", "family": "llama3", "size_b": 8.0},

    # Llama 2
    {"name": "llama2:7b", "family": "llama2", "size_b": 7.0},

    # Mistral
    {"name": "mistral:7b", "family": "mistral", "size_b": 7.0},

    # Qwen 2.5 (with tools support)
    {"name": "qwen2.5:0.5b", "family": "qwen2.5", "size_b": 0.5},
    {"name": "qwen2.5:1.5b", "family": "qwen2.5", "size_b": 1.5},
    {"name": "qwen2.5:3b", "family": "qwen2.5", "size_b": 3.0},
    {"name": "qwen2.5:7b", "family": "qwen2.5", "size_b": 7.0},

    # Phi 3
    {"name": "phi3:3.8b", "family": "phi3", "size_b": 3.8},

    # Phi 4 Mini
    {"name": "phi4-mini:3.8b", "family": "phi4-mini", "size_b": 3.8},

    # Phi 2
    {"name": "phi:2.7b", "family": "phi2", "size_b": 2.7},

    # Dolphin Phi
    {"name": "dolphin-phi:2.7b", "family": "dolphin-phi", "size_b": 2.7},

    # Gemma 2
    {"name": "gemma2:2b", "family": "gemma2", "size_b": 2.0},
    {"name": "gemma2:9b", "family": "gemma2", "size_b": 9.0},

    # Gemma (original)
    {"name": "gemma:2b", "family": "gemma", "size_b": 2.0},
    {"name": "gemma:7b", "family": "gemma", "size_b": 7.0},

    # Qwen (original)
    {"name": "qwen:0.5b", "family": "qwen", "size_b": 0.5},
    {"name": "qwen:1.8b", "family": "qwen", "size_b": 1.8},
    {"name": "qwen:4b", "family": "qwen", "size_b": 4.0},
    {"name": "qwen:7b", "family": "qwen", "size_b": 7.0},

    # Qwen 2
    {"name": "qwen2:0.5b", "family": "qwen2", "size_b": 0.5},
    {"name": "qwen2:1.5b", "family": "qwen2", "size_b": 1.5},
    {"name": "qwen2:7b", "family": "qwen2", "size_b": 7.0},

    # TinyLlama
    {"name": "tinyllama:1.1b", "family": "tinyllama", "size_b": 1.1},

    # TinyDolphin
    {"name": "tinydolphin:1.1b", "family": "tinydolphin", "size_b": 1.1},

    # Falcon 3
    {"name": "falcon3:1b", "family": "falcon3", "size_b": 1.0},
    {"name": "falcon3:3b", "family": "falcon3", "size_b": 3.0},
    {"name": "falcon3:7b", "family": "falcon3", "size_b": 7.0},

    # Granite 3.1 MOE (tools)
    {"name": "granite3.1-moe:1b", "family": "granite3.1-moe", "size_b": 1.0},
    {"name": "granite3.1-moe:3b", "family": "granite3.1-moe", "size_b": 3.0},

    # Granite 3 MOE
    {"name": "granite3-moe:1b", "family": "granite3-moe", "size_b": 1.0},
    {"name": "granite3-moe:3b", "family": "granite3-moe", "size_b": 3.0},

    # Granite 3.3
    {"name": "granite3.3:2b", "family": "granite3.3", "size_b": 2.0},
    {"name": "granite3.3:8b", "family": "granite3.3", "size_b": 8.0},

    # Granite 4 (tools)
    {"name": "granite4:3b", "family": "granite4", "size_b": 3.0},

    # Orca Mini
    {"name": "orca-mini:3b", "family": "orca-mini", "size_b": 3.0},
    {"name": "orca-mini:7b", "family": "orca-mini", "size_b": 7.0},

    # DeepScaler
    {"name": "deepscaler:1.5b", "family": "deepscaler", "size_b": 1.5},

    # Hermes 3
    {"name": "hermes3:3b", "family": "hermes3", "size_b": 3.0},
    {"name": "hermes3:8b", "family": "hermes3", "size_b": 8.0},

    # SmolLM
    {"name": "smollm:135m", "family": "smollm", "size_b": 0.135},
    {"name": "smollm:360m", "family": "smollm", "size_b": 0.360},
    {"name": "smollm:1.7b", "family": "smollm", "size_b": 1.7},

    # BGE-M3 (embedding model - may not work for chat)
    {"name": "bge-m3:567m", "family": "bge-m3", "size_b": 0.567},

    # Nemotron Mini
    {"name": "nemotron-mini:4b", "family": "nemotron-mini", "size_b": 4.0},

    # Llama Guard 3
    {"name": "llama-guard3:1b", "family": "llama-guard3", "size_b": 1.0},
    {"name": "llama-guard3:8b", "family": "llama-guard3", "size_b": 8.0},
]


# =============================================================================
# FRENCH CONVERSATION TOPICS (10 topics, 8 turns each)
# =============================================================================

FRENCH_CONVERSATION_TOPICS = [
    {
        "id": 1,
        "theme": "Cuisine Française",
        "description": "Discussion sur la gastronomie et les traditions culinaires françaises",
        "turns": [
            {"role": "user", "content": "Bonjour! Je voudrais apprendre à faire une vraie ratatouille provençale. Pouvez-vous m'aider?"},
            {"role": "user", "content": "Quels légumes dois-je utiliser exactement et en quelle quantité?"},
            {"role": "user", "content": "Comment dois-je couper les légumes? En rondelles ou en cubes?"},
            {"role": "user", "content": "Quelle est la meilleure technique de cuisson pour que les légumes restent fondants?"},
            {"role": "user", "content": "Combien de temps faut-il laisser mijoter le plat?"},
            {"role": "user", "content": "Quelles herbes de Provence recommandez-vous d'ajouter?"},
            {"role": "user", "content": "Peut-on préparer ce plat à l'avance et le réchauffer?"},
            {"role": "user", "content": "Avec quoi servez-vous habituellement la ratatouille?"},
        ]
    },
    {
        "id": 2,
        "theme": "Voyage en France",
        "description": "Planification d'un voyage touristique en France",
        "turns": [
            {"role": "user", "content": "Je planifie un voyage de deux semaines en France cet été. Par où devrais-je commencer?"},
            {"role": "user", "content": "Quels sont les endroits incontournables à Paris pour un premier voyage?"},
            {"role": "user", "content": "Combien de jours recommandez-vous de passer dans la capitale?"},
            {"role": "user", "content": "Après Paris, quelle région me conseillez-vous de visiter?"},
            {"role": "user", "content": "Comment puis-je me déplacer entre les différentes régions?"},
            {"role": "user", "content": "Quel budget dois-je prévoir par jour pour l'hébergement et les repas?"},
            {"role": "user", "content": "Y a-t-il des festivals ou événements spéciaux en été que je ne devrais pas manquer?"},
            {"role": "user", "content": "Quels souvenirs typiques puis-je ramener de mon voyage?"},
        ]
    },
    {
        "id": 3,
        "theme": "Littérature Française",
        "description": "Discussion sur les grands auteurs et œuvres littéraires français",
        "turns": [
            {"role": "user", "content": "Je souhaite découvrir la littérature française classique. Par quel auteur me conseillez-vous de commencer?"},
            {"role": "user", "content": "Pouvez-vous me parler un peu de Victor Hugo et de ses œuvres principales?"},
            {"role": "user", "content": "Les Misérables est-il un livre difficile à lire pour un débutant?"},
            {"role": "user", "content": "Quels autres auteurs du XIXe siècle devrais-je explorer?"},
            {"role": "user", "content": "Et concernant la littérature du XXe siècle, qui recommandez-vous?"},
            {"role": "user", "content": "Avez-vous lu Albert Camus? Que pensez-vous de L'Étranger?"},
            {"role": "user", "content": "Existe-t-il des auteurs français contemporains intéressants?"},
            {"role": "user", "content": "Pouvez-vous me suggérer un roman français pour améliorer mon vocabulaire?"},
        ]
    },
    {
        "id": 4,
        "theme": "Histoire de France",
        "description": "Exploration des événements historiques majeurs de France",
        "turns": [
            {"role": "user", "content": "Je suis fasciné par l'histoire de France. Pouvez-vous m'expliquer la Révolution française?"},
            {"role": "user", "content": "Quelles étaient les causes principales de cette révolution?"},
            {"role": "user", "content": "Qui étaient les personnages clés de cette période?"},
            {"role": "user", "content": "Que s'est-il passé après la chute de la monarchie?"},
            {"role": "user", "content": "Comment Napoléon Bonaparte est-il arrivé au pouvoir?"},
            {"role": "user", "content": "Quel a été l'impact de Napoléon sur l'Europe?"},
            {"role": "user", "content": "Pourquoi la France a-t-elle eu plusieurs républiques?"},
            {"role": "user", "content": "Quand et comment la France est-elle devenue une démocratie stable?"},
        ]
    },
    {
        "id": 5,
        "theme": "Cinéma Français",
        "description": "Discussion sur le cinéma et les films français",
        "turns": [
            {"role": "user", "content": "Je veux découvrir le cinéma français. Quels films classiques me recommandez-vous?"},
            {"role": "user", "content": "Qui sont les réalisateurs français les plus influents?"},
            {"role": "user", "content": "Pouvez-vous me parler de la Nouvelle Vague?"},
            {"role": "user", "content": "Quels acteurs français sont considérés comme des légendes?"},
            {"role": "user", "content": "Y a-t-il des comédies françaises que vous recommanderiez?"},
            {"role": "user", "content": "Et concernant les films français récents, lesquels sont remarquables?"},
            {"role": "user", "content": "Comment le cinéma français se distingue-t-il d'Hollywood?"},
            {"role": "user", "content": "Où puis-je trouver des films français avec sous-titres pour apprendre la langue?"},
        ]
    },
    {
        "id": 6,
        "theme": "Vie Quotidienne en France",
        "description": "Discussion sur la culture et les habitudes quotidiennes des Français",
        "turns": [
            {"role": "user", "content": "Je vais m'installer en France. Comment est la vie quotidienne là-bas?"},
            {"role": "user", "content": "À quelle heure les Français prennent-ils généralement leurs repas?"},
            {"role": "user", "content": "Est-il vrai que les magasins ferment le dimanche?"},
            {"role": "user", "content": "Comment fonctionne le système de santé français?"},
            {"role": "user", "content": "Quelles sont les habitudes sociales que je devrais connaître?"},
            {"role": "user", "content": "Est-ce difficile de se faire des amis en France?"},
            {"role": "user", "content": "Quelles sont les fêtes et traditions importantes à connaître?"},
            {"role": "user", "content": "Comment les Français passent-ils généralement leurs week-ends?"},
        ]
    },
    {
        "id": 7,
        "theme": "Musique Française",
        "description": "Exploration de la musique francophone de différentes époques",
        "turns": [
            {"role": "user", "content": "Je voudrais découvrir la musique française. Par où commencer?"},
            {"role": "user", "content": "Qui sont les chanteurs français classiques que je devrais écouter?"},
            {"role": "user", "content": "Pouvez-vous me parler d'Édith Piaf et de son héritage?"},
            {"role": "user", "content": "Et concernant la chanson française des années 60-70?"},
            {"role": "user", "content": "Quels artistes français contemporains sont populaires actuellement?"},
            {"role": "user", "content": "Y a-t-il un genre musical typiquement français?"},
            {"role": "user", "content": "La musique française est-elle différente de la musique francophone belge ou québécoise?"},
            {"role": "user", "content": "Quels festivals de musique en France recommanderiez-vous?"},
        ]
    },
    {
        "id": 8,
        "theme": "Éducation en France",
        "description": "Discussion sur le système éducatif français",
        "turns": [
            {"role": "user", "content": "Je veux comprendre le système éducatif français. Comment est-il organisé?"},
            {"role": "user", "content": "À quel âge les enfants commencent-ils l'école en France?"},
            {"role": "user", "content": "Qu'est-ce que le baccalauréat et pourquoi est-il si important?"},
            {"role": "user", "content": "Comment fonctionnent les grandes écoles?"},
            {"role": "user", "content": "Quelle est la différence entre une université et une grande école?"},
            {"role": "user", "content": "Les études supérieures sont-elles gratuites en France?"},
            {"role": "user", "content": "Comment un étudiant étranger peut-il étudier en France?"},
            {"role": "user", "content": "Quelles sont les universités françaises les plus prestigieuses?"},
        ]
    },
    {
        "id": 9,
        "theme": "Sport en France",
        "description": "Discussion sur le sport et les événements sportifs en France",
        "turns": [
            {"role": "user", "content": "Quels sont les sports les plus populaires en France?"},
            {"role": "user", "content": "Pouvez-vous me parler du football français et de la Ligue 1?"},
            {"role": "user", "content": "Qui sont les footballeurs français les plus célèbres de l'histoire?"},
            {"role": "user", "content": "Le rugby est-il vraiment populaire en France?"},
            {"role": "user", "content": "Parlez-moi du Tour de France. Pourquoi est-il si célèbre?"},
            {"role": "user", "content": "La France a-t-elle organisé des Jeux Olympiques récemment?"},
            {"role": "user", "content": "Quels autres événements sportifs majeurs ont lieu en France?"},
            {"role": "user", "content": "Comment puis-je assister à un match de football à Paris?"},
        ]
    },
    {
        "id": 10,
        "theme": "Environnement et Écologie",
        "description": "Discussion sur les questions environnementales en France",
        "turns": [
            {"role": "user", "content": "Comment la France aborde-t-elle les questions environnementales?"},
            {"role": "user", "content": "Quelles sont les principales sources d'énergie en France?"},
            {"role": "user", "content": "Pourquoi la France utilise-t-elle autant d'énergie nucléaire?"},
            {"role": "user", "content": "Comment le recyclage fonctionne-t-il en France?"},
            {"role": "user", "content": "Les transports en commun sont-ils écologiques en France?"},
            {"role": "user", "content": "Quelles initiatives vertes le gouvernement français a-t-il mises en place?"},
            {"role": "user", "content": "Les Français sont-ils sensibilisés aux questions climatiques?"},
            {"role": "user", "content": "Quels parcs naturels français devrais-je visiter?"},
        ]
    },
]


# =============================================================================
# DATA CLASSES FOR RESULTS
# =============================================================================

@dataclass
class TurnResult:
    """Result of a single conversation turn."""
    turn_number: int
    user_message: str
    assistant_response: str
    response_time_seconds: float
    tokens_generated: int
    tokens_per_second: float
    is_french: bool
    french_confidence: float
    response_length: int


@dataclass
class ConversationResult:
    """Result of a complete conversation."""
    topic_id: int
    topic_theme: str
    turns: list = field(default_factory=list)
    total_time_seconds: float = 0.0
    average_tokens_per_second: float = 0.0
    french_ratio: float = 0.0
    coherence_score: float = 0.0
    success: bool = True
    error_message: str = ""


@dataclass
class ModelBenchmarkResult:
    """Complete benchmark result for a model."""
    model_name: str
    model_family: str
    size_b: float
    conversations: list = field(default_factory=list)

    # Aggregated metrics
    total_inference_time: float = 0.0
    average_tokens_per_second: float = 0.0
    french_language_score: float = 0.0
    coherence_score: float = 0.0
    overall_score: float = 0.0

    # Status
    download_success: bool = False
    test_success: bool = False
    error_message: str = ""
    timestamp: str = ""


# =============================================================================
# BENCHMARK FUNCTIONS
# =============================================================================

def check_ollama_running() -> bool:
    """Check if Ollama server is running."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0
    except Exception as e:
        print(f"Ollama check failed: {e}")
        return False


def start_ollama_server():
    """Start Ollama server if not running."""
    if not check_ollama_running():
        print("Starting Ollama server...")
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        time.sleep(5)  # Wait for server to start


def download_model(model_name: str) -> tuple[bool, str]:
    """Download a model using Ollama."""
    try:
        if console:
            console.print(f"[cyan]Downloading model: {model_name}[/cyan]")
        else:
            print(f"Downloading model: {model_name}")

        result = subprocess.run(
            ["ollama", "pull", model_name],
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout for large models
        )

        if result.returncode == 0:
            return True, ""
        else:
            return False, result.stderr
    except subprocess.TimeoutExpired:
        return False, "Download timeout"
    except Exception as e:
        return False, str(e)


def detect_french(text: str) -> tuple[bool, float]:
    """Detect if text is in French."""
    if not LANGDETECT_AVAILABLE:
        # Fallback: check for common French words
        french_indicators = [
            "le", "la", "les", "de", "du", "des", "un", "une",
            "et", "est", "sont", "pour", "dans", "sur", "avec",
            "ce", "cette", "ces", "que", "qui", "où", "quand",
            "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
            "être", "avoir", "faire", "dire", "aller", "voir", "pouvoir",
            "très", "plus", "moins", "bien", "aussi", "donc", "mais"
        ]
        words = text.lower().split()
        french_count = sum(1 for w in words if w in french_indicators)
        ratio = french_count / max(len(words), 1)
        return ratio > 0.1, ratio

    try:
        lang = detect(text)
        is_french = lang == 'fr'
        # langdetect doesn't provide confidence, estimate based on text length
        confidence = 0.9 if is_french else 0.1
        return is_french, confidence
    except Exception:
        return False, 0.0


def evaluate_coherence(conversation_history: list, current_response: str, topic_theme: str) -> float:
    """
    Evaluate if the response stays on topic.
    Returns a score between 0 and 1.
    """
    # Keywords associated with each topic
    topic_keywords = {
        "Cuisine Française": ["cuisine", "recette", "plat", "légume", "cuisson", "ingrédient", "manger", "repas", "préparer", "cuisiner", "ratatouille", "provençale"],
        "Voyage en France": ["voyage", "visiter", "tourisme", "paris", "région", "hôtel", "transport", "vacances", "découvrir", "séjour"],
        "Littérature Française": ["livre", "auteur", "roman", "littérature", "écrire", "lire", "œuvre", "écrivain", "poésie", "lecture"],
        "Histoire de France": ["histoire", "révolution", "roi", "guerre", "siècle", "époque", "napoléon", "monarchie", "république", "événement"],
        "Cinéma Français": ["film", "cinéma", "acteur", "réalisateur", "actrice", "comédie", "scène", "tournage", "nouvelle vague", "cinématographique"],
        "Vie Quotidienne en France": ["vie", "quotidien", "habitude", "culture", "tradition", "français", "vivre", "société", "famille", "travail"],
        "Musique Française": ["musique", "chanson", "chanteur", "artiste", "concert", "album", "mélodie", "festival", "écouter", "chanteuse"],
        "Éducation en France": ["école", "université", "étude", "étudiant", "éducation", "diplôme", "baccalauréat", "apprendre", "professeur", "cours"],
        "Sport en France": ["sport", "football", "équipe", "match", "joueur", "championnat", "tour de france", "rugby", "olympique", "compétition"],
        "Environnement et Écologie": ["environnement", "écologie", "énergie", "recyclage", "climat", "nature", "pollution", "vert", "durable", "nucléaire"],
    }

    keywords = topic_keywords.get(topic_theme, [])
    if not keywords:
        return 0.5  # Neutral score if topic not found

    response_lower = current_response.lower()
    keyword_matches = sum(1 for kw in keywords if kw in response_lower)

    # Score based on keyword density
    score = min(keyword_matches / max(len(keywords) * 0.3, 1), 1.0)

    # Bonus for longer, substantive responses
    word_count = len(current_response.split())
    if word_count > 50:
        score = min(score + 0.1, 1.0)
    elif word_count < 10:
        score = max(score - 0.2, 0.0)

    return score


def run_conversation(model_name: str, topic: dict) -> ConversationResult:
    """Run a complete conversation with a model on a given topic."""
    result = ConversationResult(
        topic_id=topic["id"],
        topic_theme=topic["theme"]
    )

    if not OLLAMA_AVAILABLE:
        result.success = False
        result.error_message = "Ollama package not available"
        return result

    messages = []
    total_tokens = 0
    total_time = 0.0
    french_count = 0
    coherence_scores = []

    # System message for French conversation
    system_message = {
        "role": "system",
        "content": "Tu es un assistant francophone serviable. Réponds toujours en français de manière naturelle et informative. Maintiens le contexte de la conversation."
    }
    messages.append(system_message)

    try:
        for turn_idx, turn in enumerate(topic["turns"]):
            # Add user message
            messages.append({"role": "user", "content": turn["content"]})

            # Time the response
            start_time = time.time()

            response = ollama.chat(
                model=model_name,
                messages=messages,
                options={
                    "temperature": 0.7,
                    "num_predict": 512,  # Limit response length
                }
            )

            end_time = time.time()
            response_time = end_time - start_time

            assistant_message = response.get("message", {}).get("content", "")

            # Add assistant response to history
            messages.append({"role": "assistant", "content": assistant_message})

            # Calculate metrics
            tokens_generated = response.get("eval_count", len(assistant_message.split()))
            tokens_per_second = tokens_generated / max(response_time, 0.001)

            # Detect French
            is_french, french_conf = detect_french(assistant_message)
            if is_french:
                french_count += 1

            # Evaluate coherence
            coherence = evaluate_coherence(messages, assistant_message, topic["theme"])
            coherence_scores.append(coherence)

            # Create turn result
            turn_result = TurnResult(
                turn_number=turn_idx + 1,
                user_message=turn["content"],
                assistant_response=assistant_message,
                response_time_seconds=response_time,
                tokens_generated=tokens_generated,
                tokens_per_second=tokens_per_second,
                is_french=is_french,
                french_confidence=french_conf,
                response_length=len(assistant_message)
            )

            result.turns.append(turn_result)
            total_tokens += tokens_generated
            total_time += response_time

        # Calculate aggregated metrics
        result.total_time_seconds = total_time
        result.average_tokens_per_second = total_tokens / max(total_time, 0.001)
        result.french_ratio = french_count / len(topic["turns"])
        result.coherence_score = statistics.mean(coherence_scores) if coherence_scores else 0.0
        result.success = True

    except Exception as e:
        result.success = False
        result.error_message = str(e)

    return result


def benchmark_model(model_info: dict, topics: list) -> ModelBenchmarkResult:
    """Run complete benchmark for a single model."""
    result = ModelBenchmarkResult(
        model_name=model_info["name"],
        model_family=model_info["family"],
        size_b=model_info["size_b"],
        timestamp=datetime.now().isoformat()
    )

    # Download model
    download_success, download_error = download_model(model_info["name"])
    result.download_success = download_success

    if not download_success:
        result.error_message = f"Download failed: {download_error}"
        return result

    if console:
        console.print(f"[green]Testing model: {model_info['name']}[/green]")
    else:
        print(f"Testing model: {model_info['name']}")

    # Run conversations for each topic
    all_tokens_per_second = []
    all_french_scores = []
    all_coherence_scores = []

    for topic in topics:
        if console:
            console.print(f"  [dim]Topic {topic['id']}: {topic['theme']}[/dim]")
        else:
            print(f"  Topic {topic['id']}: {topic['theme']}")

        conversation_result = run_conversation(model_info["name"], topic)
        result.conversations.append(conversation_result)

        if conversation_result.success:
            all_tokens_per_second.append(conversation_result.average_tokens_per_second)
            all_french_scores.append(conversation_result.french_ratio)
            all_coherence_scores.append(conversation_result.coherence_score)

    # Calculate final metrics
    if all_tokens_per_second:
        result.average_tokens_per_second = statistics.mean(all_tokens_per_second)
        result.french_language_score = statistics.mean(all_french_scores)
        result.coherence_score = statistics.mean(all_coherence_scores)

        # Overall score: weighted combination
        # Speed: 30%, French quality: 40%, Coherence: 30%
        result.overall_score = (
            0.3 * min(result.average_tokens_per_second / 50, 1.0) +  # Normalize speed to 50 tok/s
            0.4 * result.french_language_score +
            0.3 * result.coherence_score
        )
        result.test_success = True
    else:
        result.test_success = False
        result.error_message = "No successful conversations"

    return result


def run_full_benchmark(models: list = None, topics: list = None) -> list:
    """Run the complete benchmark suite."""
    if models is None:
        models = MODELS_TO_TEST
    if topics is None:
        topics = FRENCH_CONVERSATION_TOPICS

    # Check Ollama
    if not check_ollama_running():
        print("Ollama is not running. Please start it with: ollama serve")
        start_ollama_server()
        time.sleep(3)
        if not check_ollama_running():
            print("Failed to start Ollama. Please install and start it manually.")
            return []

    results = []

    if console and RICH_AVAILABLE:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            task = progress.add_task("Benchmarking models...", total=len(models))

            for model_info in models:
                progress.update(task, description=f"Testing {model_info['name']}")
                result = benchmark_model(model_info, topics)
                results.append(result)
                progress.advance(task)
    else:
        for i, model_info in enumerate(models):
            print(f"\n[{i+1}/{len(models)}] Testing {model_info['name']}...")
            result = benchmark_model(model_info, topics)
            results.append(result)

    return results


def generate_report(results: list, output_file: str = "benchmark_report.json"):
    """Generate a comprehensive benchmark report."""

    # Sort results by different criteria
    successful_results = [r for r in results if r.test_success]
    failed_results = [r for r in results if not r.test_success]

    # Sort by speed
    by_speed = sorted(successful_results, key=lambda x: x.average_tokens_per_second, reverse=True)

    # Sort by French quality
    by_french = sorted(successful_results, key=lambda x: x.french_language_score, reverse=True)

    # Sort by overall score
    by_overall = sorted(successful_results, key=lambda x: x.overall_score, reverse=True)

    # Sort by model size
    by_size = sorted(successful_results, key=lambda x: x.size_b)

    # Print report
    if console and RICH_AVAILABLE:
        console.print("\n")
        console.print(Panel("[bold blue]FRENCH LLM BENCHMARK RESULTS[/bold blue]", expand=False))

        # Speed ranking table
        console.print("\n[bold cyan]Ranking by Speed (tokens/second)[/bold cyan]")
        speed_table = Table(show_header=True, header_style="bold magenta")
        speed_table.add_column("Rank", style="dim", width=6)
        speed_table.add_column("Model", style="cyan")
        speed_table.add_column("Size (B)", justify="right")
        speed_table.add_column("Speed (tok/s)", justify="right", style="green")
        speed_table.add_column("French %", justify="right")
        speed_table.add_column("Coherence", justify="right")

        for i, r in enumerate(by_speed[:20], 1):
            speed_table.add_row(
                str(i),
                r.model_name,
                f"{r.size_b:.1f}",
                f"{r.average_tokens_per_second:.1f}",
                f"{r.french_language_score*100:.0f}%",
                f"{r.coherence_score:.2f}"
            )
        console.print(speed_table)

        # French quality ranking table
        console.print("\n[bold cyan]Ranking by French Quality[/bold cyan]")
        french_table = Table(show_header=True, header_style="bold magenta")
        french_table.add_column("Rank", style="dim", width=6)
        french_table.add_column("Model", style="cyan")
        french_table.add_column("Size (B)", justify="right")
        french_table.add_column("French %", justify="right", style="green")
        french_table.add_column("Coherence", justify="right")
        french_table.add_column("Speed (tok/s)", justify="right")

        for i, r in enumerate(by_french[:20], 1):
            french_table.add_row(
                str(i),
                r.model_name,
                f"{r.size_b:.1f}",
                f"{r.french_language_score*100:.0f}%",
                f"{r.coherence_score:.2f}",
                f"{r.average_tokens_per_second:.1f}"
            )
        console.print(french_table)

        # Overall ranking table
        console.print("\n[bold cyan]Overall Ranking (Speed 30% + French 40% + Coherence 30%)[/bold cyan]")
        overall_table = Table(show_header=True, header_style="bold magenta")
        overall_table.add_column("Rank", style="dim", width=6)
        overall_table.add_column("Model", style="cyan")
        overall_table.add_column("Size (B)", justify="right")
        overall_table.add_column("Overall Score", justify="right", style="green")
        overall_table.add_column("Speed", justify="right")
        overall_table.add_column("French %", justify="right")
        overall_table.add_column("Coherence", justify="right")

        for i, r in enumerate(by_overall[:20], 1):
            overall_table.add_row(
                str(i),
                r.model_name,
                f"{r.size_b:.1f}",
                f"{r.overall_score:.3f}",
                f"{r.average_tokens_per_second:.1f}",
                f"{r.french_language_score*100:.0f}%",
                f"{r.coherence_score:.2f}"
            )
        console.print(overall_table)

        # Size-grouped analysis
        console.print("\n[bold cyan]Best Model by Size Category[/bold cyan]")
        size_categories = [
            ("Ultra Small (< 1B)", 0, 1),
            ("Small (1B - 3B)", 1, 3),
            ("Medium (3B - 5B)", 3, 5),
            ("Large (5B - 8B)", 5, 8),
            ("Extra Large (> 8B)", 8, 100),
        ]

        size_table = Table(show_header=True, header_style="bold magenta")
        size_table.add_column("Category", style="cyan")
        size_table.add_column("Best Model", style="green")
        size_table.add_column("Size (B)", justify="right")
        size_table.add_column("Overall Score", justify="right")

        for cat_name, min_size, max_size in size_categories:
            cat_models = [r for r in by_overall if min_size <= r.size_b < max_size]
            if cat_models:
                best = cat_models[0]
                size_table.add_row(
                    cat_name,
                    best.model_name,
                    f"{best.size_b:.1f}",
                    f"{best.overall_score:.3f}"
                )
            else:
                size_table.add_row(cat_name, "No models tested", "-", "-")

        console.print(size_table)

        # Failed models
        if failed_results:
            console.print("\n[bold red]Failed Models[/bold red]")
            fail_table = Table(show_header=True, header_style="bold red")
            fail_table.add_column("Model", style="dim")
            fail_table.add_column("Error", style="red")

            for r in failed_results:
                fail_table.add_row(r.model_name, r.error_message[:50])

            console.print(fail_table)
    else:
        # Plain text output
        print("\n" + "="*60)
        print("FRENCH LLM BENCHMARK RESULTS")
        print("="*60)

        print("\n--- Ranking by Speed ---")
        for i, r in enumerate(by_speed[:10], 1):
            print(f"{i}. {r.model_name} ({r.size_b}B): {r.average_tokens_per_second:.1f} tok/s")

        print("\n--- Ranking by French Quality ---")
        for i, r in enumerate(by_french[:10], 1):
            print(f"{i}. {r.model_name}: {r.french_language_score*100:.0f}%")

        print("\n--- Overall Ranking ---")
        for i, r in enumerate(by_overall[:10], 1):
            print(f"{i}. {r.model_name}: {r.overall_score:.3f}")

    # Save detailed results to JSON
    report_data = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_models": len(results),
            "successful": len(successful_results),
            "failed": len(failed_results),
        },
        "rankings": {
            "by_speed": [{"model": r.model_name, "size_b": r.size_b, "tokens_per_second": r.average_tokens_per_second} for r in by_speed],
            "by_french_quality": [{"model": r.model_name, "size_b": r.size_b, "french_score": r.french_language_score} for r in by_french],
            "by_overall": [{"model": r.model_name, "size_b": r.size_b, "overall_score": r.overall_score} for r in by_overall],
        },
        "detailed_results": [asdict(r) for r in results],
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nDetailed results saved to: {output_file}")

    # Also save as CSV if pandas is available
    if PANDAS_AVAILABLE:
        csv_data = []
        for r in results:
            csv_data.append({
                "model": r.model_name,
                "family": r.model_family,
                "size_b": r.size_b,
                "tokens_per_second": r.average_tokens_per_second,
                "french_score": r.french_language_score,
                "coherence_score": r.coherence_score,
                "overall_score": r.overall_score,
                "success": r.test_success,
                "error": r.error_message,
            })

        df = pd.DataFrame(csv_data)
        csv_file = output_file.replace('.json', '.csv')
        df.to_csv(csv_file, index=False)
        print(f"CSV results saved to: {csv_file}")

    return report_data


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    """Main entry point for the benchmark."""
    import argparse

    parser = argparse.ArgumentParser(description="French LLM Benchmark for Ollama Models")
    parser.add_argument("--models", nargs="+", help="Specific models to test (default: all)")
    parser.add_argument("--topics", type=int, default=10, help="Number of topics to test (1-10)")
    parser.add_argument("--output", default="benchmark_report.json", help="Output file name")
    parser.add_argument("--list-models", action="store_true", help="List all available models")
    parser.add_argument("--quick", action="store_true", help="Quick test with 3 topics only")

    args = parser.parse_args()

    if args.list_models:
        print("Available models to test:")
        for m in MODELS_TO_TEST:
            print(f"  - {m['name']} ({m['size_b']}B)")
        return

    # Filter models if specified
    models = MODELS_TO_TEST
    if args.models:
        models = [m for m in MODELS_TO_TEST if m["name"] in args.models or m["family"] in args.models]
        if not models:
            print(f"No matching models found for: {args.models}")
            return

    # Filter topics
    num_topics = min(args.topics, 10)
    if args.quick:
        num_topics = 3
    topics = FRENCH_CONVERSATION_TOPICS[:num_topics]

    print(f"Starting French LLM Benchmark")
    print(f"Models to test: {len(models)}")
    print(f"Topics: {num_topics}")
    print(f"Turns per topic: 8")
    print(f"Total conversations: {len(models) * num_topics}")
    print()

    # Run benchmark
    results = run_full_benchmark(models, topics)

    # Generate report
    if results:
        generate_report(results, args.output)
    else:
        print("No results to report. Please check Ollama installation.")


if __name__ == "__main__":
    main()
