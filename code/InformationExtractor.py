# InformationExtractor.py

import spacy
import subprocess
import sys

# ========================
# Vérification Flair
# ========================
try:
    from flair.models import SequenceTagger
    FLAIR_AVAILABLE = True
except ImportError:
    FLAIR_AVAILABLE = False

# ========================
# Vérification Transformers
# ========================
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

class InformationExtractor:
    def __init__(self, language='fr'):
        """Initialize spaCy model with automatic installation if needed"""
        self.language = language
        model_name = 'fr_core_news_lg' if language == 'fr' else 'en_core_web_lg'

        print("Chargement de SpaCy...")
        self.nlp = self._load_spacy_model(model_name)

        # Flair
        self.flair_tagger = None
        if FLAIR_AVAILABLE:
            print("Chargement de Flair...")
            try:
                if language == 'fr':
                    self.flair_tagger = SequenceTagger.load('fr-ner')
                else:
                    self.flair_tagger = SequenceTagger.load('ner-fast')
            except Exception as e:
                print(f"Erreur Flair: {e}")

        # Transformers
        self.transformer_ner = None
        if TRANSFORMERS_AVAILABLE:
            print("Chargement de Transformers...")
            try:
                if language == 'fr':
                    self.transformer_ner = pipeline(
                        "ner",
                        model="Jean-Baptiste/camembert-ner",
                        aggregation_strategy="simple"
                    )
                else:
                    self.transformer_ner = pipeline(
                        "ner",
                        model="dslim/bert-base-NER",
                        aggregation_strategy="simple"
                    )
            except Exception as e:
                print(f"Erreur Transformers: {e}")

        print("✓ Modèles chargés!\n")

    def _load_spacy_model(self, model_name):
        """Load spaCy model, install it if missing"""
        try:
            nlp = spacy.load(model_name)
            print(f"Modèle spaCy '{model_name}' chargé avec succès.")
            return nlp
        except OSError:
            print(f"Le modèle '{model_name}' n'est pas installé. Installation en cours...")
            subprocess.check_call([sys.executable, "-m", "spacy", "download", model_name])
            nlp = spacy.load(model_name)
            print(f"Modèle '{model_name}' installé et chargé.")
            return nlp

    def process_texts(self, texts: list):
        """Transforme une liste de textes en docs spaCy"""
        return [self.nlp(text) for text in texts]