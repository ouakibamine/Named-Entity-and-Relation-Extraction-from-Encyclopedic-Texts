
from config import *
import spacy
import re
from collections import defaultdict, Counter
import pandas as pd
from typing import List, Dict, Tuple, Set
import time
import numpy as np
from difflib import SequenceMatcher
import warnings
warnings.filterwarnings('ignore')
import subprocess  # <-- ajouté
import sys         # <-- déjà utilisé dans la commande
from InformationExtractor import *

from QualityEvaluator import *
from NamedEntityExtractor import *
from RelationExtractor import *
from AcronymExtractor import AcronymExtractor
from pipeline import advanced_extraction_pipeline
from generate_comparison_report import generate_comparison_report,create_visualizations

# Imports pour Flair
try:
    from flair.data import Sentence
    from flair.models import SequenceTagger
    FLAIR_AVAILABLE = True
except ImportError:
    FLAIR_AVAILABLE = False
    print("  Flair non installé. Install: pip install flair")

# Imports pour Transformers
try:
    from transformers import (
        AutoTokenizer,
        AutoModelForTokenClassification,
        pipeline
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("  Transformers non installé. Install: pip install transformers torch")


def advanced_extraction_pipeline(texts: List[str], language='en'):
    """Pipeline complet avec toutes les méthodes"""
    print("="*70)
    print("PIPELINE D'EXTRACTION AVANCÉ - COMPARAISON COMPLÈTE")
    print("="*70)
    print(f"Dataset: {len(texts)} textes\n")

    start_time = time.time()

    # Initialize
    ie = InformationExtractor(language)
    ne_extractor = NamedEntityExtractor(ie)
    acronym_extractor = AcronymExtractor(ie.nlp)
    relation_extractor = RelationExtractor(ie.nlp,ie.transformer_ner)

    # Process
    print("Traitement avec spaCy...")
    docs = ie.process_texts(texts)
    print(f"✓ Traité en {time.time()-start_time:.1f}s\n")

    # Entities
    comp_ne, all_ne = ne_extractor.compare_methods(docs, texts)
    for name, ents in all_ne.items():
        ne_extractor.save_to_csv(ents, f'results/entities_{name}.csv')

    # Acronyms
    comp_acro, all_acro = acronym_extractor.compare_methods(texts, docs)
    for name, acros in all_acro.items():
        acronym_extractor.save_to_csv(acros, f'results/acronyms_{name}.csv')

    # Relations
    comp_rel, all_rel = relation_extractor.compare_methods(docs, texts)
    for name, rels in all_rel.items():
        relation_extractor.save_to_csv(rels, f'results/relations_{name}.csv')

    total_time = time.time() - start_time

    # Summary
    print("\n" + "="*70)
    print("RÉSUMÉ FINAL")
    print("="*70)
    print(f"\n  Temps total: {total_time:.2f}s")
    print(f" Vitesse: {len(texts)/total_time:.1f} textes/seconde")

    print("\n  ENTITÉS NOMMÉES:")
    print(comp_ne.to_string(index=False))

    print("\n ACRONYMES:")
    print(comp_acro.to_string(index=False))

    print("\n RELATIONS:")
    print(comp_rel.to_string(index=False))

    print("\n Fichiers CSV générés:")
    print("   • entities_[method].csv (6 versions)")
    print("   • acronyms_[method].csv (3 versions)")
    print("   • relations_[method].csv (3 versions)")

    return {
        'comparisons': {
            'entities': comp_ne,
            'acronyms': comp_acro,
            'relations': comp_rel
        },
        'results': {
            'entities': all_ne,
            'acronyms': all_acro,
            'relations': all_rel
        },
        'time': total_time
    }
# ============================================================================
# 9. MAIN - EXÉCUTION COMPLÈTE
# ============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║  PROJET IFT6285 - EXTRACTION D'INFORMATION AVANCÉE                   ║
║  Comparaison: SpaCy | Flair | Transformers | Regex | Ensemble        ║
╚══════════════════════════════════════════════════════════════════════╝
    """)

    # Chargement du dataset
    from datasets import load_dataset
    print(" Chargement du dataset wikitext-103...")
    dataset = load_dataset("wikitext", "wikitext-103-v1")

    # Filtrer et prendre 50k phrases
    texts = [t for t in dataset['train']['text'] if len(t) > 20][:50000]
    print(f"✓ Dataset chargé: {len(texts)} textes\n")

    # Lancer l'extraction complète
    results = advanced_extraction_pipeline(texts, language='en')

    # Évaluations supplémentaires
    print("\n" + "="*70)
    print("ANALYSES SUPPLÉMENTAIRES")
    print("="*70)

    evaluator = QualityEvaluator()

    # Créer échantillon d'évaluation
    best_entities = results['results']['entities'].get('ensemble',
                    results['results']['entities'].get('spacy_cleaned', {}))
    evaluator.create_evaluation_sample(best_entities, n=100)

    # Accord inter-modèles
    evaluator.compute_inter_model_agreement(results['results']['entities'])

    # Distribution des entités
    evaluator.analyze_entity_distribution(best_entities)

    # Générer rapport
    generate_comparison_report(results)

    # Créer visualisations
    create_visualizations(results)