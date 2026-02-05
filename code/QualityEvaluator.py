from config import *
# ============================================================================
# 6. ÉVALUATION DE LA QUALITÉ
# ============================================================================
from typing import Dict, List
import pandas as pd
import numpy as np

class QualityEvaluator:
    """Évaluation automatique et manuelle"""

    @staticmethod
    def create_evaluation_sample(entities: Dict, n=100, output_file='evaluation_sample.csv'):
        """Crée un échantillon pour évaluation manuelle"""
        rows = []
        all_ents = []

        for label, ent_dict in entities.items():
            for entity, count in ent_dict.items():
                all_ents.append({
                    'entity': entity,
                    'type': label,
                    'count': count,
                    'correct': '',  # À remplir manuellement
                    'comment': ''    # À remplir manuellement
                })

        # Sample randomly
        if len(all_ents) > n:
            import random
            sample = random.sample(all_ents, n)
        else:
            sample = all_ents

        df = pd.DataFrame(sample)
        df.to_csv(output_file, index=False, sep=';')

        print(f"\n Échantillon d'évaluation créé: {output_file}")
        print(f"   Remplissez la colonne 'correct' avec 1 (correct) ou 0 (incorrect)")
        print(f"   Puis calculez: Précision = somme(correct) / {len(sample)}")

        return df

    @staticmethod
    def compute_inter_model_agreement(all_results: Dict) -> pd.DataFrame:
        """Calcule l'accord entre les modèles"""
        print("\n ACCORD INTER-MODÈLES:")

        # Get all unique entities from all models
        all_entities = set()
        model_entities = {}

        for model_name, entities in all_results.items():
            model_set = set()
            for label, ent_dict in entities.items():
                for entity in ent_dict.keys():
                    all_entities.add(entity.lower())
                    model_set.add(entity.lower())
            model_entities[model_name] = model_set

        # Compute pairwise agreements
        models = list(model_entities.keys())
        agreement_matrix = []

        for i, model1 in enumerate(models):
            row = []
            for j, model2 in enumerate(models):
                if i == j:
                    row.append(1.0)
                else:
                    intersection = len(model_entities[model1] & model_entities[model2])
                    union = len(model_entities[model1] | model_entities[model2])
                    jaccard = intersection / union if union > 0 else 0
                    row.append(round(jaccard, 3))
            agreement_matrix.append(row)

        df = pd.DataFrame(agreement_matrix, columns=models, index=models)
        print(df.to_string())

        return df

    @staticmethod
    def analyze_entity_distribution(entities: Dict) -> Dict:
        """Analyse la distribution des entités"""
        print("\n DISTRIBUTION DES ENTITÉS:")

        stats = {}
        for label, ent_dict in entities.items():
            counts = list(ent_dict.values())
            if counts:
                stats[label] = {
                    'total': sum(counts),
                    'unique': len(counts),
                    'mean_freq': round(np.mean(counts), 2),
                    'median_freq': round(np.median(counts), 2),
                    'max_freq': max(counts)
                }

        df = pd.DataFrame(stats).T
        print(df.to_string())

        return stats