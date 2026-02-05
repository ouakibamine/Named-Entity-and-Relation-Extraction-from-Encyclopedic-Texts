from config import *
# ============================================================================
# 4. EXTRACTION DE RELATIONS - MÉTHODES MULTIPLES
# ============================================================================

class RelationExtractor:
    def __init__(self, nlp, transformer_ner=None):
        self.nlp = nlp
        self.transformer_ner = transformer_ner

    def extract_relations_patterns(self, texts: List[str]) -> List[Tuple]:
        """Pattern-based"""
        relations = []

        patterns = [
            (r'(?:the|a)\s+([\w\s]+?),\s+([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)*)', 'has_profession'),
            (r'(?:a|an)\s+([\w\s]+?)\s+(?:like|such as)\s+([A-Z][\w\-]+)', 'IS_A'),
        ]

        for text in texts:
            for pattern, rel_type in patterns:
                matches = re.findall(pattern, text)
                for m in matches:
                    if len(m[0].split()) <= 4:
                        relations.append((m[1], rel_type, m[0].strip()))

        return list(set(relations))

    def extract_relations_dependency(self, docs) -> List[Tuple]:
        """Dependency parsing"""
        relations = []

        for doc in docs:
            for token in doc:
                if token.pos_ == 'VERB':
                    subj = obj = None
                    for child in token.children:
                        if child.dep_ in ('nsubj', 'nsubjpass') and child.ent_type_:
                            subj = child.text
                        elif child.dep_ in ('dobj', 'attr', 'pobj'):
                            obj = child.text

                    if subj and obj:
                        relations.append((subj, token.lemma_, obj))

        return list(set(relations))

    def extract_taxonomic_hearst(self, texts: List[str]) -> List[Tuple]:
        """Hearst patterns"""
        relations = []

        patterns = [
            r'([A-Z][\w\s]+)\s+such as\s+((?:[A-Z][\w\-]+(?:,\s+)?(?:\s+and\s+)?)+)',
            r'([A-Z][\w\-]+)\s+is\s+(?:a|an)\s+([\w\s]+)',
        ]

        for text in texts:
            for pattern in patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    if len(match) == 2:
                        relations.append((match[0].strip(), 'IS_A', match[1].strip()))

        return list(set(relations))

    def compare_methods(self, docs, texts: List[str]) -> Tuple[pd.DataFrame, Dict]:
        """Compare methods"""
        print("\n" + "="*70)
        print("COMPARAISON DES MÉTHODES D'EXTRACTION DE RELATIONS")
        print("="*70)

        results = []
        all_results = {}

        # Patterns
        start = time.time()
        rel1 = self.extract_relations_patterns(texts)
        t1 = time.time() - start
        results.append({'Method': 'Patterns', 'Relations': len(rel1), 'Time (s)': round(t1, 2)})
        all_results['patterns'] = rel1

        # Dependency
        start = time.time()
        rel2 = self.extract_relations_dependency(docs)
        t2 = time.time() - start
        results.append({'Method': 'Dependency', 'Relations': len(rel2), 'Time (s)': round(t2, 2)})
        all_results['dependency'] = rel2

        # Hearst
        start = time.time()
        rel3 = self.extract_taxonomic_hearst(texts)
        t3 = time.time() - start
        results.append({'Method': 'Hearst', 'Relations': len(rel3), 'Time (s)': round(t3, 2)})
        all_results['hearst'] = rel3

        df = pd.DataFrame(results)
        print("\n" + df.to_string(index=False))

        return df, all_results

    def save_to_csv(self, relations: List[Tuple], filename='relations.csv'):
        """Save to CSV"""
        if relations and len(relations[0]) >= 3:
            if len(relations[0]) == 4:
                df = pd.DataFrame(relations, columns=['entity1', 'relation', 'entity2', 'score'])
            else:
                df = pd.DataFrame(relations, columns=['entity1', 'relation', 'entity2'])
        else:
            df = pd.DataFrame(columns=['entity1', 'relation', 'entity2'])

        df.to_csv(filename, index=False, sep=';')
        return df
