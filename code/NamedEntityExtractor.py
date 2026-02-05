from config import *
class NamedEntityExtractor:
    def __init__(self, ie: InformationExtractor):
        self.nlp = ie.nlp
        self.language = ie.language
        self.flair_tagger = ie.flair_tagger
        self.transformer_ner = ie.transformer_ner


    # ========== MÉTHODE 1: SpaCy Baseline ==========
    def extract_entities_spacy_baseline(self, docs) -> Dict[str, Counter]:
        """Baseline: SpaCy sans nettoyage"""
        entities = defaultdict(list)

        for doc in docs:
            for ent in doc.ents:
                entities[ent.label_].append(ent.text)

        return {k: Counter(v) for k, v in entities.items()}

    # ========== MÉTHODE 2: SpaCy + Nettoyage Avancé ==========
    def extract_entities_spacy_cleaned(self, docs) -> Dict[str, Counter]:
        """SpaCy avec nettoyage avancé et clustering"""
        entities = defaultdict(list)

        for doc in docs:
            for ent in doc.ents:
                cleaned = self._clean_entity(ent.text)
                if cleaned and len(cleaned) > 1:
                    entities[ent.label_].append(cleaned)

        # Apply clustering and frequency filtering
        clustered = {}
        for label, ent_list in entities.items():
            clustered[label] = self._cluster_similar_entities(ent_list)

        return clustered

    # ========== MÉTHODE 3: Flair NER ==========
    def extract_entities_flair(self, texts: List[str]) -> Dict[str, Counter]:
        """Extraction avec Flair NER"""
        if not self.flair_tagger:
            print("  Flair non disponible")
            return {}

        entities = defaultdict(list)

        # Process in batches
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            for text in batch:
                if len(text) > 5000:  # Limit text length
                    text = text[:5000]

                try:
                    sentence = Sentence(text)
                    self.flair_tagger.predict(sentence)

                    for entity in sentence.get_spans('ner'):
                        cleaned = self._clean_entity(entity.text)
                        if cleaned:
                            entities[entity.tag].append(cleaned)
                except Exception as e:
                    continue

        return {k: Counter(v) for k, v in entities.items()}

    # ========== MÉTHODE 4: Transformers (CamemBERT/BERT) ==========
    def extract_entities_transformer(self, texts: List[str]) -> Dict[str, Counter]:
        """Extraction avec Transformers (CamemBERT pour FR, BERT pour EN)"""
        if not self.transformer_ner:
            print("  Transformers non disponible")
            return {}

        entities = defaultdict(list)

        # Process in batches
        batch_size = 16
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            for text in batch:
                if len(text) > 512:  # Transformer limit
                    text = text[:512]

                try:
                    results = self.transformer_ner(text)

                    for entity in results:
                        entity_text = entity['word'].replace('##', '').strip()
                        entity_label = entity['entity_group']

                        cleaned = self._clean_entity(entity_text)
                        if cleaned and len(cleaned) > 1:
                            entities[entity_label].append(cleaned)

                except Exception as e:
                    continue

        return {k: Counter(v) for k, v in entities.items()}

    # ========== MÉTHODE 5: Regex-based NER ==========
    def extract_entities_regex(self, texts: List[str]) -> Dict[str, Counter]:
        """Extraction basée sur regex"""
        entities = defaultdict(list)

        for text in texts:
            # Person names (capitalized sequences)
            persons = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text)
            entities['PER'].extend(persons)

            # Organizations
            orgs = re.findall(
                r'\b([A-Z][A-Z\s]+(?:Inc|Corp|Ltd|LLC|Company|University|Institute)?)\b',
                text
            )
            entities['ORG'].extend([o.strip() for o in orgs if len(o.strip()) > 3])

            # Locations
            locs = re.findall(
                r'\b(?:in|at|from|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b',
                text
            )
            entities['LOC'].extend(locs)

            # Dates
            dates = re.findall(
                r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|'
                r'(?:January|February|March|April|May|June|July|August|'
                r'September|October|November|December)\s+\d{1,2},?\s+\d{4})\b',
                text
            )
            entities['DATE'].extend(dates)

            # Money
            money = re.findall(r'\$\s?\d+(?:,\d{3})*(?:\.\d{2})?', text)
            entities['MONEY'].extend(money)

        return {k: Counter(v) for k, v in entities.items()}

    # ========== MÉTHODE 6: Ensemble (Vote Majoritaire) ==========
    def extract_entities_ensemble(self, docs, texts: List[str]) -> Dict[str, Counter]:
        """Ensemble: combine tous les modèles avec vote majoritaire"""
        all_results = []

        # Get results from all models
        spacy_ents = self.extract_entities_spacy_cleaned(docs)
        all_results.append(spacy_ents)

        if self.flair_tagger:
            flair_ents = self.extract_entities_flair(texts)
            all_results.append(flair_ents)

        if self.transformer_ner:
            trans_ents = self.extract_entities_transformer(texts)
            all_results.append(trans_ents)

        regex_ents = self.extract_entities_regex(texts)
        all_results.append(regex_ents)

        # Merge with voting
        ensemble = defaultdict(Counter)
        for result in all_results:
            for label, ents in result.items():
                ensemble[label].update(ents)

        # Keep only entities found by at least 2 models
        filtered = {}
        for label, ents in ensemble.items():
            filtered[label] = Counter({k: v for k, v in ents.items() if v >= 2})

        return filtered

    # ========== Méthodes Auxiliaires ==========
    def _clean_entity(self, text: str) -> str:
        """Clean entity text"""
        text = ' '.join(text.split())
        text = text.strip('.,;:!?\'\"()[]{}')
        text = re.sub(r'^(Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.|M\.|Mme\.)\s+', '', text)
        return text if len(text) > 1 else None

    def _cluster_similar_entities(self, entities: List[str], threshold=0.85) -> Counter:
        """Cluster similar entities"""
        unique_ents = list(set(entities))
        if len(unique_ents) < 2:
            return Counter(entities)

        clusters = defaultdict(list)
        seen = set()

        for i in range(len(unique_ents)):
            if i in seen:
                continue
            cluster = [unique_ents[i]]
            for j in range(i+1, len(unique_ents)):
                if j in seen:
                    continue
                sim = SequenceMatcher(None, unique_ents[i].lower(),
                                     unique_ents[j].lower()).ratio()
                if sim >= threshold:
                    cluster.append(unique_ents[j])
                    seen.add(j)

            canonical = max(cluster, key=lambda x: entities.count(x))
            clusters[canonical] = len([e for e in entities if e in cluster])

        # Filter by frequency
        return Counter({k: v for k, v in clusters.items() if v >= 2})

    def compare_methods(self, docs, texts: List[str]) -> Tuple[pd.DataFrame, Dict]:
        """Compare all NER methods"""
        print("\n" + "="*70)
        print("COMPARAISON DES MÉTHODES D'EXTRACTION D'ENTITÉS NOMMÉES")
        print("="*70)

        results = []
        all_extractions = {}

        # Method 1: SpaCy Baseline
        print("1  SpaCy Baseline...")
        start = time.time()
        ents1 = self.extract_entities_spacy_baseline(docs)
        time1 = time.time() - start
        count1 = sum(sum(v.values()) for v in ents1.values())
        unique1 = sum(len(v) for v in ents1.values())
        results.append({
            'Method': 'SpaCy Baseline',
            'Total': count1,
            'Unique': unique1,
            'Time (s)': round(time1, 2),
            'Model': 'Rule-based'
        })
        all_extractions['spacy_baseline'] = ents1

        # Method 2: SpaCy Cleaned
        print("2  SpaCy + Cleaning...")
        start = time.time()
        ents2 = self.extract_entities_spacy_cleaned(docs)
        time2 = time.time() - start
        count2 = sum(sum(v.values()) for v in ents2.values())
        unique2 = sum(len(v) for v in ents2.values())
        results.append({
            'Method': 'SpaCy + Cleaning',
            'Total': count2,
            'Unique': unique2,
            'Time (s)': round(time2, 2),
            'Model': 'Rule-based'
        })
        all_extractions['spacy_cleaned'] = ents2

        # Method 3: Flair
        if self.flair_tagger:
            print("3  Flair NER...")
            start = time.time()
            ents3 = self.extract_entities_flair(texts[:5000])  # Limit for speed
            time3 = time.time() - start
            count3 = sum(sum(v.values()) for v in ents3.values())
            unique3 = sum(len(v) for v in ents3.values())
            results.append({
                'Method': 'Flair NER',
                'Total': count3,
                'Unique': unique3,
                'Time (s)': round(time3, 2),
                'Model': 'BiLSTM-CRF'
            })
            all_extractions['flair'] = ents3

        # Method 4: Transformers
        if self.transformer_ner:
            print("4  Transformers (CamemBERT/BERT)...")
            start = time.time()
            ents4 = self.extract_entities_transformer(texts[:5000])  # Limit for speed
            time4 = time.time() - start
            count4 = sum(sum(v.values()) for v in ents4.values())
            unique4 = sum(len(v) for v in ents4.values())
            model_name = "CamemBERT" if self.language == 'fr' else "BERT"
            results.append({
                'Method': f'Transformers ({model_name})',
                'Total': count4,
                'Unique': unique4,
                'Time (s)': round(time4, 2),
                'Model': 'Transformer'
            })
            all_extractions['transformer'] = ents4

        # Method 5: Regex
        print("5 Regex-based...")
        start = time.time()
        ents5 = self.extract_entities_regex(texts)
        time5 = time.time() - start
        count5 = sum(sum(v.values()) for v in ents5.values())
        unique5 = sum(len(v) for v in ents5.values())
        results.append({
            'Method': 'Regex-based',
            'Total': count5,
            'Unique': unique5,
            'Time (s)': round(time5, 2),
            'Model': 'Rule-based'
        })
        all_extractions['regex'] = ents5

        # Method 6: Ensemble
        print("6  Ensemble (Vote)...")
        start = time.time()
        ents6 = self.extract_entities_ensemble(docs, texts[:5000])
        time6 = time.time() - start
        count6 = sum(sum(v.values()) for v in ents6.values())
        unique6 = sum(len(v) for v in ents6.values())
        results.append({
            'Method': 'Ensemble (Vote)',
            'Total': count6,
            'Unique': unique6,
            'Time (s)': round(time6, 2),
            'Model': 'Combined'
        })
        all_extractions['ensemble'] = ents6

        df = pd.DataFrame(results)
        print("\n" + df.to_string(index=False))

        return df, all_extractions

    def save_to_csv(self, entities: Dict, filename='entities.csv'):
        """Save entities to CSV"""
        rows = []
        for label, ent_dict in entities.items():
            for entity, count in ent_dict.items():
                rows.append({'entity': entity, 'type': label, 'count': count})

        df = pd.DataFrame(rows)
        if 'type' in df.columns and 'count' in df.columns:
          df = df.sort_values(['type', 'count'], ascending=[True, False])

        df.to_csv(filename, index=False, sep=';')
        return df
