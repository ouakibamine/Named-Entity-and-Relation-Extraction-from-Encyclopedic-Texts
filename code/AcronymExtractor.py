from config import *
# ============================================================================
# 3. EXTRACTION D'ACRONYMES - MÉTHODES MULTIPLES AVANCÉES
# ============================================================================

class AcronymExtractor:
    def __init__(self, nlp=None):
        self.acronym_pattern = re.compile(r'\b([A-Z]{2,6})\b')
        self.nlp = nlp

    # ========== MÉTHODE 1: Pattern Simple ==========
    def extract_acronyms_simple(self, texts: List[str]) -> Dict[str, Set[str]]:
        """Pattern simple: (ACRONYM) après texte"""
        acronyms = defaultdict(set)

        for text in texts:
            pattern = r'([A-Z][a-zA-Zé]{2,50}(?:\s+[a-zA-Zé]+){0,5})\s*\(([A-Z]{2,6})\)'
            matches = re.findall(pattern, text)

            for long_form, acronym in matches:
                if self._is_valid(acronym, long_form):
                    acronyms[acronym].add(long_form.strip())

        return acronyms

    # ========== MÉTHODE 2: Bidirectional + Window ==========
    def extract_acronyms_bidirectional(self, texts: List[str]) -> Dict[str, Set[str]]:
        """Recherche bidirectionnelle avec fenêtre contextuelle"""
        acronyms = defaultdict(set)

        for text in texts:
            found = self.acronym_pattern.findall(text)

            for acro in found:
                # Multiple patterns
                patterns = [
                    rf'([A-Z][a-zA-Zé\s]{{5,50}})\s*\(\s*{acro}\s*\)',  # Before
                    rf'{acro}\s*\(([A-Z][a-zA-Zé\s]{{5,50}})\)',       # After
                    rf'{acro}\s*[:;]\s*([A-Z][a-zA-Zé\s]{{5,50}})',   # After colon
                    rf'([A-Z][a-zA-Zé\s]{{5,50}})\s*[:;]\s*{acro}',   # Before colon
                ]

                for pat in patterns:
                    matches = re.findall(pat, text)
                    for m in matches:
                        if self._is_valid(acro, m):
                            acronyms[acro].add(m.strip())

        return acronyms

    # ========== MÉTHODE 3: NLP-based (avec SpaCy) ==========
    def extract_acronyms_nlp(self, docs) -> Dict[str, Set[str]]:
        """Utilise l'analyse linguistique pour trouver les acronymes"""
        if not self.nlp:
            return {}

        acronyms = defaultdict(set)

        for doc in docs:
            text = doc.text
            found = self.acronym_pattern.findall(text)

            for acro in found:
                # Find noun phrases near acronym
                acro_idx = text.find(acro)
                if acro_idx == -1:
                    continue

                # Get tokens around acronym
                for chunk in doc.noun_chunks:
                    chunk_start = text.find(chunk.text)
                    if chunk_start == -1:
                        continue

                    # Check proximity
                    distance = abs(chunk_start - acro_idx)
                    if distance < 50:  # Within 50 chars
                        if self._is_valid(acro, chunk.text):
                            acronyms[acro].add(chunk.text.strip())

        return acronyms

    # ========== MÉTHODE 4: ML-based Scoring ==========
    def extract_acronyms_ml_scored(self, texts: List[str]) -> Dict[str, List[Tuple[str, float]]]:
        """Scoring multi-features avec ML"""
        acronyms = defaultdict(list)

        for text in texts:
            found = self.acronym_pattern.findall(text)

            for acro in found:
                idx = text.find(acro)
                if idx == -1:
                    continue

                window = text[max(0, idx-150):min(len(text), idx+len(acro)+150)]
                candidates = re.findall(r'([A-Z][a-zA-Zé]+(?:\s+[a-zA-Zé]+){1,6})', window)

                for cand in candidates:
                    score = self._compute_ml_score(acro, cand, window)
                    if score > 0.5:
                        acronyms[acro].append((cand, round(score, 3)))

        # Keep top 3 per acronym
        return {k: sorted(v, key=lambda x: x[1], reverse=True)[:3]
                for k, v in acronyms.items()}

    # ========== MÉTHODE 5: Levenshtein Distance ==========
    def extract_acronyms_edit_distance(self, texts: List[str]) -> Dict[str, Set[str]]:
        """Utilise la distance d'édition pour l'alignement"""
        acronyms = defaultdict(set)

        for text in texts:
            found = self.acronym_pattern.findall(text)

            for acro in found:
                idx = text.find(acro)
                if idx == -1:
                    continue

                window = text[max(0, idx-100):min(len(text), idx+len(acro)+100)]
                candidates = re.findall(r'([A-Z][a-zA-Zé]+(?:\s+[a-zA-Zé]+){1,6})', window)

                for cand in candidates:
                    if self._edit_distance_match(acro, cand):
                        acronyms[acro].add(cand.strip())

        return acronyms

    # ========== MÉTHODE 6: Ensemble ==========
    def extract_acronyms_ensemble(self, texts: List[str], docs=None) -> Dict[str, Set[str]]:
        """Combine toutes les méthodes"""
        all_results = []

        # Run all methods
        all_results.append(self.extract_acronyms_simple(texts))
        all_results.append(self.extract_acronyms_bidirectional(texts))
        all_results.append(self.extract_acronyms_edit_distance(texts))

        if docs:
            all_results.append(self.extract_acronyms_nlp(docs))

        # Merge with voting
        ensemble = defaultdict(Counter)
        for result in all_results:
            for acro, longforms in result.items():
                for lf in longforms:
                    ensemble[acro][lf] += 1

        # Keep only longforms found by 2+ methods
        return {k: set([lf for lf, count in v.items() if count >= 2])
                for k, v in ensemble.items()}

    # ========== Méthodes Auxiliaires ==========
    def _is_valid(self, acronym: str, long_form: str) -> bool:
        words = [w for w in long_form.split() if len(w) > 2]
        if len(words) < 2:
            return False
        initials = ''.join([w[0].upper() for w in words])
        return acronym in initials or initials in acronym or \
               SequenceMatcher(None, acronym, initials).ratio() > 0.6

    def _compute_ml_score(self, acro: str, cand: str, ctx: str) -> float:
        """Multi-feature scoring"""
        score = 0.0

        # Feature 1: Initial alignment (40%)
        words = [w for w in cand.split() if len(w) > 2]
        if words:
            initials = ''.join([w[0].upper() for w in words])
            matches = sum(1 for c in acro if c in initials)
            score += (matches / len(acro)) * 0.4

        # Feature 2: Parentheses (30%)
        if f'({acro})' in ctx or f'{acro} (' in ctx:
            score += 0.3

        # Feature 3: Proximity (20%)
        acro_idx = ctx.find(acro)
        cand_idx = ctx.find(cand)
        if acro_idx != -1 and cand_idx != -1:
            distance = abs(acro_idx - cand_idx)
            proximity = max(0, 1 - distance / 100)
            score += proximity * 0.2

        # Feature 4: Length match (10%)
        expected_length = len(acro) * 6  # Rough estimate
        actual_length = len(cand)
        length_score = max(0, 1 - abs(expected_length - actual_length) / expected_length)
        score += length_score * 0.1

        return min(score, 1.0)

    def _edit_distance_match(self, acro: str, long_form: str) -> bool:
        """Check match using edit distance on initials"""
        words = [w for w in long_form.split() if len(w) > 2]
        if len(words) < 2:
            return False

        initials = ''.join([w[0].upper() for w in words])

        # Allow for some flexibility
        if len(initials) == 0:
            return False

        # Check ratio
        ratio = SequenceMatcher(None, acro, initials).ratio()
        return ratio > 0.7

    def compare_methods(self, texts: List[str], docs=None) -> Tuple[pd.DataFrame, Dict]:
        """Compare all acronym extraction methods"""
        print("\n" + "="*70)
        print("COMPARAISON DES MÉTHODES D'EXTRACTION D'ACRONYMES")
        print("="*70)

        results = []
        all_results = {}

        # Method 1: Simple
        print("1  Pattern Simple...")
        start = time.time()
        acro1 = self.extract_acronyms_simple(texts)
        t1 = time.time() - start
        results.append({
            'Method': 'Pattern Simple',
            'Acronyms': len(acro1),
            'Pairs': sum(len(v) for v in acro1.values()),
            'Time (s)': round(t1, 2),
            'Type': 'Rule-based'
        })
        all_results['simple'] = acro1

        # Method 2: Bidirectional
        print("2  Bidirectional...")
        start = time.time()
        acro2 = self.extract_acronyms_bidirectional(texts)
        t2 = time.time() - start
        results.append({
            'Method': 'Bidirectional',
            'Acronyms': len(acro2),
            'Pairs': sum(len(v) for v in acro2.values()),
            'Time (s)': round(t2, 2),
            'Type': 'Rule-based'
        })
        all_results['bidirectional'] = acro2

        # Method 3: NLP-based
        if docs:
            print("3  NLP-based (SpaCy)...")
            start = time.time()
            acro3 = self.extract_acronyms_nlp(docs)
            t3 = time.time() - start
            results.append({
                'Method': 'NLP-based',
                'Acronyms': len(acro3),
                'Pairs': sum(len(v) for v in acro3.values()),
                'Time (s)': round(t3, 2),
                'Type': 'NLP'
            })
            all_results['nlp'] = acro3

        # Method 4: ML Scored
        print("4  ML-Scored...")
        start = time.time()
        acro4 = self.extract_acronyms_ml_scored(texts)
        t4 = time.time() - start
        results.append({
            'Method': 'ML-Scored',
            'Acronyms': len(acro4),
            'Pairs': sum(len(v) for v in acro4.values()),
            'Time (s)': round(t4, 2),
            'Type': 'ML'
        })
        all_results['scored'] = acro4

        # Method 5: Edit Distance
        print("5  Edit Distance...")
        start = time.time()
        acro5 = self.extract_acronyms_edit_distance(texts)
        t5 = time.time() - start
        results.append({
            'Method': 'Edit Distance',
            'Acronyms': len(acro5),
            'Pairs': sum(len(v) for v in acro5.values()),
            'Time (s)': round(t5, 2),
            'Type': 'Similarity'
        })
        all_results['edit_distance'] = acro5

        # Method 6: Ensemble
        print("6  Ensemble (Vote)...")
        start = time.time()
        acro6 = self.extract_acronyms_ensemble(texts, docs)
        t6 = time.time() - start
        results.append({
            'Method': 'Ensemble',
            'Acronyms': len(acro6),
            'Pairs': sum(len(v) for v in acro6.values()),
            'Time (s)': round(t6, 2),
            'Type': 'Combined'
        })
        all_results['ensemble'] = acro6

        df = pd.DataFrame(results)
        print("\n" + df.to_string(index=False))

        return df, all_results

    def save_to_csv(self, acronyms: Dict, filename='acronyms.csv'):
        """Save to CSV"""
        rows = []
        for acro, lfs in acronyms.items():
            if isinstance(lfs, set):
                for lf in lfs:
                    rows.append({'acronym': acro, 'long_form': lf, 'score': 1.0})
            elif isinstance(lfs, list):
                for lf, score in lfs:
                    rows.append({'acronym': acro, 'long_form': lf, 'score': score})

        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False, sep=';')
        return df