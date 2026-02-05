from config import *
# ============================================================================
# 5. PIPELINE PRINCIPAL
# ============================================================================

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
        ne_extractor.save_to_csv(ents, f'entities_{name}.csv')

    # Acronyms
    comp_acro, all_acro = acronym_extractor.compare_methods(texts, docs)
    for name, acros in all_acro.items():
        acronym_extractor.save_to_csv(acros, f'acronyms_{name}.csv')

    # Relations
    comp_rel, all_rel = relation_extractor.compare_methods(docs, texts)
    for name, rels in all_rel.items():
        relation_extractor.save_to_csv(rels, f'relations_{name}.csv')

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