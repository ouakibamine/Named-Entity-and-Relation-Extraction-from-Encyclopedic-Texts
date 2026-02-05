import os
from config import *
# Créer un dossier pour les résultats
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)  # crée le dossier s'il n'existe pas


def generate_comparison_report(results: Dict, output_file='results/comparison_report.txt'):
    """Génère un rapport de comparaison détaillé"""

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("RAPPORT DE COMPARAISON DES MÉTHODES D'EXTRACTION\n")
        f.write("="*70 + "\n\n")

        # Entities comparison
        f.write("1. ENTITÉS NOMMÉES\n")
        f.write("-"*70 + "\n")
        f.write(results['comparisons']['entities'].to_string(index=False))
        f.write("\n\n")

        f.write("Analyse:\n")
        comp_ent = results['comparisons']['entities']
        best_unique = comp_ent.loc[comp_ent['Unique'].idxmax()]
        fastest = comp_ent.loc[comp_ent['Time (s)'].idxmin()]

        f.write(f"  • Meilleure couverture: {best_unique['Method']} ({best_unique['Unique']} entités uniques)\n")
        f.write(f"  • Plus rapide: {fastest['Method']} ({fastest['Time (s)']}s)\n")
        f.write(f"  • Recommandation: Ensemble pour qualité, SpaCy pour vitesse\n\n")

        # Acronyms comparison
        f.write("2. ACRONYMES\n")
        f.write("-"*70 + "\n")
        f.write(results['comparisons']['acronyms'].to_string(index=False))
        f.write("\n\n")

        # Relations comparison
        f.write("3. RELATIONS\n")
        f.write("-"*70 + "\n")
        f.write(results['comparisons']['relations'].to_string(index=False))
        f.write("\n\n")

        # Time analysis
        f.write("4. ANALYSE TEMPORELLE\n")
        f.write("-"*70 + "\n")
        f.write(f"Temps total d'extraction: {results['time']:.2f}s\n\n")

    print(f"\n Rapport généré: {output_file}")

# ============================================================================
# 8. VISUALISATIONS
# ============================================================================

def create_visualizations(results: Dict):
    """Crée des visualisations pour le rapport"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_style("whitegrid")

        # Performance comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 1. Entities - Total vs Unique
        comp_ent = results['comparisons']['entities']
        ax1 = axes[0, 0]
        x = range(len(comp_ent))
        width = 0.35
        ax1.bar([i - width/2 for i in x], comp_ent['Total'], width, label='Total', alpha=0.8)
        ax1.bar([i + width/2 for i in x], comp_ent['Unique'], width, label='Unique', alpha=0.8)
        ax1.set_xlabel('Méthode')
        ax1.set_ylabel('Nombre d\'entités')
        ax1.set_title('Entités: Total vs Unique')
        ax1.set_xticks(x)
        ax1.set_xticklabels(comp_ent['Method'], rotation=45, ha='right')
        ax1.legend()

        # 2. Time comparison
        ax2 = axes[0, 1]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']
        ax2.barh(comp_ent['Method'], comp_ent['Time (s)'], color=colors[:len(comp_ent)])
        ax2.set_xlabel('Temps (secondes)')
        ax2.set_title('Temps d\'exécution par méthode')

        # 3. Acronyms comparison
        comp_acro = results['comparisons']['acronyms']
        ax3 = axes[1, 0]
        ax3.bar(comp_acro['Method'], comp_acro['Pairs'], alpha=0.8, color='#45B7D1')
        ax3.set_xlabel('Méthode')
        ax3.set_ylabel('Paires trouvées')
        ax3.set_title('Acronymes: Paires extraites')
        ax3.tick_params(axis='x', rotation=45)

        # 4. Relations comparison
        comp_rel = results['comparisons']['relations']
        ax4 = axes[1, 1]
        ax4.bar(comp_rel['Method'], comp_rel['Relations'], alpha=0.8, color='#FFA07A')
        ax4.set_xlabel('Méthode')
        ax4.set_ylabel('Relations trouvées')
        ax4.set_title('Relations extraites')
        ax4.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('results/comparison_visualization.png', dpi=300, bbox_inches='tight')
        print(f" Visualisation sauvegardée: comparison_visualization.png")

    except ImportError:
        print("  Matplotlib non installé. Visualisations non générées.")
        print("   Install: pip install matplotlib seaborn")