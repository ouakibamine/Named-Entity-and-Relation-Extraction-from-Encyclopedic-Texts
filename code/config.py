"""
Projet 2 IFT6285 - Extraction d'Information AVANCÉ
Comparaison: SpaCy, Flair, Transformers (CamemBERT, BERT), Regex, Hybrid
"""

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

