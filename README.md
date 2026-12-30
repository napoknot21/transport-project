# Projet : équation de transport

```
pip install -r requirements.txt
python main.py                          # tous les exercices
python main.py 3 5                      # exercices 3 et 5 seulement
jupyter notebook projet_transport.ipynb # version notebook
```

Les deux versions ont le même contenu et utilisent le même code (`src/`).

| Fichier | Rôle |
|---|---|
| `main.py` | Une fonction par exercice : réponses et résultats |
| `src/params.py` | Paramètres et chemins |
| `src/problem.py` | Condition initiale, solution exacte |
| `src/schemes.py` | Coefficients des schémas |
| `src/solver.py` | Discrétisation, avancée en temps |
| `src/norms.py` | Normes discrètes |
| `src/analysis.py` | Matrice Q, stabilité, convergence |
| `src/utils.py` | Figures |
