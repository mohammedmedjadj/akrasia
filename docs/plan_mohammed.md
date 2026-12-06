# Plan de travail de Mohammed — Akrasia refait de A à Z, par lui-même

> Règle : Mohammed écrit 100 % du code et du texte. Claude explique, planifie, vérifie, corrige par indices.
> Tout le travail de Mohammed va dans le dossier `mohammed/`. La version faite par l'IA (le reste du dépôt) sert
> seulement de référence pour vérifier ses chiffres à la fin de chaque étape.
> Les dates sont indicatives : elles s'adaptent au lycée.

## Routine de chaque séance (30 min à 2 h)

1. Ouvrir `mohammed/JOURNAL.md` et écrire en une ligne l'objectif de la séance.
2. Coder dans le notebook de l'étape en cours.
3. Demander au guide (panneau Claude dans VS Code) : « vérifie ma cellule N ».
4. Écrire dans le journal, avec tes mots : ce que tu as fait, ce que tu as appris, ce qui t'a bloqué.
5. Enregistrer et envoyer ton travail sur GitHub (commit + push, voir étape 0).

## Étape 0 — Installation et prise en main (1 soirée, 6 décembre)

- Installer VS Code, Git et Python, récupérer le projet, installer les extensions, télécharger les données.
- Créer `mohammed/JOURNAL.md` et `mohammed/00_test.ipynb`.
- **C'est fini quand** : une cellule affiche `Bonjour`, et le panneau Claude répond à « présente-toi comme mon guide ».

## Étape 1 — Explorer les données (7–10 décembre)

- Ouvrir les 7 fichiers CSV d'OULAD avec pandas. Pour chacun : que représente une ligne ? quelles colonnes ?
- Compter : nombre d'inscriptions, d'étudiants différents, de modules, de sessions (« présentations »).
- **Livrable** : `mohammed/01_explorer.ipynb` + une page du journal qui décrit chaque table en 2 lignes.
- **C'est fini quand** : tes comptes correspondent à ceux de `results/data_counts.json`.

## Étape 2 — Quand les étudiants rendent-ils leurs devoirs ? (11–14 décembre)

- Relier les dates limites (`assessments.csv`) aux jours de rendu (`studentAssessment.csv`).
- Calculer la part des rendus en avance, le jour même, en retard ; tracer l'histogramme du retard.
- **Livrable** : `mohammed/02_rendus.ipynb` + ta première figure.
- **C'est fini quand** : tu trouves environ 48 % / 23 % / 29 %, et tu sais expliquer d'où vient un écart éventuel.

## Étape 3 — La course de dernière minute (15–22 décembre)

- Lire le gros fichier des clics (`studentVle.csv`, 433 Mo) sans saturer la mémoire.
- Pour chaque étudiant et chaque devoir : l'activité de chacun des jours avant la date limite.
- Tracer l'activité moyenne selon le nombre de jours restants ; calculer la part des 3 derniers jours.
- **Livrable** : `mohammed/03_course.ipynb` + ta figure de la course de dernière minute.
- **C'est fini quand** : ta courbe monte vers l'échéance et ta part des 3 derniers jours est nettement
  au-dessus de ce que donnerait un travail régulier.

## Étape 4 — Le jour du rendu plutôt que l'échéance (23–28 décembre)

- Refaire la courbe en alignant chaque devoir sur le **jour où l'étudiant l'a rendu**, et non sur la date limite.
- Comparer les deux courbes. C'est la découverte centrale du projet : la retrouver toi-même.
- **Livrable** : `mohammed/04_rendu.ipynb` + la figure comparée + une page du journal qui l'explique.

**Point dossiers (fin décembre)** : à ce stade tu as un vrai résultat, sur de vraies données, entièrement à toi,
que tu sais expliquer ligne par ligne. C'est ce que tu peux présenter honnêtement.

## Étape 5 — Coder un élève virtuel (janvier, 2–3 semaines)

- Apprendre l'idée de « valeur » d'une action et le raisonnement à rebours (planifier depuis la date limite).
- Coder un élève exponentiel, puis un élève β-δ ; les faire « vivre » 30 jours ; comparer leurs courbes.
- **C'est fini quand** : tu vois et sais expliquer pourquoi l'élève β-δ repousse et l'élève exponentiel non.

## Étape 6 — Confronter les élèves virtuels aux vrais (février–mars)

- Vraisemblance, recherche des meilleurs réglages, prédiction sur des devoirs cachés.
- Avant tout : vérifier sur des élèves simulés que ta méthode retrouve les bons réglages.

## Étape 7 — Ton papier (rédaction finale au printemps)

- Dès l'étape 2, garder dans le journal les phrases qui expliquent chaque résultat : ce seront les briques du papier.
- Le papier final est écrit par toi, avec tes figures et tes chiffres. Claude relit et critique, n'écrit pas.
