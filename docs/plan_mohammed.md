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

## Objectif fixé par Mohammed (6 décembre) : un papier écrit et publié sur arXiv avant le 1er janvier

Ce qui est faisable seul en 3 semaines : un **papier court et descriptif (6 à 8 pages), entièrement à toi**.
Titre de travail (à toi de le choisir) : « Students work on the day they submit, not on the deadline:
daily activity of 28,000 Open University students ». La modélisation (élèves virtuels) vient après janvier.

À faire **dès maintenant**, en parallèle : vérifier sur arxiv.org (ton compte → « endorsement ») dans quelle
catégorie tu peux publier sans nouvelle recommandation. Visées : cs.CY (Computers and Society) ou stat.AP.

## Étape 0 — Installation et prise en main (6–7 décembre)

- Installer VS Code, Git et Python, récupérer le projet, installer les extensions, télécharger les données.
- Créer `mohammed/JOURNAL.md` et `mohammed/00_test.ipynb`.
- **C'est fini quand** : une cellule affiche `Bonjour`, et le panneau Claude répond à « présente-toi comme mon guide ».

## Étape 1 — Explorer les données (7–8 décembre)

- Ouvrir les 7 fichiers CSV d'OULAD avec pandas. Pour chacun : que représente une ligne ? quelles colonnes ?
- Compter : inscriptions, étudiants différents, modules, sessions (« présentations »).
- **Livrable** : `mohammed/01_explorer.ipynb` + une page du journal qui décrit chaque table en 2 lignes.
- **Contrôle** : tes comptes correspondent à ceux de `results/data_counts.json`.

## Étape 2 — Quand les étudiants rendent-ils leurs devoirs ? (9–10 décembre) → figure 1 du papier

- Relier les dates limites (`assessments.csv`) aux jours de rendu (`studentAssessment.csv`).
- Part des rendus en avance, le jour même, en retard ; histogramme du retard.
- **Contrôle** : environ 48 % / 23 % / 29 % ; savoir expliquer un écart.

## Étape 3 — La course de dernière minute (11–15 décembre) → figure 2 du papier

- Lire `studentVle.csv` (433 Mo) sans saturer la mémoire (types de colonnes, colonnes utiles seulement).
- Pour chaque étudiant et chaque devoir : l'activité de chaque jour avant la date limite.
- Courbe moyenne selon les jours restants, par module ; part de l'activité dans les 3 derniers jours.

## Étape 4 — Le jour du rendu plutôt que l'échéance (16–18 décembre) → figure 3, le résultat central

- Même courbe, alignée sur le **jour du rendu** de chaque étudiant ; comparaison avec l'alignement sur l'échéance.
- Vérifications de solidité, au choix : par module ; en séparant les étudiants qui rendent tôt et le jour même ;
  en comptant seulement certains types de pages.

## Étape 5 — Écrire le papier (19–23 décembre)

- Sur Overleaf, avec un modèle de preprint standard. Tu écris tout ; le guide relit section par section
  et critique (clarté, affirmations trop fortes, chiffres non justifiés).
- Plan : 1. Introduction (la question, pourquoi elle compte) ; 2. Données ; 3. Méthode ; 4. Résultats
  (3 figures) ; 5. Discussion et limites (des clics ne sont pas du travail ; données observationnelles ;
  étudiants britanniques à distance, 2013–2014) ; 6. Conclusion. Citer OULAD (licence CC BY 4.0).
- Déclaration honnête : une analyse exploratoire antérieure, faite avec un assistant IA, a suggéré la question ;
  tout le code, les figures et le texte de ce papier sont de toi. (C'est vrai et ça te protège.)

## Étape 6 — Publication (24–28 décembre)

- Relecture complète, un dernier contrôle des chiffres, dépôt du code de `mohammed/` dans un dépôt public.
- Soumission sur arXiv. Compter 1 à 3 jours de modération : soumettre au plus tard le 27 décembre.
- 29–31 décembre : marge de sécurité, puis ajout du lien arXiv dans les dossiers.

## Après janvier

- Coder un élève virtuel (régulier contre procrastinateur), puis le confronter aux vrais étudiants.
- Une deuxième version du papier, plus ambitieuse, si tu le souhaites.
