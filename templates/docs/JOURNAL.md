<!-- max 200 lines | point de reprise, décisions, vérités de travail, grands paris, idées -->
# Journal : <compétition>

## Point de reprise (<date, heure UTC>)

<!-- Réécrire à chaque lancement et à chaque fin de job. Après une coupure : lire ceci, vérifier chaque job par ses fichiers, relancer ce qui est mort. Un job payant ne repart qu'avec un oui qui le couvre.
Commande longue : la mettre dans un script ou une config et n'écrire ici que son chemin. Une ligne de tableau reste sous 300 caractères. -->

- Meilleur système : <nom simple, sans code>, score <..>, poids sauvés dans <dépôt privé, chemin>
- Validation : holdout <chemin, groupes> ; le local voit les écarts au-dessus de <..>, le classement au-dessus de <..> ; mesure qui décide : <..>

| Job | Où | Début, fin prévue | Comment vérifier | Relance (commande exacte si courte, sinon chemin du script) | Ensuite |
|---|---|---|---|---|---|

- Boucles et rapports à recréer : <..>
- Verrou GPU tenu par nous : <oui / non>
- Mandat (demandé le <..>) : soumissions <libres / avec accord> ; plafond <..> $, dépensé <..> $, le oui couvre <un run / jusqu'au plafond> ; compte Kaggle <..> ; machines et priorité <..>
- En attente de l'utilisateur : <question, depuis quand>
- Trois prochaines actions : 1. <..> 2. <..> 3. <..>

## Dépôts du jour

<!-- Facultatif. Remplir avant l'envoi, vider le lendemain : les scores vont dans scores.csv. -->

| Dépôt | Fichier | Question | Score attendu, seuil écrit avant | Heure limite |
|---|---|---|---|---|

## Décisions verrouillées

<!-- Y écrire aussi les règles du choix final, deux semaines avant la fin. -->

| Décision | Verrouillée le | Preuve | Ce qui la rouvre |
|---|---|---|---|

## Vérités de travail

<!-- Verdict : négatif réglé, neutre, significatif, dans le bruit. Base : mesuré, documenté (lien) ou déduit (à vérifier). Constat renversé : écrire « remplacé le .. » et corriger les fichiers qui le citent ; le retirer ensuite, Git garde l'ancien texte.
Les incidents vont ici aussi : la panne, sa cause, la parade. -->

| Constat, avec son chiffre | Verdict, date | Base | Règle à suivre | Ce qui la rouvre |
|---|---|---|---|---|

## Grands paris

<!-- Adapter ces lignes au domaine, ou les remplacer (en image, par exemple : résolution ou découpe des entrées).
Revoir aux jours 3, 5 et 7, puis tous les 3 jours. Avant le jour 7, chaque ligne est testée, interdite ou refusée avec un chiffre.
Statuts : ouvert, en test, gardé, refusé (avec le chiffre mesuré), interdit (avec la règle, la licence ou la fuite citée), rouvert. « On estime que ça rapporte peu » n'est pas un statut. Garder l'ancien verdict et ses conditions à côté du nouveau. -->

| Pari | Meilleur candidat | Autorisé ? (règle, licence, fuite) | Test réel le moins cher, sur quel modèle | Résultat ou chiffre mesuré | Statut, date |
|---|---|---|---|---|---|
| Données de langues, lieux ou domaines proches | | | | | ouvert |
| Un modèle bien plus gros, dans le système ou comme professeur | | | | | ouvert |
| Une augmentation absente de la recette | | | | | ouvert |
| Une autre perte ou un autre objectif | | | | | ouvert |
| Une autre famille de modèles | | | | | ouvert |

## Idées

<!-- Toute idée, tout modèle, toute donnée citée par l'agent, l'utilisateur, un article ou un concurrent. Relire tous les 3 jours, 3 jours avant la fin, et quand le modèle de base ou les étiquettes changent. Jamais « morte » sans ses conditions : modèle, données, durée, taille. -->

| Idée ou ressource | Citée par, date | Autorisée ? | Testée ? | Morte sous quelles conditions | Ce qui la rouvre | Limite plus stricte que les règles ? Coût, date de réouverture |
|---|---|---|---|---|---|---|

## Reconstruire

<!-- Facultatif. Pour refaire le fichier déposé sans relire le code. Des chemins, pas de longues commandes. -->

- Inférence : <script et config> ; entraînement : <config, graine>
- Contrôle hors ligne : <script, résultat attendu>
- Mémoire et vitesse mesurées : <.., machine>

## Après la clôture

<!-- Facultatif. Poids, données, environnements, jetons, comptes. -->

| Objet | Garder jusqu'à | Ensuite |
|---|---|---|
