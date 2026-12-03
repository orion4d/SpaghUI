# Mises à jour et retour de version

## Depuis Settings

Ouvrir **Settings > Updates**, puis **Check for updates**.
Choisir une version et cliquer **Install selected version**.
Une fois les fichiers installés, cliquer **Restart SpaghUI** ou
**Restart and update dependencies**. Les onglets ouverts sont conservés dans
la session du navigateur ; les mots de passe doivent être saisis à nouveau.

- **Installation Git** : Latest suit la branche principale d'origin.
  Les tags permettent de revenir à une version publiée. Une version sélectionnée
  par tag utilise un HEAD détaché ; Latest permet de revenir sur la branche principale.
  Les fichiers suivis localement modifiés doivent être enregistrés/committés avant une mise à jour.
  Les plugins et workflows non suivis sont conservés.
- **Installation ZIP** : la liste vient des Releases publiques de orion4d/SpaghUI.
  Seules les archives SpaghUI avec leur manifeste sont acceptées.
  Les fichiers applicatifs sont sauvegardés avant remplacement.
  Les workflows existants, modèles, venv, données, caches et créations sont conservés.
  Les modifications locales du code provoquent un refus de remplacement.
- **Previous installations** permet de restaurer un état antérieur local.
- Les mises à jour attendent une file de calcul vide. Elles ne s'appliquent pas
  pendant un calcul. Les dépendances sont mises à jour au redémarrage, dans le
  même venv, après la fermeture du processus précédent.
- Si l'installation des dépendances échoue, le lanceur restaure les anciens fichiers
  et réessaie les dépendances précédentes. Les sauvegardes sont dans data/updates/.
- **Dépôt privé** : utiliser un clone Git avec un compte autorisé. L'authentification
  Git doit être configurée au préalable ; les contrôles de l'application n'ouvrent
  pas d'invite de connexion. Le mode ZIP utilise uniquement les Releases publiques.
- Sans Release publique, le mode ZIP n'affiche aucune version disponible.

## Mise à jour manuelle avec Git

Ouvrir PowerShell dans le dossier du dépôt et activer le venv.
La commande --stop-server arrête uniquement le serveur de ce dossier et attend
sa fermeture complète. Elle refuse l’arrêt si un calcul ou une file est actif :

~~~powershell
.\.venv\Scripts\Activate.ps1
python app.py --stop-server
git pull --ff-only
python scripts/update_dependencies.py
python app.py
~~~

requirements.txt est l'unique fichier de dépendances.
Le script conserve le type de PyTorch déjà installé (CPU ou CUDA).
Si les dépendances n'ont pas changé, l'étape pip peut être omise.

Pour revenir à une version publiée :

~~~powershell
python app.py --stop-server
git fetch --tags origin
git switch --detach v0.1.2
python scripts/update_dependencies.py
python app.py
~~~

Pour revenir à la dernière version de la branche principale :

~~~powershell
python app.py --stop-server
git switch main
git pull --ff-only
python scripts/update_dependencies.py
python app.py
~~~

Utiliser le nom de la branche principale du dépôt s'il diffère de main.
Un retour à une ancienne version de l'application ne modifie pas les poids des modèles.
