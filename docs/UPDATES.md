# Mises à jour et retour de version

## Depuis Settings

La rubrique **Settings → Updates** affiche la version du fichier `VERSION` et,
pour un clone Git, la branche et le commit. Les versions de développement
portent le suffixe `-dev`.

1. **Check for updates** consulte le dépôt et les versions publiées. Cette
   consultation reste possible quand le code contient des modifications locales.
2. Choisir **Repository** pour suivre la branche principale, **GitHub Releases**
   pour installer une version publiée ou **Previous installations** pour restaurer
   une sauvegarde. La sélection d'une version antérieure permet de rétrograder.
3. Pour utiliser un fichier déjà téléchargé, cliquer sur **Choose local ZIP**.
   Choisir le ZIP Windows de la release SpaghUI. L’archive doit contenir son
   manifeste et les empreintes des fichiers doivent correspondre. Ces contrôles
   ne garantissent pas la provenance. Utiliser uniquement une archive de confiance.
4. Cliquer sur **Install selected version** et confirmer. Une fois la file de
   calcul vide et les fichiers installés, cliquer sur **Restart SpaghUI** ou
   **Restart and update dependencies**. Les onglets sont restaurés sans les mots de passe.

### Clone Git

L’application suit la branche principale d’origin en avance rapide uniquement.
Avant l’installation, enregistrer les changements suivis dans un commit ou les
mettre de côté avec Git. Une release utilise son tag en HEAD détaché. Pour un
ZIP hors ligne, le tag doit déjà exister en local et son contenu doit correspondre
à l’archive. Relancer **Check for updates** pour récupérer les tags manquants.
**Repository** permet de revenir sur la branche principale.

### Installation depuis un ZIP

La branche `main` de `orion4d/SpaghUI` est téléchargée au commit affiché.
Les releases utilisent leurs archives publiées. Les fichiers modifiés depuis
le dernier manifeste sont protégés. Les workflows existants, modèles, données,
caches et environnements Python sont conservés. Une installation écrase le code
applicatif géré, y compris les ajouts de développement absents de la cible.
Les sauvegardes se trouvent dans `data/updates/backups/`.

Les archives **Code → Download ZIP** et **Source code** de GitHub ne sont pas
des installations gérées. Certaines anciennes archives contiennent un manifeste
périmé. Pour reprendre les mises à jour, installer un clone Git ou le ZIP
**Windows x64** de la release dans un autre dossier, puis transférer ses fichiers
personnels. Garder l’ancienne installation jusqu’à vérification. Ne pas supprimer
le manifeste d’une installation issue du ZIP Windows.

En cas d’échec de la mise à jour des dépendances, le lanceur restaure les anciens
fichiers et réessaie l’installation des dépendances précédentes dans le même venv.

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
git switch --detach 0.1.7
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
