# Installer SpaghUI 0.1.8 — Windows x64

Un clone Git suit la branche `main` et permet de recevoir les nouveautés
entre deux versions. Pour installer précisément la **0.1.8**, utiliser
[l’archive Windows x64](https://github.com/orion4d/SpaghUI/releases/tag/0.1.8).

Pour mettre à jour une installation existante, ouvrir **Settings → Updates**.
Consulter le [guide des mises à jour et du retour de version](docs/UPDATES.md)
avant de changer de version.

## Installation conseillée : git clone

1. Installer **[Python 3.13 x64](https://www.python.org/downloads/windows/)**.
2. Installer **[Git pour Windows](https://git-scm.com/install/windows)**.
3. Ouvrir PowerShell à l'emplacement de son choix pour installer SpaghUI.

Cloner le dépôt, entrer dans le dossier créé, puis lancer l'installateur :

~~~powershell
git clone https://github.com/orion4d/SpaghUI.git
cd SpaghUI
.\installer_windows.bat
~~~

La commande git clone crée un sous-dossier **SpaghUI** à l'emplacement choisi.
On peut aussi ouvrir ce dossier dans l'Explorateur et double-cliquer sur
**installer_windows.bat**.

L'installateur crée un environnement **.venv** isolé, installe les dépendances
figées dans **requirements.txt**, puis vérifie les imports et le catalogue de nodes.
Une fois l'installation réussie, lancer :

~~~powershell
.\lancer_windows.bat
~~~

Le navigateur ouvre l'adresse affichée dans le terminal, habituellement
http://127.0.0.1:8189. Si ce port est occupé, un autre port libre est choisi
et mémorisé pour cette installation.

Le clone conserve l'historique Git et permet les mises à jour par git pull ainsi
que le retour à un tag de version. Garder ce dossier pour les mises à jour suivantes.

## Alternative : archive ZIP d'une version

Télécharger **SpaghUI-0.1.8-Windows-x64.zip** et
**SpaghUI-0.1.8-SHA256SUMS.txt** depuis la même publication.
Dans PowerShell, ouvrir le dossier contenant les deux fichiers et vérifier
que la somme SHA-256 correspond avant de décompresser l'archive.

~~~powershell
$expected = ((Get-Content .\SpaghUI-0.1.8-SHA256SUMS.txt -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash .\SpaghUI-0.1.8-Windows-x64.zip -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw 'Archive incorrecte ou incomplète.' }
~~~

Extraire entièrement l'archive dans un nouveau dossier accessible en écriture,
puis lancer **installer_windows.bat** et, après réussite, **lancer_windows.bat**.
Le ZIP sert à installer une version archivée. Il ne contient pas l'historique Git.

La première installation télécharge plusieurs Go pour PyTorch avec CUDA.
Aucun Python global, venv existant ou modèle n'est supprimé.
Ne pas extraire par-dessus une ancienne installation : utiliser un nouveau dossier,
puis copier ses modèles et créations si nécessaire.

L'installation automatique choisit CUDA 13.2 si nvidia-smi détecte une carte NVIDIA,
sinon les wheels CPU. Mettre à jour le pilote NVIDIA pour CUDA 13.2.
Si CUDA n'est pas utilisable, l'installation s'arrête avec un diagnostic.

Depuis PowerShell, pour forcer un mode :

~~~powershell
.\installer_windows.bat -Mode cuda
.\installer_windows.bat -Mode cpu
~~~

Le mode CPU installe toutes les dépendances Python ; les modèles de diffusion
de cette version nécessitent toutefois NVIDIA/CUDA.
TensorRT est un ajout facultatif : utiliser -Mode cuda -TensorRT.

## Installation manuelle complète

Depuis la racine du dépôt cloné ou du ZIP extrait :

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe scripts/update_dependencies.py --mode cuda
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_install.py --mode cuda --require-cuda
.\.venv\Scripts\python.exe app.py
~~~

Pour une installation CPU, remplacer `--mode cuda` par `--mode cpu` dans les
deux commandes et retirer `--require-cuda` de la vérification.
requirements.txt est l'unique fichier de dépendances, avec les versions directes
et transitives figées. Le script lit dans ce même fichier les versions PyTorch,
l'index CUDA et les options TensorRT.

## Éléments à installer séparément

- **Poids de modèles** — ouvrir **Models** dans la barre d’outils pour choisir les fichiers à télécharger ou consulter [docs/MODELS.md](docs/MODELS.md).
- **Ollama** : installer et lancer [Ollama](https://ollama.com/download), puis télécharger
  ses modèles. Le paquet Python ollama n'installe pas le serveur.
- **FFmpeg / ffprobe** : nécessaires à certaines fonctions audio/vidéo, disponibles sur PATH.
- **Tesseract** et ses langues : nécessaires à l'OCR, disponibles sur PATH.
- **TensorRT / ONNX** : facultatifs, déclarés dans requirements.txt ; utiliser -TensorRT avec l’installateur ou --tensorrt avec scripts/update_dependencies.py.

Les listes personnelles MetaPrompt, polices ajoutées, presets, modèles, imports et
images générées ne sont pas inclus. Des listes de démonstration neutres sont fournies.

## English quick start

Install **Python 3.13 x64** and **Git for Windows**. From your chosen installation
location, clone
https://github.com/orion4d/SpaghUI.git, enter the SpaghUI folder, run
**installer_windows.bat**, then **lancer_windows.bat** after installation succeeds.
For a fixed version, use the Windows x64 ZIP from the 0.1.8 release.

The installer creates an isolated .venv and installs pinned dependencies.
NVIDIA CUDA 13.2 is selected when nvidia-smi succeeds; otherwise CPU wheels are used.
Use -Mode cpu explicitly if needed. Diffusion requires NVIDIA/CUDA.
Weights and external applications are separate downloads; see the sections above.

## Mise à jour et rétrogradation

Utiliser **Settings > Updates**, ou consulter [docs/UPDATES.md](docs/UPDATES.md)
pour git pull, les tags de version et le retour à la branche principale.
