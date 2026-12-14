# Langue des signes — Sujet 10

Application de **visual tracking** : la caméra suit la main (21 points) et convertit un vocabulaire limité de signes en texte français.

Projet semestriel, axe **Landmark Tracking**. Sujet 10 du cahier des charges : *Sign Language Recognition*.

Guide perso en tunisien (explication du code, de la caméra et du modèle) : `Guide_TN_Langue_des_signes.pdf`.

## Modèle

**MediaPipe Gesture Recognizer** (`models/gesture_recognizer.task`), modèle préentraîné de Google.

Il fait trois choses sur chaque image, en s'appuyant sur l'image précédente (mode VIDEO, donc un vrai suivi) :

1. trouver la main ;
2. placer 21 landmarks (poignet et doigts) ;
3. classer le geste parmi : `Open_Palm`, `Thumb_Up`, `Thumb_Down`, `Victory`, `Pointing_Up`, `Closed_Fist`, `ILoveYou`.

On ne réentraîne pas le modèle. Au-dessus, l'application stabilise le geste, détecte le signe de la main « au revoir », lit les doigts tendus pour ajouter d'autres mots (D'accord, Appelle, Bien, Petit), et construit la phrase.

Chaque mot a un emoji de main qui montre le geste. Exemple : « Je Veux Prendre Un Café ». L'index en haut, même avec le pouce écarté, donne Je. Index et majeur collés donnent Veux. Les mêmes doigts écartés en V donnent Merci. La main plate, doigts collés vers le haut, donne Vous. L'index vers la droite de l'écran, même avec le pouce sorti, donne Elle. L'auriculaire seul en haut donne Un. L'index et le majeur vers le bas donnent Café. Les doigts vers le bas donnent Faire. La paume ouverte, doigts vers le côté, donne Prendre. Le tableau se parcourt avec les flèches du clavier. Il ne suit pas le geste.

| Emoji | Mot | Désignation |
| --- | --- | --- |
| Paume ouverte, doigts écartés | Bonjour | Salutation |
| Paume qui salue | Au revoir | Au revoir |
| Pouce en haut | Oui | Accord |
| Pouce en bas | Non | Refus |
| Index + majeur écartés | Merci | Remerciement |
| Index seul en haut | Je | Je veux de l'eau |
| Poing fermé | Stop | Arrêt |
| Pouce + index + auriculaire | Aime | Je t'aime |
| Cercle pouce-index | D'accord | Validation |
| Pouce + auriculaire | Appelle | Téléphone |
| Index + auriculaire | Bien | Je vais bien |
| Pincement | Petit | Un petit pain |
| Index vers la gauche | Tu | Je t'aime |
| Main plate, doigts collés | Vous | Vous |
| Index vers la droite | Elle | Même si le pouce est sorti |
| Index et majeur collés | Veux | Je veux |
| Auriculaire seul en haut | Un | Un café |
| Doigts vers le bas | Faire | Je veux faire |
| Paume ouverte, doigts sur le côté | Prendre | Je veux prendre |
| Index et majeur vers le bas | Café | Un café |
| Index vers le bas | Ici | Ici |

Entre deux mots, **baisse la main**. Sinon le même signe n'est pas répété.

## Lancer

Le projet est déjà installé dans `.venv`.

```bash
./run.sh
```

Ou :

```bash
.venv/bin/python app.py
```

Pour ouvrir une vidéo dès le départ :

```bash
.venv/bin/python app.py ma_video.mp4
```

Si `.venv` n'existe pas (autre ordinateur) :

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Testé sur macOS Apple Silicon, Python 3.15.

La fenêtre affiche la vidéo à gauche, la liste des signes et les boutons à droite, et la phrase en bas.

### Caméra

1. Clique **Ouvrir la caméra**, ou appuie sur `C`.
2. macOS demande l'autorisation : **Réglages Système → Confidentialité et sécurité → Caméra**, puis autorise **Terminal** ou **Cursor**.
3. Place la main entière dans l'image, à environ 40 cm, paume vers la caméra, lumière devant toi (pas de fenêtre derrière la main).
4. L'effet miroir est activé pour la caméra, pour que ta main droite apparaisse à droite. Touche `M` pour le couper.

Une vidéo (`.mp4`, `.mov`, …) se charge avec **Ouvrir une vidéo** (touche `V`). Filme le signe avec le téléphone si la caméra de l'ordinateur est refusée.

### Touches

| Touche | Action |
| --- | --- |
| `C` | Caméra |
| `V` | Vidéo |
| `Espace` | Pause |
| `Retour arrière` | Effacer le dernier mot |
| `M` | Effet miroir |
| `Q` | Quitter |

**Enregistrer le bilan** écrit un fichier dans `sessions/` : la phrase, l'heure de chaque mot et la confiance.

## Vérifier sans caméra

```bash
.venv/bin/python self_test.py
```

Ce script vérifie le compteur de mots, le signe « au revoir », et le chargement du modèle sur une image vide.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `app.py` | Fenêtre, caméra, vidéo, phrase |
| `sign_lang/recognizer.py` | Modèle MediaPipe, 21 points, nom du geste |
| `sign_lang/translator.py` | Stabilisation, mouvement, phrase |
| `sign_lang/drawing.py` | Squelette, trajectoire du poignet, texte sur l'image |
| `models/gesture_recognizer.task` | Poids du modèle |
| `self_test.py` | Tests de la logique |

## Limites

- Une seule main à la fois.
- Huit messages, pas l'alphabet complet ni la langue des signes tunisienne / française officielle.
- La main doit être bien visible : doigts coupés, contre-jour ou main trop loin font échouer le modèle.
- « Bonjour » attend environ une seconde immobile, pour ne pas le confondre avec « Au revoir ».
