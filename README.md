# Robot Lab — Apple Vision Pro

Deux bras robotiques Franka Panda pilotés par tes mains dans l'Apple Vision Pro. Déplace les mains pour guider les pinces, tourne les poignets pour les orienter, et rapproche le pouce de l'index pour saisir les objets. Tout tourne dans le casque, même hors ligne.

L'app s'ouvre sur une fenêtre de lancement où tu choisis un jeu. Ouvre ensuite l'« atelier », un espace immersif en mode mixte, où les deux bras apparaissent devant toi.

En option, la même main peut piloter un **vrai bras SO-101** : voir [Piloter un SO-101 réel](#piloter-un-so-101-réel).

## Les sept jeux

| Jeu | But |
|---|---|
| Formes | Attraper chaque forme et la déposer dans le trou correspondant |
| Tour | Empiler les quatre cubes sur le carré vert |
| Passe | Prendre le cylindre à gauche, le passer à droite, puis le déposer dans le panier |
| Cibles | Toucher les cibles de sa couleur avec la pince |
| Orientation | Superposer sa pince à la pince fantôme et tenir 0,8 s |
| Ouverture | Ajuster l'ouverture de la pince entre les repères et tenir 0,8 s |
| Trajectoire | Suivre la bille avec la pince à moins de 2,5 cm |

## Compiler et lancer

Il te faut Xcode avec le SDK visionOS (visionOS 2.0 minimum).

1. Ouvre `RobotLab.xcodeproj`.
2. Dans la cible **RobotLabVision**, onglet *Signing & Capabilities* : choisis ton équipe et remplace l'identifiant `com.example.RobotLabVision` par le tien.
3. Lance sur un Apple Vision Pro, ou sur le simulateur visionOS. Le suivi des mains n'existe que sur le vrai casque.

En ligne de commande, pour vérifier la compilation sans signature :

```sh
xcodebuild -project RobotLab.xcodeproj -target RobotLabVision -sdk xrsimulator CODE_SIGNING_ALLOWED=NO build
```

## Piloter un SO-101 réel

Le Vision Pro envoie la position de tes mains à un PC sur le même réseau Wi-Fi. Sur ce PC, le programme `so101/so101_bridge.py` fait suivre ta main à un bras SO-101 « follower » branché en USB :

- l'app suit un **repère au centre de ta paume** : x vers les doigts, z côté index, y = z × x ;
- la **pointe de la pince** reproduit les déplacements de ce point (en relatif, depuis l'embrayage) ;
- la pince prend l'**orientation de ta paume** : main tenue comme pour serrer une main (pouce en haut, doigts devant) = pince au repos, mâchoires qui s'ouvrent vers le haut. Le SO-101 a 5 axes : il suit l'inclinaison et la rotation autour des doigts, pas le pivotement sur le côté (seule la base tourne) ;
- **pouce contre index** ferme la pince.

Les boutons de l'atelier agissent aussi sur le vrai bras : *Pause*, *Recaler* (le bras ne bouge pas, tu replaces ta main), *Départ* (retour à la pose de départ) et le curseur *Amplitude*.

```mermaid
flowchart LR
    A["Vision Pro<br/>app Robot Lab"] -- "Wi-Fi, UDP<br/>mains, 60 fois/s" --> B["PC<br/>so101_bridge.py"]
    B -- "USB" --> C["SO-101 follower"]
```

### Ce qu'il faut

- Un SO-101 follower **monté et numéroté**, puis **calibré** : avec le tableau de bord `so101/calibration_studio.py` (voir [Calibrer le bras](#calibrer-le-bras)) ou `lerobot-calibrate`.
- Une alimentation **5 V d'au moins 4 A** pour les moteurs 7,4 V. Avec 2 A, l'épaule et le coude se mettent en surcharge dès qu'ils soulèvent le bras.
- Python avec **LeRobot 0.4.x** : `pip install "lerobot[feetech]==0.4.1"` (les versions 0.5 et suivantes ont changé d'organisation). Sur un Mac, voir [Tout sur un Mac](#tout-sur-un-mac-sans-pc).
- La base du bras **fixée à la table**, et de la place autour.

Toutes les commandes ci-dessous se lancent dans le dossier `so101`, avec l'environnement LeRobot activé. Remplace `COM8` par le port de ton bras (`lerobot-find-port`).

### Tout sur un Mac (sans PC)

Le Mac installe l'app sur le casque **et** pilote le bras : le SO-101 est branché en USB sur le Mac, et le Mac et le Vision Pro sont sur le même Wi-Fi (un partage de connexion d'iPhone convient).

**Une seule fois, de préférence sur un vrai Wi-Fi** (LeRobot télécharge environ 2 Go, dont PyTorch) :

```sh
brew install uv          # ou : python3 -m pip install uv
git clone https://github.com/Pacotiber/robot-lab-vision.git
cd robot-lab-vision/so101
uv venv --python 3.10
source .venv/bin/activate
uv pip install "lerobot[feetech]==0.4.1"
```

Dans chaque nouveau Terminal, reviens dans `robot-lab-vision/so101` et refais `source .venv/bin/activate`.

**Le port du bras** : branche la carte des moteurs, puis `ls /dev/tty.usbmodem*` (ou `lerobot-find-port`). Il ressemble à `/dev/tty.usbmodem5A7A0185431`. C'est lui qui remplace `COM8` dans toutes les commandes.

**La calibration** : avec le tableau de bord, comme sur un PC (voir [Calibrer le bras](#calibrer-le-bras)). Si le bras a déjà été calibré sur un autre ordinateur, tu peux aussi copier son fichier `~/.cache/huggingface/lerobot/calibration/robots/so101_follower/follower.json` au même endroit sur le Mac.

**Puis, comme sur un PC :**

```sh
python so101_bridge.py --port /dev/tty.usbmodemXXXX --align     # une fois après chaque calibration
python so101_bridge.py --port /dev/tty.usbmodemXXXX --check     # vérifie les sens
python so101_bridge.py --port /dev/tty.usbmodemXXXX             # pilotage
```

Au premier lancement, macOS demande si Python peut **accepter les connexions entrantes** : réponds *Autoriser*, sinon les paquets du casque n'arrivent pas. L'adresse affichée par le pont (`172.20.10.x` sur un partage d'iPhone) est celle à entrer dans l'app.

Pour essayer sans casque, `python fake_vision.py` dans un deuxième Terminal pilote le bras au clavier.

### Calibrer le bras

Le tableau de bord `calibration_studio.py` calibre le bras articulation par articulation, dans le navigateur :

```sh
python calibration_studio.py        # puis ouvre http://127.0.0.1:8086
```

1. Choisis *Follower*, le port du bras, l'identifiant `follower`, puis *Connecter*.
2. Mets le bras **en équerre** (image ci-dessous) et clique **Home pour tout**.
3. Pour chaque articulation : clique dessus (elle devient libre), amène-la à une **vraie butée mécanique** puis *Butée A*, à l'autre butée puis *Butée B*. La table n'est pas une butée : fais dépasser le bras du bord si besoin.
4. *Enregistrer*. La calibration est écrite dans les moteurs et dans le fichier de LeRobot, `~/.cache/huggingface/lerobot/calibration/robots/so101_follower/follower.json`.

**C'est ce fichier que la téléopération utilise** : `so101_bridge.py --id follower` (l'identifiant par défaut) le charge et vérifie que les moteurs lui correspondent. Après chaque nouvelle calibration, refais `--align`. L'onglet *Pilotage* du tableau de bord permet aussi de bouger chaque articulation en degrés, dans la plage calibrée, et affiche l'effort de chaque moteur.

Déconnecte le tableau de bord (ou arrête-le avec `Ctrl+C`) avant de lancer le pont : un seul programme à la fois peut utiliser le port.

### Première fois : aligner le bras (2 minutes)

Le programme doit savoir où sont les zéros des articulations de **ton** bras.

```powershell
python so101_bridge.py --port COM8 --align
```

Les moteurs sont libres, rien ne bouge tout seul. Le programme te demande quatre choses, avec Entrée après chacune :

1. tenir le bras **en équerre**, comme sur l'image : c'est le zéro de chaque articulation ;
2. l'amener dans une deuxième pose (penché vers l'avant-droite, pince vers la table, tournée d'un quart de tour) : c'est ainsi qu'il mesure le **sens** de chaque moteur ;
3. fermer la pince à fond ;
4. l'ouvrir en grand.

![Pose en équerre pour l'alignement](so101/so101_equerre.png)

Vérifie ensuite avec les moteurs : le bras se lève en pose de départ, puis chaque articulation bouge un peu et le programme dit ce que tu dois voir.

```powershell
python so101_bridge.py --port COM8 --check
```

L'alignement est à refaire après chaque nouvelle calibration LeRobot.

### Lancer

1. Sur le PC :

   ```powershell
   python so101_bridge.py --port COM8
   ```

   Il affiche l'**adresse IP du PC** et le **port**, puis lève le bras en pose de départ quand tu appuies sur Entrée.
2. Dans l'app, active **Piloter un SO-101 réel** (fenêtre de lancement ou *Réglages*) et entre cette adresse et ce port.
3. Assieds-toi **derrière le bras, tourné dans le même sens que lui**, ouvre l'atelier et présente ta main droite.
4. `Ctrl+C` sur le PC : le bras revient à sa position de repos, puis les moteurs sont relâchés.

Options utiles : `--hand left`, `--scale 0.7` (le bras bouge moins que la main), `--speed 60` (plus lent, en °/s), `--min-z 3` (hauteur minimale de la pince, en cm), `--yaw 180` (tu es face au bras), `--rotation relative` (la pince copie les rotations de ta main depuis l'embrayage au lieu de prendre son orientation), `--offset 8` (le point qui pilote la pince est 8 cm devant le centre de la paume, le long des doigts).

À l'embrayage, si ta paume n'est pas orientée comme la pince, le poignet tourne vers l'orientation de ta main (vitesse limitée par `--speed`) pendant que la pointe reste en place. La pose de départ correspond à une paume doigts devant, inclinée de 45° vers le bas, pouce en haut.

Dans l'atelier, *Réglages → Masquer les bras virtuels* enlève les deux Panda et la table de jeu pour mieux voir le vrai bras.

### Essayer sans casque, ou sans robot

```powershell
python so101_bridge.py --dry-run     # sans robot : affiche où irait la pince
python fake_vision.py                # remplace le casque : une main pilotée au clavier
python test_so101.py                 # tests de la cinématique et de la logique de pilotage
```

`fake_vision.py` envoie exactement les mêmes paquets que l'app. Tu peux donc piloter le vrai bras au clavier avant d'avoir le casque.

### Sécurités

- Le bras ne se déplace jamais au premier paquet : la main et la pince prennent d'abord une référence (seul le poignet peut tourner ensuite, pour prendre l'orientation de ta paume).
- Sans nouvelles du casque pendant 0,3 s, le bras garde sa position.
- Vitesse des articulations limitée, articulations maintenues dans la course calibrée.
- La **pointe de la pince** reste au-dessus de la table (`--min-z`), y compris pendant la montée, le retour *Départ* et le rangement : ces trajets sont vérifiés avec le modèle avant d'être faits, et refusés s'ils passaient sous la table. Le reste du bras (coude, poignet) n'est pas surveillé : garde la zone dégagée.
- Un saut du suivi de la main de plus de 15 cm est ignoré.
- En cas de défaut moteur (surcharge, tension), le bras est figé et le casque l'affiche.
- Ces sécurités reposent sur l'alignement : s'il est faux, les hauteurs calculées le sont aussi.

### Si ça ne marche pas

| Symptôme | À vérifier |
|---|---|
| « Aucun paquet reçu » sur le PC | Adresse et port dans l'app ; casque et ordinateur sur le même Wi-Fi ; pare-feu : sous Windows autoriser Python (un partage de connexion compte comme réseau *public*), sous macOS *Autoriser* les connexions entrantes |
| « Hors de la plage calibrée » | Une articulation est en dehors de ce que la calibration a enregistré : le moteur sauterait jusqu'à sa butée. Pose le bras au repos ; si ça persiste, refais la calibration puis `--align` |
| « pas de réponse du PC » dans le casque | Le programme est-il lancé ? Certains Wi-Fi (écoles, hôtels) interdisent aux appareils de se parler : utilise un partage de connexion |
| Défaut « surcharge » | Alimentation trop faible, ou bras bloqué. Coupe puis rallume le 5 V |
| Le bras part de travers | Refais `--align`, puis `--check` |

## Organisation du code

| Fichier | Rôle |
|---|---|
| `VisionApp/RobotLabApp.swift` | Point d'entrée : fenêtre de lancement, choix du jeu, espace immersif |
| `VisionApp/RobotLabModel.swift` | État de l'app, commande manuelle des bras, envoi des mains vers le PC (`RealRobotLink`) |
| `VisionApp/AppleHandTracking.swift` | Suivi des mains ARKit (position, orientation, pincement filtré) |
| `VisionApp/RobotMath.swift` | Cinématique et calculs de pose des bras |
| `VisionApp/RobotModel.swift` | Chargement et affichage du modèle 3D du robot (`robot/robot.json` + `robot/robot.bin`) |
| `VisionApp/RobotGames.swift` | Règles, scores et déroulement des sept jeux |
| `VisionApp/GameGeometry.swift` | Objets et géométrie des jeux |
| `so101/calibration_studio.py` | Tableau de bord web : calibration articulation par articulation, pilotage en degrés |
| `so101/so101_bridge.py` | Sur le PC : reçoit les mains, calcule les angles et commande le SO-101 |
| `so101/so101_kinematics.py` | Modèle géométrique du SO-101 (direct et inverse) |
| `so101/fake_vision.py` | Faux casque pour les essais (clavier ou cercle automatique) |
| `so101/test_so101.py` | Tests sans robot ni casque |

## Crédits

Le modèle du bras Franka Emika Panda (dossier `robot/`) a été converti depuis [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (Google DeepMind). Il est distribué sous licence Apache-2.0 : voir `robot/LICENSE`.

La géométrie du SO-101 (`so101/so101_kinematics.py` et l'image de la pose en équerre) vient du modèle `so101_new_calib` du dépôt [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (The Robot Studio), sous licence Apache-2.0.
