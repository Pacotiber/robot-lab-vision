# Robot Lab Hands — Apple Vision Pro

Choisis la main pilote, touche **Start SO-101** et ouvre la main devant toi. Déplace la main pour guider le bras et pince les doigts pour saisir un objet. Avant de passer le casque, touche **Pause**. [Mode d’emploi du SO-101](#piloter-un-so-101-réel)

**3D simulation** donne accès aux deux bras Franka Panda et aux sept jeux. **Hand tracking** affiche les squelettes et un plateau d’objets que tu peux saisir ou pousser d’une pichenette.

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

### Préparer une installation hors ligne

Après avoir configuré la signature dans Xcode, connecte le casque au Mac et lance **Préparer Vision Pro.command** pendant que le Mac dispose d’Internet. **Lancer Vision Pro.command** installe ensuite le build signé sur le même réseau local. Pour emporter un seul fichier, exporte le lanceur autonome sur le Mac de préparation.

    python3 tools/vision_launch.py --export-launcher "$HOME/Downloads/Lancer Robot Lab Hands.command"

Le fichier autonome contient l’app signée et vérifie le profil avant l’installation. Il fonctionne sur un Mac avec Xcode et un casque jumelé inclus dans ce profil, jusqu’à son expiration. Tu peux vérifier le fichier avec `--check`. Si plusieurs casques sont connectés, le script du dépôt accepte `--device UDID`.

## Piloter un SO-101 réel

Le casque envoie au pont UDP la pose d’une seule main. Le suivi `.predicted` est actif par défaut. La paume guide la pointe de la pince. Après **Start**, les mâchoires s’alignent progressivement sur la ligne pouce–index, même si la main est déjà tournée. L’alignement démarre en douceur sur une seconde et respecte la vitesse choisie. Le SO-101 a cinq axes. Quand il ne peut pas reproduire tous les angles, il privilégie la position de la pointe et rapproche les mâchoires de la direction demandée dans le plan disponible.

```mermaid
flowchart LR
    A["Vision Pro<br/>app Robot Lab"] -- "Wi-Fi, UDP<br/>main pilote, jusqu’à 60 fois/s" --> B["PC<br/>so101_bridge.py"]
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
python so101_bridge.py --port /dev/tty.usbmodemXXXX --where     # moteurs libres : la pose lue est-elle la vraie ?
python so101_bridge.py --port /dev/tty.usbmodemXXXX --check     # pose de départ et sens : obligatoire avant de piloter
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
3. Pour chaque articulation : clique dessus (elle devient libre), amène-la à une **vraie butée mécanique** puis *Butée A*, à l'autre butée puis *Butée B*. La table n'est pas une butée : fais dépasser le bras du bord si besoin. Va bien jusqu'au bout des deux côtés : le zéro de l'articulation est pris au milieu de cette course.
4. *Enregistrer*. La calibration est écrite dans les moteurs et dans le fichier de LeRobot, `~/.cache/huggingface/lerobot/calibration/robots/so101_follower/follower.json`.

**C'est ce fichier que la téléopération utilise** : `so101_bridge.py --id follower` (l'identifiant par défaut) le charge et vérifie que les moteurs lui correspondent. Après chaque nouvelle calibration, refais `--align`. L'onglet *Pilotage* du tableau de bord permet aussi de bouger chaque articulation en degrés, dans la plage calibrée, et affiche l'effort de chaque moteur.

Déconnecte le tableau de bord (ou arrête-le avec `Ctrl+C`) avant de lancer le pont : un seul programme à la fois peut utiliser le port.

### Première fois : aligner le bras, puis vérifier (5 minutes)

Le programme doit savoir où sont les zéros des articulations de **ton** bras, et dans quel sens tourne chaque moteur.

```powershell
python so101_bridge.py --port COM8 --align
```

Les moteurs sont libres, rien ne bouge tout seul. Le programme te demande quatre choses, avec Entrée après chacune :

1. tenir le bras **en équerre**, comme sur l'image. Le point qui compte : la pince bien **à plat**, mâchoire mobile en haut (c'est le zéro de la rotation du poignet) ;
2. poser le bras **au repos**, replié comme quand il est rangé, pince posée sur la table devant la base : c'est ainsi qu'il trouve le **sens** de l'épaule, du coude et du poignet ;
3. fermer la pince à fond ;
4. l'ouvrir en grand.

![Pose en équerre pour l'alignement](so101/so101_equerre.png)

**D'où viennent les zéros.** Pour la base, l'épaule, le coude et le poignet, le zéro est le **milieu de la course** entre les deux butées mécaniques, donc le milieu de la plage balayée pendant la calibration (position de repos comprise) : c'est la convention du modèle `so101_new_calib` et celle de LeRobot. Une équerre tenue à la main est bien moins précise (plusieurs degrés, et jamais deux fois la même) : elle ne sert que pour la rotation du poignet, et en secours pour une articulation dont la calibration n'a pas balayé toute la course (le programme le signale : refais alors la calibration de butée à butée). À la fin, `--align` annonce à quelle hauteur le modèle place la pince au repos : posée sur la table, elle doit se lire à 0 cm, à 1 ou 2 cm près.

Vérifie ensuite, dans cet ordre. D'abord sans moteur :

```powershell
python so101_bridge.py --port COM8 --where
```

Le programme affiche en direct où il croit que la pince est (distance devant l'axe de rotation de la base, hauteur au-dessus de la table, inclinaison) et les cinq angles. Bouge le bras à la main : au repos, puis le bout de la pince posé sur la table tout près de la base et loin devant, la hauteur affichée doit rester entre −1 et +1 cm ; levée de 10 cm à la règle, elle doit monter de 10 cm. Si ce n'est pas le cas, ne va pas plus loin : l'alignement est faux.

Puis avec les moteurs :

```powershell
python so101_bridge.py --port COM8 --check
```

Le bras se lève en **pose de départ** : bout de la pince à **22 cm devant l'axe de rotation de la base, 14 cm au-dessus de la table, incliné de 45° vers le bas** (à vérifier à la règle). Puis chaque articulation bouge un peu et revient. À chaque étape le programme dit ce que tu dois voir et te demande si c'est le cas (`o` = oui, `n` = non ; Entrée seule ne suffit pas). Si la base ou la rotation du poignet partent à l'envers, il corrige leur sens dans le fichier d'alignement et te demande de relancer `--check` ; si la pince se ferme au lieu de s'ouvrir, il échange les deux positions. **Le pilotage refuse de démarrer tant que `--check` n'a pas réussi** avec ce fichier.

`--align`, `--where` et `--check` sont à refaire après chaque nouvelle calibration LeRobot.

### Lancer

1. Sur le PC :

   ```powershell
   python so101_bridge.py --port COM8
   ```

   Il affiche l'**adresse IP du PC** et le **port**, puis où il lit la pince avant d'allumer les moteurs (au repos : une dizaine de centimètres devant l'axe de la base, 0 cm au-dessus de la table). Si cette pose est impossible (une articulation enregistrée à l'envers), il refuse de démarrer et dit laquelle. Sinon il lève le bras en pose de départ quand tu appuies sur Entrée.
2. À la première connexion, touche **Connect SO-101**, saisis l’adresse du pont et le port affichés, puis **Save connection**. **Connection** permet ensuite de les modifier.
3. Assieds-toi derrière le bras, tourné dans le même sens. Choisis ta main, touche **Start SO-101** et écarte le pouce et l’index. Garde la main ouverte et stable le temps que la barre se remplisse. Le pont prend cette position comme référence. Le poignet commence ensuite à s’aligner.
4. **Pause** suspend la commande. Pour changer de personne, garde le bras en pause pendant le passage du casque. La personne suivante se place derrière la base, regarde dans le sens du bras, touche **Start** puis ouvre la main. Le casque reprend la direction à chaque démarrage et la garde pendant le pilotage, même si on tourne la tête. Pour changer de côté, reviens à l’accueil avec **Exit**. **Return home** ramène le bras à sa pose de départ.
5. Avec Ctrl+C sur le PC, le bras revient au repos puis les moteurs sont relâchés.

**Arm speed** règle la vitesse de 5 à 100 % du plafond du pont. Pour ce pilote, le plafond commun aux followers C001 et C018 est de 270°/s. Pour les C001, `--servo-model C001` permet 312°/s. `--speed 60` limite la consigne à 60°/s. La vitesse physique dépend de la charge et de l’alimentation.

**Settings → Hand & robot → Gripper speed** règle uniquement l’ouverture et la fermeture de la pince, de 5 à 100 %. À 100 % par défaut, la consigne passe d’une butée à l’autre en 0,25 s même si le bras est ralenti. L’effort, la course mécanique et la vitesse du moteur déterminent le temps réel.

Dans **Settings → Hand & robot → Wrist angle**, le casque retient le mode choisi. Les modes de flexion et d’inclinaison affichent ta mesure en degrés.

- **Wrist bend** (par défaut) reproduit la flexion du poignet par rapport à l’avant-bras. Lève le bras en gardant le poignet droit pour conserver le même angle au poignet du robot. Si l’avant-bras est masqué, cet angle est maintenu.
- **Hand tilt** reproduit l’inclinaison de la main par rapport à l’horizontale. Une main à plat vise une pince horizontale. Dans ces deux modes, le roulis suit la ligne pouce–index dans le plan de la pince.
- **Finger line** utilise les deux axes du poignet pour viser directement la ligne pouce–index. À proximité du contact, la paume prend le relais pour limiter les rotations parasites.

Si le roulis physique est inversé malgré une calibration mécanique correcte, **Reverse wrist rotation** inverse uniquement cet axe. Lorsque la main dépasse une butée, la pince repart dès que tu reviens. Au ras de la table, le pont tient compte du volume des deux mâchoires et mémorise la course verticale utile. Lève la main pour remonter. L’indication **Speed limited** précise si la vitesse est réduite par l’effort, la tension ou la reprise après un défaut.

Mets à jour le pont et l’app ensemble. Si le sélecteur est grisé, vérifie le message affiché sous les deux options. Le mode de lancement `--rotation relative` garde la priorité sur ce réglage.

**Automatic** utilise une course de 40 cm et mesure l’écart des doigts à chaque démarrage. Pour personnaliser la course et les deux positions de la pince, choisis **Pause → Settings → Hand & robot → Calibrate hand**. Les quatre mesures guidées sont facultatives et enregistrées par main. Le casque revient au mode automatique à la prochaine ouverture du pilotage. Le calibrage mécanique se fait toujours côté pont.

Pendant les interactions avec le panneau, le réglage de la vitesse ou l’ouverture de **Settings**, le bras et la pince tiennent leur position. Une fois les réglages terminés, la main reprend le pilotage depuis son nouvel emplacement. La pince attend un mouvement volontaire des doigts. Si elle tenait un objet, reprends la main pincée avant de l’ouvrir pour le relâcher. Une ouverture ou une fermeture déjà détectée peut se terminer pendant une brève occultation des doigts, tant que la paume reste visible.

Dans **Settings**, tu peux changer le lissage, le mode de suivi et l’horizon ARKit pendant le pilotage. En mode superposé, le squelette orange pilote le bras en `.predicted` et le cyan affiche `.continuous`. Pendant une perte de suivi, la pince et le bras tiennent leur position. Au retour de la main, le pont interpole sur 0,2 s depuis la dernière pose commandée vers la cible courante en conservant le repère initial.

Le pont accepte aussi `--scale 0.7` pour réduire l’amplitude, `--min-z 3` pour garder la pince à 3 cm au-dessus de la table, `--yaw 180` si tu es face au bras et `--rotation relative` pour reproduire les rotations depuis l’embrayage. Pour les autres émetteurs, `--hand left` sélectionne la main gauche.

### Semi-auto · choisir une bouteille dans la pièce

Ce mode expérimental cible les bouteilles en plastique **debout, bouchonnées, d’environ 21 cm de haut et 6,5 cm de diamètre**. Il utilise le Vision Pro et le SO-101. Il ne demande ni caméra externe ni repère imprimé. Le premier essai se fait avec une bouteille vide et un espace dégagé. La prise se termine sur place, sans soulever la bouteille.

**Essai sans moteur.** Dans le dossier `so101`, lance `python so101_bridge.py --dry-run --no-camera`. La fenêtre du casque doit indiquer **Simulation**. Le pont, `so101_pick.py` et `so101_kinematics.py` doivent venir de la même version. Le mode **Manual** reste disponible et garde ses réglages.

1. Place le bras à sa pose de départ, immobile. Dans le casque, choisis **Semi-auto → Set up pickup**. Autorise le suivi des mains et l’accès à l’environnement.
2. Pour **Front of base**, touche **Measure** puis pose le bout de l’index droit sur la table, au centre juste devant le bord avant de la base. Pour **Under the gripper**, fais la même chose à la verticale de l’extrémité de la mâchoire fixe, en bas. Les deux points sont espacés d’environ 19 cm. Garde le doigt immobile après le décompte.
3. Vérifie les deux points orange sur l’axe de la base et la pointe de la pince. S’ils sont décalés, choisis **Redo**. Sinon, écarte les mains et confirme **They line up**. Recommence après un déplacement du bras ou une interruption du suivi du casque.
4. Pose la bouteille dans la bande bleue, à 29–34 cm de l’axe de la base, devant le bras. Laisse au moins 16 cm entre deux bouteilles et garde le trajet libre. Observe la bouteille sous plusieurs angles. La détection peut échouer avec le plastique transparent, les reflets ou une reconstruction 3D trop grossière.
5. Regarde la surbrillance cyan **sur la bouteille choisie**, puis pince une fois à distance. Le pont vérifie le trajet avant d’ouvrir les mâchoires, d’orienter le poignet et d’approcher le goulot. **Stop** interrompt la commande. Vérifie la prise visuellement, puis utilise **Open gripper** pour relâcher. Dégage la table avant de revenir à **Return home** en mode manuel.

**Bras réel.** Après avoir validé le repérage en simulation et l’alignement mécanique du bras, exécute `python so101_bridge.py --port COM8 --allow-pick --no-camera` sur l’ordinateur relié au bras, en remplaçant `COM8` par son port. La prise automatique est désactivée sur le bras sans `--allow-pick`. Utilise un réseau local de confiance. Le protocole UDP n’authentifie pas les opérateurs. Ne place personne dans la trajectoire, garde l'interrupteur accessible et ne déplace pas la bouteille pendant l’approche. La détection des mains peut manquer une main masquée. Les contrôles logiciels ne vérifient pas tous les obstacles. La résistance et la position des servos ne prouvent pas que la bouteille est tenue.

**Détection locale.** L’app regroupe les points du maillage ARKit dans la zone de travail. Elle ajuste les arcs du corps, mesure le profil à plusieurs hauteurs et échantillonne une surface de révolution à partir de ces mesures. [PointNet pour ModelNet40](https://huggingface.co/DavidHanSZ/pointnet-modelnet40) classe chaque forme parmi 40 catégories sur le casque, avec des poids préentraînés convertis en Core ML. Seules les bouteilles qui passent les contrôles de forme, de dimensions, de stabilité et de distance sont sélectionnables. Une fois la pince devant le goulot, le suivi vérifie le corps encore visible. La perte de la cible, une main détectée dans la zone, la perte de liaison ou un défaut annulent la séquence. La sélection est à refaire après un arrêt.

Le casque envoie au pont la position sélectionnée en mètres. Les données de la pièce et le regard restent sur le casque. La sélection passe par le geste indirect de visionOS. L’option [highFrameRateTrackingEnabled](https://developer.apple.com/documentation/arkit/referenceobject/configuration/highframeratetrackingenabled) s’applique uniquement si un laboratoire ajoute à la cible Xcode un fichier ARKit compatible nommé `Bottle50.referenceobject` représentant la même bouteille à échelle réelle, axe Y vers le haut, sous visionOS 27 ou ultérieur. Le modèle généraliste inclus ne nécessite ni ce fichier ni entraînement.

### Essayer sans casque, ou sans robot

```powershell
python so101_bridge.py --dry-run     # sans robot : affiche où irait la pince
python fake_vision.py                # remplace le casque : une main pilotée au clavier
python test_so101.py                 # tests de la cinématique et de la logique de pilotage
```

`fake_vision.py` envoie exactement les mêmes paquets que l'app. Tu peux donc piloter le vrai bras au clavier avant d'avoir le casque.

### Sans casque : une caméra stéréo et MediaPipe

`so101/stereo_hand.py` remplace le Vision Pro par une caméra stéréo (une caméra USB qui donne les deux images côte à côte, ou deux webcams fixées ensemble). MediaPipe trouve les 21 points de la main dans chaque image, la stéréo les place en 3D en mètres, puis le programme calcule **le même repère de paume et le même pincement que l'app** et envoie **les mêmes paquets**. Le pont ne change pas : embrayage, orientation absolue, cinématique inverse et sécurités restent les mêmes.

Une seule fois, dans `so101/`, un **environnement à part** : celui de LeRobot a un OpenCV sans fenêtres, et MediaPipe y ajouterait un second OpenCV. Ce programme n'a besoin que de MediaPipe (qui apporte OpenCV et numpy) et parle au pont par le réseau.

```powershell
uv venv .venv-stereo --python 3.12
uv pip install --python .venv-stereo mediapipe
curl.exe -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
.venv-stereo\Scripts\python stereo_calibrate.py --square 25
```

La calibration se fait avec un damier imprimé (9 × 6 coins intérieurs) collé bien à plat : mesure le côté d'une case à la règle et donne-le en mm à `--square`. Présente le damier à 30–80 cm, sous des angles variés, garde une vingtaine de vues (espace) puis calcule (C). L'erreur stéréo affichée doit être sous 1 px.

Ensuite, dans deux terminaux :

```powershell
python so101_bridge.py --port COM8 --rotation relative     # environnement LeRobot ; ou --dry-run
.venv-stereo\Scripts\python stereo_hand.py
```

Commence avec `--dry-run`, puis `--rotation relative`, tant que l'inclinaison et le roulis affichés sur la vidéo ne correspondent pas à ta main (doigts devant, pouce en haut : 0° et 0°) : un repère de caméra faux ferait tourner le poignet de travers à l'embrayage.

- **Placement de la caméra** (`--mount`) : `face` (défaut), posée devant toi à hauteur des mains et tournée vers toi ; `top`, au-dessus des mains et tournée vers le bas, le haut de l'image vers l'avant. `--tilt 20` si elle est inclinée (vers le bas pour `face`). Le repère doit être juste pour l'orientation : vérifie qu'une main tenue comme pour serrer une main laisse la pince à l'horizontale.
- **Caméra** : `--left 0` (numéro de la caméra stéréo), `--right 1` si ce sont deux webcams, `--width 2560 --height 720` pour l'image côte à côte complète, `--swap-views` si gauche et droite sont inversées, `--api dshow` si Windows n'ouvre pas la caméra.
- **Main** : `--hand left`, ou `--swap-hands` si MediaPipe confond tes mains (le nom de la main est écrit sur la vidéo).
- **Orientation de la paume** : `--orient stereo` (défaut) la calcule sur les points triangulés ; `--orient model` la prend dans la main 3D de MediaPipe, qui n'a pas le bruit de profondeur de la stéréo. Essaie les deux.
- **Touches dans la fenêtre vidéo** : espace = *Pause*, C = *Recaler*, H = *Départ*, Q = quitter.

Précision attendue (simulation, main à 50 cm, base de 6 cm, 1280 px par image, 1 à 2 px d'erreur MediaPipe, avec le filtre) : 2 à 4 mm de bruit en position, surtout en profondeur, et 2 à 6° sur l'orientation de la paume, plus qu'avec le Vision Pro. Reste à 40–50 cm de la caméra ; une base plus large et une image plus grande réduisent ce bruit. `python test_stereo.py` vérifie toute la chaîne sur une main simulée, sans caméra ni MediaPipe.

### Sans casque : un iPhone posé sur la table

L'app **HandCam** (`iPhoneApp/`) fait tourner MediaPipe sur l'iPhone et envoie, à chaque image, les 21 points de chaque main (en pixels et en 3D) et la profondeur sous chaque point à `so101/phone_hand.py`, qui calcule un repère de paume et le pincement pour piloter le même pont. Le PC affiche un **tableau de bord** (http://localhost:8090) : la vidéo du téléphone avec les points de la main, la main en 3D avec les axes de la paume, l'inclinaison, le roulis, le pincement et les boutons *Pause*, *Recaler*, *Départ*.

Le téléphone est **posé à plat, caméras vers le plafond**, la main 25 à 50 cm au-dessus. Une seule caméra donne la direction de chaque point mais mal sa distance : MediaPipe fournit la forme 3D de la main à une taille moyenne, et la position vient de là. Avec *Arrière ×2*, les deux caméras arrière donnent une carte de profondeur (stéréo d'Apple, relative et assez bruitée sur l'iPhone 14) qui sert à mesurer **une fois** la taille de ta main pendant la première seconde ; *Avant TrueDepth* (téléphone écran vers le haut) donne une profondeur absolue, plus fiable. Sans profondeur, les déplacements sont simplement à l'échelle d'une main moyenne.

**Installer l'app sans Mac** (Windows + Sideloadly) : GitHub compile l'app à chaque push (job *Compilation de l'app iPhone HandCam* dans l'onglet *Actions*) et publie `HandCam.ipa`, non signée, dans l'artefact `HandCam-ipa`. Télécharge-le (`gh run download --name HandCam-ipa`), ouvre Sideloadly, branche l'iPhone, glisse `HandCam.ipa`, entre ton identifiant Apple et lance *Start*. Avec un compte gratuit, l'app expire au bout de 7 jours : relance Sideloadly. Puis sur l'iPhone : *Réglages > Général > VPN et gestion de l'appareil* pour faire confiance au développeur, et active le *Mode développeur* (*Réglages > Confidentialité et sécurité*) si iOS le demande.

**Ou avec un Mac** (Xcode, le téléphone branché) :

```bash
brew install xcodegen
cd iPhoneApp && xcodegen && open HandCam.xcodeproj
```

Dans Xcode : *Signing & Capabilities* > ton compte Apple, choisis l'iPhone, ▶. Le modèle `hand_landmarker.task` est téléchargé à la première compilation.

Au premier lancement, autorise la caméra et le réseau local.

**Lancer**, d'abord avec `--dry-run` (le bras ne bouge pas) jusqu'à ce que le tableau de bord montre des angles justes, dans deux terminaux du PC (l'environnement LeRobot suffit, `phone_hand.py` n'a pas besoin de MediaPipe) :

```powershell
python so101_bridge.py --port COM8     # ou --dry-run
python phone_hand.py
```

`phone_hand.py` affiche l'adresse IP à taper dans HandCam ; l'app démarre seule ensuite. Le PC et l'iPhone doivent être sur le même Wi-Fi, et Windows doit autoriser Python (ports UDP 8766 et TCP 8767).

1. Tends la main à plat au-dessus du téléphone, doigts vers l'avant du bras, et clique **Calibrer l'avant** : c'est la seule chose que le programme ne peut pas deviner (comment le téléphone est tourné sur la table). Elle est gardée dans `.phone_mount.json` ; refais-la si tu changes de caméra (arrière / avant) ou si tu tournes le téléphone.
2. Vérifie sur le tableau de bord que la main tenue comme pour serrer une main donne inclinaison et roulis proches de 0°, et que le nom de la main est juste (sinon *Inverser gauche/droite*).
3. Fais le **Zéro** (obligatoire, voir plus bas) : main à plat au-dessus du téléphone, clique **Zéro**, puis **Pause** pour que le bras parte.

Le curseur **Vitesse** du tableau de bord ralentit le bras : 100 % = la limite du pont (`--speed`, 90°/s par articulation par défaut), 25 % = quatre fois plus lent. `phone_hand.py --speed 40` démarre directement à 40 %.

Options : `--hand left`, `--swap-hands`, `--yaw 90` (orientation du téléphone en degrés, au lieu de *Calibrer l'avant*), `--no-depth`, `--hand-scale 1.1` (taille de main fixée), `--relative` (sans zéro : déplacements relatifs avec embrayage au pincement, comme le casque), `--web-host 0.0.0.0` pour ouvrir le tableau de bord depuis une autre machine. `python test_phone.py` vérifie toute la chaîne (messages, position, taille de main, tableau de bord) avec un téléphone simulé.

### Sécurités

- Le premier paquet du Vision Pro fixe la position de référence sans déplacer le bras. Même avec la main immobile, les articulations peuvent ensuite bouger pour orienter la pince autour de sa pointe.
- Sans nouvelles du casque pendant 0,3 s, le bras garde sa position.
- Vitesse des articulations limitée, articulations maintenues dans la course calibrée.
- La **pointe de la pince** reste au-dessus de la table (`--min-z`), y compris pendant la montée, le retour *Départ* et le rangement : ces trajets sont vérifiés avec le modèle avant d'être faits, et refusés s'ils passaient sous la table. Le reste du bras (coude, poignet) n'est pas surveillé : garde la zone dégagée.
- Le pilote Vision Pro confirme un saut de plus de 15 cm avec un second paquet distinct à proximité. Après un *Zéro*, la main doit rester 0,15 s au nouvel endroit avant que le bras y aille, et il y va lentement.
- La pince ne s'éloigne jamais à plus de 37 cm de l'axe de l'épaule : bras tendu à l'horizontale, l'épaule et le coude forcent.
- Au-delà de 70 % du seuil de surcharge d’un servo, le pont ralentit la commande. Le bras et la pince ralentissent indépendamment. En cas de surcharge isolée, le pont maintient la position mesurée et reprend progressivement après 0,2 s de lectures saines. Une surcharge persistante, une récidive pendant la reprise ou un défaut électrique ou thermique déclenche l’arrêt sur défaut.
- Si la liaison USB tombe, le pont réessaie chaque seconde, repart de la position réelle du bras quand elle revient, et s'arrête de lui-même au bout de 30 s.
- Avant d'allumer les moteurs, le pont affiche la pose lue et refuse de démarrer si elle est impossible ; il refuse aussi tant que `--check` n'a pas réussi.
- Un moteur posé un peu au-delà de sa plage calibrée (l'épaule, bras au repos) reste libre jusqu'à ce que le bras se lève : allumé là, il rejoindrait sa limite d'un coup et appuierait la pince sur la table.
- Ces sécurités reposent sur l'alignement : s'il est faux, les hauteurs calculées le sont aussi.

### Si ça ne marche pas

| Symptôme | À vérifier |
|---|---|
| « Aucun paquet reçu » sur le PC | Adresse et port dans l'app ; casque et ordinateur sur le même Wi-Fi ; pare-feu : sous Windows autoriser Python (un partage de connexion compte comme réseau *public*), sous macOS *Autoriser* les connexions entrantes |
| « Hors de la plage calibrée » | Une articulation est en dehors de ce que la calibration a enregistré : le moteur sauterait jusqu'à sa butée. Pose le bras au repos ; si ça persiste, refais la calibration puis `--align` |
| « No reply » dans le casque | Le programme est-il lancé ? Certains Wi-Fi (écoles, hôtels) interdisent aux appareils de se parler : utilise un partage de connexion |
| Défaut « surcharge » | Alimentation trop faible, ou bras bloqué. Coupe puis rallume le 5 V |
| Le bras part de travers | Refais `--align`, puis `--where` et `--check` |
| « Cet alignement n'a pas encore été vérifié » | Lance `--where`, puis `--check` jusqu'à « Vérification réussie » |
| « … enregistré à l'envers » au démarrage | Le sens d'une articulation est faux dans le fichier d'alignement : relance `--align` (le bras posé au repos à l'étape 2) |
| La pince n'est pas à la hauteur attendue | `--where`, bout de la pince posé sur la table : s'il ne lit pas 0 cm (à 1–2 cm près) près de la base comme loin devant, refais la calibration en allant bien de butée à butée, puis `--align` |

### Sans casque : une Intel RealSense (onglet RealSense)

Même tableau de bord que l'iPhone, onglet **RealSense** en haut à gauche (on repasse au téléphone avec l'onglet **Téléphone**). La caméra du milieu (couleur) sert à MediaPipe, les deux caméras des côtés donnent la profondeur : à chaque image, la profondeur lue sous la paume et la base des doigts fixe la distance de la main, au lieu de la déduire de sa taille dans l'image. La ligne *Hauteur* du tableau de bord montre les deux valeurs (avec la profondeur / image seule).

Une fois, dans `so101` :

```
uv venv .venv-stereo --python 3.13
uv pip install --python .venv-stereo\Scripts\python.exe mediapipe pyrealsense2
curl.exe -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Puis la caméra posée à plat, objectifs vers le plafond, branchée en USB (USB 3 conseillé : profondeur 848×480 au lieu de 640×480) :

```
python so101_bridge.py --port COM8          (ou --dry-run) dans un premier terminal
.venv-stereo\Scripts\python.exe phone_hand.py --source realsense
```

Ensuite comme avec l'iPhone : **Calibrer l'avant** (gardé à part pour la RealSense dans `.phone_mount.json`), vérifier la main, puis le **Zéro**. Si la caméra est débranchée, ou branchée après coup, le tableau de bord réessaie tout seul toutes les 2 secondes (le tout premier démarrage charge MediaPipe : jusqu'à une minute).

**Zéro (obligatoire, iPhone ou RealSense)** : au démarrage le tableau de bord est en pause et affiche *Zéro à faire* ; le bouton *Pause* ne libère pas le bras avant. Après **Calibrer l'avant**, mets la main à plat au-dessus de la caméra, paume vers le bas, à hauteur confortable (25–35 cm), et clique **Zéro** : cette main-là devient la pince en pose de départ. Clique ensuite **Pause** : le bras suit. À partir de là tout est copié 1:1 depuis le zéro :

- main 10 cm plus haut, plus loin ou plus à gauche = pince 10 cm plus haut, plus loin ou plus à gauche ;
- doigts inclinés de 20° de plus vers le bas = pince inclinée de 20° de plus ;
- main qui roule de 30° autour de ses doigts = pince qui tourne de 30° sur elle-même.

La direction des doigts vers la gauche ou la droite n'est pas copiée : le bras ne peut pas la suivre, c'est la base qui s'oriente vers la cible. Depuis un zéro pris paume vers le bas, le roulis sert surtout dans un sens : le poignet humain tourne de 90° vers « pouce en haut » et presque pas dans l'autre sens (la pince, elle, peut tourner de 80° de chaque côté).

Le zéro ne bouge plus ensuite, même si la main sort de l'image et revient. Il n'est pas gardé d'un lancement à l'autre (la caméra ou le bras ont pu bouger) et il est effacé quand on recalibre l'avant ; le téléphone et la RealSense ont chacun le leur. **Départ** ramène le bras en pose de départ et met en pause : clique *Pause* pour que la pince rejoigne ta main. Le tableau de bord montre la pince visée (position, inclinaison, roulis), la pince réelle renvoyée par le pont et les angles du poignet.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `VisionApp/RobotLabApp.swift` | Point d'entrée : fenêtre de lancement, choix du jeu, espace immersif |
| `VisionApp/RobotLabModel.swift` | Commande des bras simulés et des jeux |
| `VisionApp/SO101Pilot.swift`, `SO101Calibration.swift`, `SO101Link.swift` | Calibration de la main pilote et envoi des commandes UDP au pont |
| `VisionApp/AppleHandTracking.swift` | Suivi des mains ARKit (position, orientation, pincement filtré) |
| `VisionApp/RobotMath.swift` | Cinématique et calculs de pose des bras |
| `VisionApp/RobotModel.swift` | Chargement et affichage du modèle 3D du robot (`robot/robot.json` + `robot/robot.bin`) |
| `VisionApp/RobotGames.swift` | Règles, scores et déroulement des sept jeux |
| `VisionApp/GameGeometry.swift` | Objets et géométrie des jeux |
| `so101/calibration_studio.py` | Tableau de bord web : calibration articulation par articulation, pilotage en degrés |
| `so101/so101_bridge.py` | Sur le PC : reçoit les mains, calcule les angles et commande le SO-101 |
| `VisionApp/Bottle*.swift`, `VisionApp/Models` | Détection 3D, cibles sélectionnables et repérage du bras |
| `so101/so101_pick.py` | Planification et contrôle de la prise semi-automatique |
| `so101/so101_kinematics.py` | Modèle géométrique du SO-101 (direct et inverse) |
| `so101/fake_vision.py` | Faux casque pour les essais (clavier ou cercle automatique) |
| `so101/test_so101.py` | Tests sans robot ni casque |
| `so101/stereo_hand.py` | Remplace le casque : caméra stéréo + MediaPipe, mêmes paquets que l'app |
| `so101/stereo_calibrate.py` | Calibration de la caméra stéréo avec un damier |
| `so101/test_stereo.py` | Tests du suivi stéréo sur une main simulée |
| `iPhoneApp/` | App iPhone HandCam : caméra + MediaPipe, envoie les points de la main et la vidéo au PC (projet XcodeGen) |
| `so101/phone_hand.py` | Sur le PC : reçoit HandCam, calcule la paume, pilote le pont et sert le tableau de bord |
| `so101/realsense_source.py` | Source RealSense : image couleur + MediaPipe, profondeur stéréo lue sous les 21 points |
| `so101/test_phone.py` | Tests de la version iPhone avec un téléphone simulé |

## Crédits

Le modèle du bras Franka Emika Panda (dossier `robot/`) a été converti depuis [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (Google DeepMind). Il est distribué sous licence Apache-2.0 : voir `robot/LICENSE`.

La géométrie du SO-101 (`so101/so101_kinematics.py` et l'image de la pose en équerre) vient du modèle `so101_new_calib` du dépôt [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (The Robot Studio), sous licence Apache-2.0.
