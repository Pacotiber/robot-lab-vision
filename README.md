# Robot Lab — Apple Vision Pro

Deux bras robotiques Franka Panda pilotés par tes mains dans l'Apple Vision Pro. Déplace les mains pour guider les pinces, tourne les poignets pour les orienter, et rapproche le pouce de l'index pour saisir les objets. Tout tourne dans le casque, même hors ligne.

L'app s'ouvre sur une fenêtre de lancement où tu choisis un jeu. Ouvre ensuite l'« atelier », un espace immersif en mode mixte, où les deux bras apparaissent devant toi.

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

## Organisation du code

| Fichier | Rôle |
|---|---|
| `VisionApp/RobotLabApp.swift` | Point d'entrée : fenêtre de lancement, choix du jeu, espace immersif |
| `VisionApp/RobotLabModel.swift` | État de l'app, commande manuelle des bras |
| `VisionApp/AppleHandTracking.swift` | Suivi des mains ARKit (position, orientation, pincement filtré) |
| `VisionApp/RobotMath.swift` | Cinématique et calculs de pose des bras |
| `VisionApp/RobotModel.swift` | Chargement et affichage du modèle 3D du robot (`robot/robot.json` + `robot/robot.bin`) |
| `VisionApp/RobotGames.swift` | Règles, scores et déroulement des sept jeux |
| `VisionApp/GameGeometry.swift` | Objets et géométrie des jeux |

## Crédits

Le modèle du bras Franka Emika Panda (dossier `robot/`) a été converti depuis [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (Google DeepMind). Il est distribué sous licence Apache-2.0 : voir `robot/LICENSE`.
