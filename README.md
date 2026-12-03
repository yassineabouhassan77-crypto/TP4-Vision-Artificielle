# TP N°4 : Extraction des Primitives — Vision Artificielle

**Réalisé par :** Yassine Abouhassan — EMSI Casablanca, filière Data & IA

## Structure
| Fichier | Contenu |
|---|---|
| `generer_images.py` | Génère les images d'entrée dans `images/` |
| `partie1_detection_contours.py` | Niveaux de gris → seuil binaire → `findContours` → `drawContours` → `imwrite` |
| `partie2a_kmeans.py` | Segmentation par K-Means (K = 2, 3, 4, 6, 8) |
| `partie2b_contours.py` | Segmentation par détection de contour (seuil moyen, Canny, dilatation, masque) |
| `partie2c_otsu.py` | Segmentation par seuil d'Otsu (scikit-image) |
| `partie2d_masquage_couleurs.py` | Segmentation par masquage des couleurs (`inRange`) |
| `utils.py` | Affichage (`imshow`) + sauvegarde de chaque étape dans `results/` |

## Exécution
```bash
pip install -r requirements.txt
python generer_images.py
python partie1_detection_contours.py      # SHOW=0 pour exécuter sans fenêtres
```

## 1. Détection de contours
| Originale | Niveaux de gris | Seuil binaire (150) | Contours |
|---|---|---|---|
| ![](results/p1_1_originale.jpg) | ![](results/p1_2_gris.jpg) | ![](results/p1_3_binaire.jpg) | ![](results/p1_4_contours.jpg) |

- La conversion en niveaux de gris donne une image à **un seul canal**, nécessaire au seuillage.
- Le seuil binaire (pixels > 150 → 255, sinon 0) rend les objets blancs ; les pixels noirs sont considérés comme fond.
- `findContours(RETR_TREE, CHAIN_APPROX_NONE)` a trouvé **1057 contours** (beaucoup de petits contours dus à la texture du bois et aux reflets).
- `drawContours` les superpose en vert sur l'image couleur, sauvegardée dans `image_resultat.jpg`.
- **Pourquoi pas un canal R, G ou B seul ?** Un canal couleur ne sépare pas objet et fond aussi nettement qu'une image binaire : l'algorithme cherche des pixels de même intensité le long des bords, ce que l'image seuillée fournit directement.

## 2. Segmentation d'image
### a) K-Means
L'image (512, 512, 3) est remodelée en (262144, 3) puis convertie en `float32`. Critères : `EPS + MAX_ITER` (10 itérations, ε = 1.0), 10 essais, initialisation `KMEANS_PP_CENTERS`. Chaque pixel prend la couleur du centre de son cluster.

| K=2 | K=3 | K=4 | K=6 | K=8 |
|---|---|---|---|---|
| ![](results/p2a_K2.png) | ![](results/p2a_K3.png) | ![](results/p2a_K4.png) | ![](results/p2a_K6.png) | ![](results/p2a_K8.png) |

| K | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| Compacité (×10⁶) | 1510 | 733 | 525 | 289 | 206 |

Plus K augmente, plus la segmentation est fine et la compacité (somme des distances au centre) diminue. K = 2 sépare seulement zones claires/sombres ; à partir de K = 6 l'image est presque reconnaissable.

### b) Détection de contour
| Originale 512×512 | Seuil (moyenne) inversé | Canny + dilatation | Masque | Résultat (ET bit à bit) |
|---|---|---|---|---|
| ![](results/p2b_1_originale.jpg) | ![](results/p2b_2_seuil.jpg) | ![](results/p2b_3_bords.jpg) | ![](results/p2b_4_masque.jpg) | ![](results/p2b_5_resultat.jpg) |

Le plus grand contour (tri par `contourArea`) est rempli pour former le masque. Le ballon est bien isolé ; l'ombre, collée au ballon, est incluse dans le même contour — limite de la méthode quand l'objet touche une zone sombre.

### c) Seuil d'Otsu
| Originale | Niveaux de gris | Masque Otsu (gris < seuil) | Résultat `filter_image` |
|---|---|---|---|
| ![](results/p2c_1_originale.png) | ![](results/p2c_2_gris.png) | ![](results/p2c_3_otsu.png) | ![](results/p2c_4_resultat.png) |

Le seuil est calculé automatiquement : **135**. Le masque booléen multiplie chaque canal, puis `np.dstack` recompose l'image. La pyramide jaune, plus claire que le seuil, est perdue : Otsu ne garde que les objets plus sombres que le seuil global.

### d) Masquage des couleurs
| Originale | Convertie en RGB (affichée par OpenCV) | Masque `inRange` [0,0,0]→[215,51,51] | Résultat |
|---|---|---|---|
| ![](results/p2d_1_originale.png) | ![](results/p2d_2_rgb.png) | ![](results/p2d_3_masque.png) | ![](results/p2d_4_resultat.png) |

La plage RGB choisie isole les objets **rouges** (sphère et cylindre). Le cube/la pyramide/la sphère bleue sont rejetés. (L'image RGB paraît avec rouge et bleu inversés car `imshow` attend du BGR.) Méthode simple mais qui demande de connaître les couleurs de l'image : peu adaptée aux images multicolores complexes.

## Conclusion
| Méthode | Atout | Limite |
|---|---|---|
| K-Means | Non supervisée, réglable par K | Ne tient pas compte de la position des pixels |
| Contours | Isole un objet précis | Sensible aux ombres / objets qui se touchent |
| Otsu | Seuil automatique | Un seul seuil global (objets clairs perdus) |
| Couleur | Très simple et rapide | Plage de couleurs à fixer à la main |
