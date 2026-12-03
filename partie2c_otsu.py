# TP4 - Vision Artificielle - EMSI Casablanca
# Réalisé par : Yassine Abouhassan
# Partie 2.c : Segmentation d'images à l'aide du seuil Otsu
# Prérequis : pip install scikit-image
import numpy as np
from skimage.filters import threshold_otsu
import cv2
from utils import show, fin

# Importing libraries and Images
img = cv2.imread('images/3d-Shapes.png')
show('sample_image', img, 'p2c_1_originale.png')

# Applying Image Thresholding
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
thresh = threshold_otsu(img_gray)
print('Seuil Otsu calculé automatiquement :', thresh)
img_otsu = img_gray < thresh
show('img_gray', img_gray, 'p2c_2_gris.png')
show('img_otsu', (img_otsu * 255).astype(np.uint8), 'p2c_3_otsu.png')

# Segmentation Process
def filter_image(image, mask):
    r = image[:, :, 0] * mask
    g = image[:, :, 1] * mask
    b = image[:, :, 2] * mask
    return np.dstack([r, g, b])

filtered = filter_image(img, img_otsu)
show('sample_img2', filtered, 'p2c_4_resultat.png')
fin()
