# TP4 - Vision Artificielle - EMSI Casablanca
# Réalisé par : Yassine Abouhassan
# Partie 2.d : Segmentation d'image à l'aide du masquage des couleurs
import numpy as np
import cv2
from utils import show, fin

# Importing libraries and Images
sample_image = cv2.imread('images/3d-Shapes.png')
show('sample_image', sample_image, 'p2d_1_originale.png')

# switch from BGR color space to RGB color space
img = cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB)
show('image_RGB', img, 'p2d_2_rgb.png')

# Create Mask by Detecting Color (plage RGB des objets rouges)
low = np.array([0, 0, 0])
high = np.array([215, 51, 51])
mask = cv2.inRange(img, low, high)
show('mask', mask, 'p2d_3_masque.png')

# Apply the Mask
result = cv2.bitwise_and(sample_image, sample_image, mask=mask)
show('Image resultat', result, 'p2d_4_resultat.png')
fin()
