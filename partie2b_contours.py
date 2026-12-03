# TP4 - Vision Artificielle - EMSI Casablanca
# Réalisé par : Yassine Abouhassan
# Partie 2.b : Segmentation d'image à l'aide de la détection de contour
import numpy as np
import cv2
from utils import show, fin

# Importing libraries and Images
image = cv2.imread('images/ball.jpg')
img = cv2.resize(image, (512, 512))
show('image originale', img, 'p2b_1_originale.jpg')

# Applying Image Thresholding (seuil = moyenne des niveaux de gris)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, np.mean(gray), 255, cv2.THRESH_BINARY_INV)
show('Image Thresholding', thresh, 'p2b_2_seuil.jpg')

# Detecting Edges (Canny + dilatation)
edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)
show('image edges', edges, 'p2b_3_bords.jpg')

# Detecting Contours To Create Mask (plus grand contour)
cnt = sorted(cv2.findContours(edges, cv2.RETR_LIST,
                              cv2.CHAIN_APPROX_SIMPLE)[-2], key=cv2.contourArea)[-1]
mask = np.zeros((512, 512), np.uint8)
masked = cv2.drawContours(mask, [cnt], -1, 255, -1)
show('mask image', masked, 'p2b_4_masque.jpg')

# Segmenting the Regions (ET bit à bit)
dst = cv2.bitwise_and(img, img, mask=mask)
show('Result image', dst, 'p2b_5_resultat.jpg')
fin()
