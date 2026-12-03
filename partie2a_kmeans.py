# TP4 - Vision Artificielle - EMSI Casablanca
# Réalisé par : Yassine Abouhassan
# Partie 2.a : Segmentation d'images à l'aide de K-Means
import numpy as np
import cv2
from utils import show, fin

img = cv2.imread('images/imagee01.png')
show('image originale', img, 'p2a_0_originale.png')

# Preprocessing the Image : (H, W, 3) -> (H*W, 3) en float32
twoDimage = img.reshape((-1, 3))
twoDimage = np.float32(twoDimage)

# Defining Parameters
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
attempts = 10

# Applying K-Means for Image Segmentation, pour différentes valeurs de K
for K in [2, 3, 4, 6, 8]:
    ret, label, center = cv2.kmeans(twoDimage, K, None, criteria, attempts,
                                    cv2.KMEANS_PP_CENTERS)
    center = np.uint8(center)
    res = center[label.flatten()]
    result_image = res.reshape((img.shape))
    print(f'K={K} : compacité = {ret:.0f}')
    show(f'Image resultat K={K}', result_image, f'p2a_K{K}.png')
fin()
