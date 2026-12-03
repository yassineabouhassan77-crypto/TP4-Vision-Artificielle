# TP4 - Vision Artificielle - EMSI Casablanca
# Réalisé par : Yassine Abouhassan
# Partie 1 : Détection de contours
import cv2
from utils import show, fin

# read the image
image = cv2.imread('images/image_1.jpg')
show('image originale', image, 'p1_1_originale.jpg')

# convert the image to grayscale format
img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
show('image en niveaux de gris', img_gray, 'p1_2_gris.jpg')

# apply binary thresholding
ret, thresh = cv2.threshold(img_gray, 150, 255, cv2.THRESH_BINARY)
show('Binary image', thresh, 'p1_3_binaire.jpg')

# detect the contours on the binary image using cv2.CHAIN_APPROX_NONE
contours, hierarchy = cv2.findContours(image=thresh, mode=cv2.RETR_TREE,
                                       method=cv2.CHAIN_APPROX_NONE)
print('Nombre de contours détectés :', len(contours))

# draw contours on the original image
image_copy = image.copy()
cv2.drawContours(image=image_copy, contours=contours, contourIdx=-1,
                 color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
show('Resultat', image_copy, 'p1_4_contours.jpg')

# save the result
cv2.imwrite('image_resultat.jpg', image_copy)
fin()
