"""Affichage + sauvegarde des étapes. SHOW=0 pour exécuter sans fenêtre."""
import os
import cv2

SHOW = os.environ.get('SHOW', '1') == '1'
os.makedirs('results', exist_ok=True)

def show(titre, img, fichier):
    cv2.imwrite(os.path.join('results', fichier), img)
    if SHOW:
        cv2.imshow(titre, img)

def fin():
    if SHOW:
        cv2.waitKey(0)
        cv2.destroyAllWindows()
