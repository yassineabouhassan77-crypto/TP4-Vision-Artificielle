"""Génère les images d'exemple du TP4 (Yassine Abouhassan).
image_1.jpg  : photo réelle (scikit-image, chelsea)
imagee01.png : photo réelle (scikit-image, astronaut) pour K-Means
ball.jpg     : ballon sur fond texturé (synthétique)
3d-Shapes.png: formes 3D ombrées de couleurs différentes (synthétique)
"""
import cv2
import numpy as np
from skimage import data

cv2.imwrite('images/image_1.jpg', cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR))
cv2.imwrite('images/imagee01.png', cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR))

# ball.jpg : ballon ombré sur fond clair bruité
h, w = 600, 800
rng = np.random.default_rng(0)
bg = np.full((h, w, 3), (215, 225, 230), np.float32) + rng.normal(0, 6, (h, w, 3))
yy, xx = np.mgrid[0:h, 0:w]
cx, cy, r = 400, 300, 170
d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
inside = d < r
light = np.clip(1.1 - np.sqrt((xx - cx + 60) ** 2 + (yy - cy + 60) ** 2) / (1.6 * r), 0.25, 1.0)
ball = np.dstack([40 * light, 90 * light, 230 * light])  # orange (BGR)
bg[inside] = ball[inside]
cv2.ellipse(bg, (cx + 20, cy + r + 15), (150, 18), 0, 0, 360, (150, 160, 165), -1)
cv2.imwrite('images/ball.jpg', np.clip(bg, 0, 255).astype(np.uint8))

# 3d-Shapes.png : formes ombrées (rouge, vert, bleu, jaune) sur fond blanc
img = np.full((500, 800, 3), 255, np.uint8)
def shaded_circle(img, c, r, color):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    d = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2)
    m = d < r
    k = np.clip(1 - np.sqrt((xx - c[0] + r / 3) ** 2 + (yy - c[1] + r / 3) ** 2) / (2 * r), 0.35, 1)
    for i in range(3):
        ch = img[:, :, i].astype(np.float32)
        ch[m] = (color[i] * k)[m]
        img[:, :, i] = ch.astype(np.uint8)
shaded_circle(img, (150, 150), 95, (40, 40, 210))      # sphère rouge (BGR)
shaded_circle(img, (620, 360), 90, (200, 80, 30))      # sphère bleue
# cube vert
cv2.fillPoly(img, [np.array([[330, 120], [470, 120], [470, 260], [330, 260]])], (40, 170, 40))
cv2.fillPoly(img, [np.array([[330, 120], [380, 70], [520, 70], [470, 120]])], (90, 220, 90))
cv2.fillPoly(img, [np.array([[470, 120], [520, 70], [520, 210], [470, 260]])], (20, 110, 20))
# pyramide jaune
cv2.fillPoly(img, [np.array([[120, 440], [230, 260], [260, 440]])], (40, 200, 230))
cv2.fillPoly(img, [np.array([[230, 260], [260, 440], [330, 400]])], (20, 140, 170))
# cylindre rouge foncé
cv2.rectangle(img, (640, 60), (740, 220), (30, 30, 170), -1)
cv2.ellipse(img, (690, 60), (50, 18), 0, 0, 360, (70, 70, 220), -1)
cv2.ellipse(img, (690, 220), (50, 18), 0, 0, 180, (30, 30, 170), -1)
cv2.imwrite('images/3d-Shapes.png', img)
print('Images générées dans images/')
