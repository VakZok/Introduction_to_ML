import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy.ndimage import convolve

from convo import make_kernel


#
# NO MORE MODULES ALLOWED
#


def gaussFilter(img_in, ksize, sigma):
    """
    filter the image with a gauss kernel
    :param img_in: 2D greyscale image (np.ndarray)
    :param ksize: kernel size (int)
    :param sigma: sigma (float)
    :return: (kernel, filtered) kernel and gaussian filtered image (both np.ndarray)
    """
    # TODO
    kernel = make_kernel(ksize, sigma)
    filtered = scipy.ndimage.convolve(img_in, kernel)
    filtered = filtered.astype(np.int64)

    return kernel, filtered


def sobel(img_in):
    """
    applies the sobel filters to the input image
    Watch out! scipy.ndimage.convolve flips the kernel...

    :param img_in: input image (np.ndarray)
    :return: gx, gy - sobel filtered images in x- and y-direction (np.ndarray, np.ndarray)
    """
    # TODO
    sobel_x = np.array([ # Liefert die Ableitung in x-Richtung → hebt vertikale Kanten hervor
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.int64)

    gx = scipy.ndimage.convolve(img_in, sobel_x).astype(np.int64) # gradient in x Richtung

    #sobel_y = np.array([
    #    [-1, -2, -1],
    #    [0, 0, 0],
    #    [1, 2, 1]
    #], dtype=np.int64)

    sobel_y = np.array([ # Liefert die Ableitung in y-Richtung → hebt horizontale Kanten hervor
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1]
    ], dtype=np.int64)

    gy = scipy.ndimage.convolve(img_in, sobel_y).astype(np.int64) # gradient in y Richtung

    return gx, gy


def gradientAndDirection(gx, gy):
    """
    calculates the gradient magnitude and direction images
    :param gx: sobel filtered image in x direction (np.ndarray)
    :param gy: sobel filtered image in x direction (np.ndarray)
    :return: g, theta (np.ndarray, np.ndarray)
    """
    # TODO
    g = np.sqrt(gx ** 2 + gy ** 2).astype(np.int64) # gradient magnitude
    theta = np.arctan2(gy, gx)  # gradient direction
    return g, theta

def convertAngle(angle) -> int:
    """
    compute nearest matching angle
    :param angle: in radians
    :return: nearest match of {0, 45, 90, 135}
    """
    # TODO
    angle_deg = angle*180/np.pi # conversion from radians to degree
    angle_deg = angle_deg % 180 # filter out negative angles
    poss_matches = np.array([0,45,90,135,180], dtype = int)
    match_angle = 0
    angle_diff = 180

    # wir iterieren durch alle values im array und haben am ende den, bei dem die differenz am kleinsten ist
    for candidate in poss_matches:
        angle_diff_temp = abs(angle_deg - candidate)

        if angle_diff_temp <= angle_diff:
            angle_diff = angle_diff_temp
            match_angle = candidate

    if match_angle == 180:
        match_angle = 0

    return int(match_angle)


def maxSuppress(g, theta):
    """
    calculate maximum suppression
    :param g:  (np.ndarray)
    :param theta: 2d image (np.ndarray)
    :return: max_sup (np.ndarray)
    """

    # TODO Hint: For 2.3.1 and 2 use the helper method above

    # param_orient[i] = [dx_vorher, dy_vorher, dx_nachher, dy_nachher]
    # 0: vertikal – oben (0,-1), unten (0,+1)
    # 1: diagonal NE–SW – rechts/oben (1,-1), links/unten (-1,+1)
    # 2: horizontal – links (-1,0), rechts (+1,0)
    # 3: diagonal NW–SE – links/oben (-1,-1), rechts/unten (+1,+1)

    # before_x:param1, before_y: param2, after_x: param3, after_y: param4
    param_orient = np.array([[0, -1, 0, +1], [1, -1, -1, 1],[-1, 0, 1, 0], [-1, -1, 1, 1]])
    max_sup = np.zeros_like(g)
    for i in range(1, theta.shape[0]-1): # ränder aussparen
        for j in range(1, theta.shape[1]-1):
            orientation = convertAngle(theta[i,j]) // 45 #orientation: 0,1,2,3
            params = param_orient[orientation]  # die pixel orthogonal zur achse (also richtung des gradienten),
                                                # die wir betrachten, um festzustellen, ob hier ein lokales maximum ist
            if g[i+params[0], j+params[1]]<= g[i,j] and g[i+params[2], j+params[3]]<= g[i,j]:   # betrachtete gradientenwerte um pixel herum müssen
                                                                                                # kleiner sein als wert am lokalen maximum selbst
                max_sup[i,j] = g[i,j]

    return max_sup # edges


def hysteris(max_sup, t_low, t_high):
    """
    calculate hysteris thresholding.
    Attention! This is a simplified version of the lectures hysteresis.
    Please refer to the definition in the instruction

    :param max_sup: 2d image (np.ndarray)
    :param t_low: (int)
    :param t_high: (int)
    :return: hysteris thresholded image (np.ndarray)
    """
    # TODO
    thresimg = np.zeros_like(max_sup)
    thresimg[max_sup <= t_low] = 0  # maxima die eigentlich keine edges sind
    thresimg[(max_sup > t_low) & (max_sup <= t_high)] = 1   # edge, aber nur wenn angrenzend an eine 2 (letzte if)
    thresimg[max_sup > t_high] = 2  # maxima die edges sind

    hyst_img = np.zeros_like(max_sup)

    # iterieren durch jeden pixel
    for i in range(thresimg.shape[0]): # Höhe / Zeile / y
        for j in range(thresimg.shape[1]): # Breite / Spalte / x
            if thresimg[i,j] == 2: #falls pixel > t_high
                # alle 9 pixel im umkreis durchgehen
                for x in range (i-1, i+2):
                    for y in range (j-1, j+2):
                        if x == i and y == j: # mittelpixel (die 2) auf 255 setzen weil safer max aka grenze
                            hyst_img[x,y] = 255
                        elif x >= 0 and x <thresimg.shape[0] and  y >= 0 and y<thresimg.shape[1]: #randpixel ausschließen
                            if thresimg[x, y] == 1: # wenn die pixel angrnezend an der 2 ne 1 ist soll sie auch ne kante sein
                                hyst_img[x, y] = 255

    return hyst_img


def canny(img):
    # gaussian
    kernel, gauss = gaussFilter(img, 5, 2)

    # sobel
    gx, gy = sobel(gauss)

    # plotting
    plt.subplot(1, 2, 1)
    plt.imshow(gx, 'gray')
    plt.title('gx')
    plt.colorbar()
    plt.subplot(1, 2, 2)
    plt.imshow(gy, 'gray')
    plt.title('gy')
    plt.colorbar()
    plt.show()

    # gradient directions
    g, theta = gradientAndDirection(gx, gy)

    # plotting
    plt.subplot(1, 2, 1)
    plt.imshow(g, 'gray')
    plt.title('gradient magnitude')
    plt.colorbar()
    plt.subplot(1, 2, 2)
    plt.imshow(theta)
    plt.title('theta')
    plt.colorbar()
    plt.show()

    # maximum suppression
    maxS_img = maxSuppress(g, theta)

    # plotting
    plt.imshow(maxS_img, 'gray')
    plt.show()

    result = hysteris(maxS_img, 50, 75)

    return result
