'''
Created on 05.10.2016
Modified on 23.12.2020

@author: Daniel
@modified by Charly, Christian, Max (23.12.2020)
'''

import numpy as np
import cv2
import matplotlib.pyplot as plt
from numpy.ma.core import zeros, zeros_like, arctan2
from scipy.signal import convolve


# do not import more modules!
# ich fange an


def drawCircle(img, x, y):
    '''
    Draw a circle at circle of radius 5px at (x, y) stroke 2 px
    This helps you to visually check your methods.
    :param img: a 2d nd-array
    :param y:
    :param x:
    :return: img with circle at desired position
    '''
    cv2.circle(img, (x, y), 5, 255, 2)
    return img


def binarizeAndSmooth(img) -> np.ndarray:
    '''
    First Binarize using threshold of 115, then smooth with gauss kernel (5, 5)
    :param img: greyscale image in range [0, 255]
    :return: preprocessed image
    '''
    preprocessed_img = np.zeros_like(img)
    preprocessed_img[img > 115] = 255
    preprocessed_img = cv2.GaussianBlur(preprocessed_img, (5, 5), 0)

    return preprocessed_img


def drawLargestContour(img) -> np.ndarray:
    '''
    find the largest contour and return a new image showing this contour drawn with cv2 (stroke 2)
    :param img: preprocessed image (mostly b&w)
    :return: contour image
    '''
    contour_img = np.zeros_like(img)
    #cv2.RETR_EXTERNAL = äußere Conturen, cv2.CHAIN_APPROX_SIMPLE = nur Eckpunkte speicher
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # fläche innerhalb der kontur => key = cv2.contourArea -> handfläche
    largest_contour = max(contours, key=cv2.contourArea)

    # hier wird dann die Hand-Contour gezeichnet
    cv2.drawContours(contour_img, [largest_contour], -1, 255, 2)
    return contour_img


def getFingerContourIntersections(contour_img, x) -> np.ndarray:
    '''
    Run along a column at position x, and return the 6 intersecting y-values with the finger contours.
    (For help check Palmprint_Algnment_Helper.pdf section 2b)
    :param contour_img:
    :param x: position of the image column to run along
    :return: y-values in np.ndarray in shape (6,)
    '''
    y_values = np.zeros(6, dtype=int)
    count = 0 # schnittpunkt counter
    for i in range(contour_img.shape[0]):
        if contour_img[i, x] == 255:
            if count == 0: # den ersten contour schnittpunkt nehmen wir
                if i>4:  # aber nur wenn wir 4 pixel vom rand entfernt sind (y nach unten)
                    y_values[count] = i # schnittpunkt speichern
                    count +=1
            elif count < 6: # solange wir keine 6 hits haben
                if((i-y_values[count-1])> 4): # 4 pixel platz. damit nicht zwei schnittpunkte bei selber contour gefunden werden
                    y_values[count] = i
                    count+=1
            else:
                #raise ValueError("Über 6 Schnittpunkte gefunden, erwartet werden 6")
                break
    if count < 6:
        raise ValueError(f"Nur {count} Schnittpunkte gefunden, erwartet werden 6.")

    return y_values




def findKPoints(img, y1, x1, y2, x2) -> tuple:
    '''
    given two points and the contour image, find the intersection point k
    :param img: binarized contour image (255 == contour)
    :param y1: y-coordinate of point
    :param x1: x-coordinate of point
    :param y2: y-coordinate of point
    :param x2: x-coordinate of point
    :return: intersection point k as a tuple (ky, kx)
    '''

    extend_length = 10

    # Differenz zwischen den zwei Punkten, um linie Zeichnen zu können
    dx = x2 - x1
    dy = y2 - y1

    # Den rechten punkt müssen wir weiter "schieben" um die linie zwischen den beiden punkten zeichnen zu können
    x_ext = int(x2 + dx * extend_length)
    y_ext = int(y2 + dy * extend_length)

    # falls wir mit dem verschieben außerhalb des bildes landen -> verschiebung stückweise rückg#ängig machen
    while (x_ext < 0 or y_ext < 0 or x_ext > img.shape[1] or y_ext > img.shape[0]):
        extend_length -= 2
        x_ext = int(x2 + dx * extend_length)
        y_ext = int(y2 + dy * extend_length)

    # linie zwischen den zwei punkten zeichnen
    line_img = np.zeros_like(img)
    cv2.line(line_img, (x1, y1), (x_ext, y_ext), 255, 1)

    ### ToDo: comment out one depending on purpose (tests vs visual verification)
    ys, xs = np.where(line_img == 255) # for visual verification
    # xs, ys = np.where(line_img == 255) # for tests

    # linie in originales bild einzeichnen
    #line_contour_img = img.copy()
    #cv2.line(line_contour_img, (x1, y1), (x_ext, y_ext), 255, 1)
    #cv2.imshow("line_contour_img", line_contour_img)

    # koordinaten von schnittpunkt und kontour ausgeben
    for y, x in zip(ys, xs):
        if img[y, x] == 255:
            return (y, x)

    #cv2.imshow("img with line_missed", img)

    return (1,1)


def getCoordinateTransform(k1, k2, k3) -> np.ndarray:
    '''
    Get a transform matrix to map points from old to new coordinate system defined by k1-3
    Hint: Use cv2 for this.
    :param k1: point in (y, x) order
    :param k2: point in (y, x) order
    :param k3: point in (y, x) order
    :return: 2x3 matrix rotation around origin by angle
    '''
    k1_xy = np.array([k1[1], k1[0]])
    k2_xy = np.array([k2[1], k2[0]])
    k3_xy = np.array([k3[1], k3[0]])

    y_axis_vec = k3_xy - k1_xy # vektor zwischen k1 und k3

    # Lotpunkt (Schnittpunkt) von der orthogonalen von k2 und y berechnen
    point_vec = k2_xy - k1_xy

    t = np.dot(point_vec, y_axis_vec) / np.dot(y_axis_vec, y_axis_vec)  # Formel für t

    lot_foot = k1_xy + t * y_axis_vec
    lot_foot_yx = np.array([lot_foot[1],lot_foot[0]])

    x_axis_vec = lot_foot - k2_xy # vektor zwischen lotpunkt und k2

    angle = np.arctan2(x_axis_vec[1], x_axis_vec[0])



    return cv2.getRotationMatrix2D(lot_foot_yx, np.degrees(angle), 1)



def palmPrintAlignment(img):
    '''
    Transform a given image like in the paper using the helper functions above when possible
    :param img: greyscale image
    :return: transformed image
    '''

    # TODO threshold and blur
    bin_img = binarizeAndSmooth(img)

    # TODO find and draw largest contour in image
    contoure_img = drawLargestContour(bin_img)

    # TODO choose two suitable columns and find 6 intersections with the finger's contour
    x1 = 10
    x2 = 20
    y_intersections_1 = getFingerContourIntersections(contoure_img, x1)
    y_intersections_2 = getFingerContourIntersections(contoure_img, x2)

    #y_intersection_img = contoure_img.copy()
    #for y1 in y_intersections_1:
    #    drawCircle(y_intersection_img, x1, y1)
    #for y2 in y_intersections_2:
    #    drawCircle(y_intersection_img, x2, y2)
    #cv2.imshow("y_intersection_img", y_intersection_img)

    # TODO compute middle points from these contour intersection
    y1_1 = (y_intersections_1[0] + y_intersections_1[1]) // 2
    y2_1 = (y_intersections_1[2] + y_intersections_1[3]) // 2
    y3_1 = (y_intersections_1[4] + y_intersections_1[5]) // 2

    y1_2 = (y_intersections_2[0] + y_intersections_2[1]) // 2
    y2_2 = (y_intersections_2[2] + y_intersections_2[3]) // 2
    y3_2 = (y_intersections_2[4] + y_intersections_2[5]) // 2

    #y_intersection_middle_img = contoure_img.copy()
    #for y1 in [y1_1,y2_1,y3_1]:
    #    drawCircle(y_intersection_middle_img, x1, y1)
    #for y2 in [y1_2,y2_2,y3_2]:
    #    drawCircle(y_intersection_middle_img, x2, y2)
    #cv2.imshow("y_intersection_middle_img", y_intersection_middle_img)

    # TODO extrapolate line to find k1-3
    k1 = findKPoints(contoure_img, y1_1, x1, y1_2, x2)
    k2 = findKPoints(contoure_img, y2_1, x1, y2_2, x2)
    k3 = findKPoints(contoure_img, y3_1, x1, y3_2, x2)

    """
    draw_img = contoure_img.copy()

    for k in [k1, k2, k3]:
        drawCircle(draw_img,k[1], k[0]) #x, y aber in k: y, x

    cv2.imshow("draw_img with k-points",draw_img)
    """

    # TODO calculate Rotation matrix from coordinate system spanned by k1-3
    rot_matrix = getCoordinateTransform(k1, k2, k3)

    # TODO rotate the image around new origin
    rotated_img = cv2.warpAffine(img, rot_matrix, (contoure_img.shape[1], contoure_img.shape[0]))
    #cv2.imshow("rotated_img", rotated_img)

    return rotated_img
