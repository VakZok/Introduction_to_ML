'''
Created on 04.10.2016

@author: Daniel Stromer
@modified by Charly, Christian, Max (23.12.2020)
'''
import numpy as np
import matplotlib.pyplot as plt
# do not import more modules!
# ich fange an


def calculate_R_Distance(Rx, Ry): # Summe von Ring Features vergleichen
    '''
    calculate similarities of Ring features
    :param Rx: Ring features of Person X
    :param Ry: Ring features of Person Y
    :return: Similiarity index of the two feature vectors
    '''
    sum_diff_xy = 0
    for i in range(len(Rx)):
        sum_diff_xy += abs(Rx[i]-Ry[i])
    dr_xy = sum_diff_xy / len(Rx)

    return dr_xy


def calculate_Theta_Distance(Thetax, Thetay): # wieder Summenvergleich
    '''
    calculate similarities of Fan features
    :param Thetax: Fan features of Person X
    :param Thetay: Fan features of Person Y
    :return: Similiarity index of the two feature vectors
    '''
    theta_x = Thetax.astype("float")
    theta_y = Thetay.astype("float")
    lxx = 0
    lxy = 0
    lyy = 0

    tx_mean = np.mean(theta_x)
    ty_mean = np.mean(theta_y)

    for i in range(len(theta_x)):

        lxx += (theta_x[i] - tx_mean)**2
        lyy += (theta_y[i] - ty_mean) ** 2
        lxy += (theta_x[i] - tx_mean) * (theta_y[i] - ty_mean)


    if lxx == 0 or lyy == 0:
        return -1
    else:
        d_theta_xy = (1 - ((lxy*lxy)/(lxx*lyy))) * 100
    return d_theta_xy


# Mean Squared Error (MSE) as additional comparison
def mseDistance(imgA, imgB):
    """
    Computes the mean squared difference between two equally sized images.
    param imgA: First image.
    param imgB: Second image.
    return: Mean squared error between the two images.
    Hint: 0 means identical, higher values indicate more differences.
    """
    if imgA.shape != imgB.shape:
        raise ValueError("Input images must have the same dimensions.")

    dist_mse = np.mean((imgA.astype("float") - imgB.astype("float")) ** 2)
    return dist_mse