'''
Created on 04.10.2016

@author: Daniel Stromer
@modified by Charly, Christian, Max (23.12.2020)
'''

import numpy as np
import matplotlib.pyplot as plt


# do not import more modules!
# ines fängt an


def polarToKart(shape, r, theta):
    '''
    convert polar coordinates with origin in image center to kartesian
    :param shape: shape of the image
    :param r: radius from image center
    :param theta: angle
    :return: y, x
    '''

    h = shape[0]
    w = shape[1]
    cy, cx = h // 2, w // 2

    x = cx + r * np.cos(theta)
    y = cy + r * np.sin(theta)

    y, x = int(y), int(x)

    return y, x


def calculateMagnitudeSpectrum(img) -> np.ndarray:
    '''
    use the fft to generate a magnitude spectrum and shift it to the image center.
    Hint: This can be done with numpy :)
    Return Magnitude in Decibel
    :param img:
    :return:
    '''
    fft = np.fft.fft2(img)
    fft_shifted = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shifted)
    magnitude[magnitude < 0.0001] = 0.0001
    magnitude_db = 20 * np.log10(magnitude)
    return magnitude_db


def extractRingFeatures(magnitude_spectrum, k, sampling_steps) -> np.ndarray:
    '''
    Follow the approach to extract ring features
    :param magnitude_spectrum:
    :param k: number of rings to extract = #features
    :param sampling_steps: times to sample one ring --> theta/sampling rate
    :return: feature vector of k features
    '''
    features = []

    # Loop über ring index
    for k_i in range(k):
        samples = []

        # Ringe von Ring k bis Ring k+1 mit k Sub-Ringen
        radii = np.linspace(k * k_i, k * (k_i + 1), k + 1)

        thetas = np.linspace(0, np.pi, sampling_steps)
        for theta in thetas:
            for rad_part_ring in radii:
                y, x = polarToKart(magnitude_spectrum.shape, rad_part_ring, theta)
                # Clipping to prevent leaving the image
                if x < 0:
                    x = 0
                elif x >= magnitude_spectrum.shape[1]:
                    x = magnitude_spectrum.shape[1] - 1
                if y < 0:
                    y = 0
                elif y >= magnitude_spectrum.shape[0]:
                    y = magnitude_spectrum.shape[0] - 1

                samples.append(magnitude_spectrum[y, x])
        ring_energy = np.sum(samples)
        features.append(ring_energy)

    return np.array(features)


def extractFanFeatures(magnitude_spectrum, k, sampling_steps) -> np.ndarray:
    """
    Follow the approach to extract Fan features
    Assume all rays have same length regardless of angle.
    Their length should be set by the smallest feasible ray.
    :param magnitude_spectrum:
    :param k: number of fans-like features to extract
    :param sampling_steps: number of rays to sample from in one fan-like area --> theta/sampling rate
    :return: feature vector of length k
    """
    fan_features = []
    max_length = min(magnitude_spectrum.shape) / 2

    # Loop über jeden fan (feature theta)
    for k_i in range(k):
        samples = []
        # alle radii vom center bis Bildrand
        radii = np.linspace(0, max_length / 2 - 2, int(max_length / 2) - 1)

        # alle sub-fans (sub-lines) zwischen main-fan k und k+1
        thetas = np.linspace(k_i * np.pi / k, (k_i + 1) * np.pi / k, sampling_steps, endpoint=False)

        for theta in thetas:
            for rad_part_fan in radii:
                y, x = polarToKart(magnitude_spectrum.shape, rad_part_fan, theta)
                # Clipping to prevent leaving the image
                if x < 0:
                    x = 0
                elif x >= magnitude_spectrum.shape[1]:
                    x = magnitude_spectrum.shape[1] - 1
                if y < 0:
                    y = 0
                elif y >= magnitude_spectrum.shape[0]:
                    y = magnitude_spectrum.shape[0] - 1
                samples.append(magnitude_spectrum[y, x])
        fan_energy = np.sum(samples)
        fan_features.append(fan_energy)

    return np.array(fan_features)


def calcuateFourierParameters(img, k, sampling_steps) -> (np.ndarray, np.ndarray):
    '''
    Extract Features in Fourier space following the paper.
    :param img: input image
    :param k: number of features to extract from each method
    :param sampling_steps: number of samples to accumulate for each feature
    :return: R, T feature vectors of length k
    '''

    magnitude_spectrum = calculateMagnitudeSpectrum(img)
    R = extractRingFeatures(magnitude_spectrum, k, sampling_steps)
    T = extractFanFeatures(magnitude_spectrum, k, sampling_steps)

    return R, T
