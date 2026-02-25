from PIL import Image
import numpy as np
from matplotlib import pyplot as plt


def make_kernel(ksize, sigma):
    if ksize % 2 == 0:
        raise ValueError("Kernel-Größe muss ungerade sein (z.B. 3, 5, 7).") # weil wir ne mitte brauchen

    kernel = np.zeros((ksize, ksize), dtype=np.float32) # symmetrisch
    center = ksize // 2 # abgerundete ganzzahldivision. bspw, 3 -> 3/2 sind 1 -> 1 ist center: [0, 1, 2]
    for x in range(ksize): # [1, 2, 3]
        for y in range(ksize): # [1, 2, 3]
            distx = x - center  # [0, 1, 2]
            disty = y - center
            kernel[x,y]= (1/2*np.pi*(sigma**2))*np.exp(-((distx**2+disty**2)/(2*sigma**2))) # wie in der slide (die schöne matrix)

    kernel /= np.sum(kernel) #normalisierung
    return  kernel# implement the Gaussian kernel here


def slow_convolve(arr, k): #img_array, kernel
    convolved_image = np.zeros_like(arr)
    kh, kw = k.shape
    k2h = kh // 2  # ganzzahlige Division von Anzahl der Zeilen, gleich wie Anzahl der Spalten
    k2w = kw // 2
    pad_orgin_img = np.pad(arr, pad_width=((k2h, k2h),(k2w, k2w)), mode='constant',constant_values=0)  # padded mit konstante 0 überall am rand mit padsize als anzahl der pixel

    k_flip = np.flip(k, axis=(0, 1)) # kernel flip -> columns

    # iterieren durch jeden pixel
    for i in range(convolved_image.shape[0]): # Höhe / Zeile / y
        for j in range(convolved_image.shape[1]): # Breite / Spalte / x
            kernel_sum = 0
            # durch den kernel iterieren
            for u in range(-k2h, k2h + 1):
                for v in range(-k2w, k2w + 1):
                    kernel_sum += k_flip[u + k2h, v + k2w] * pad_orgin_img[i - u + k2h, j - v + k2w]
            convolved_image[i, j] = kernel_sum


    return convolved_image # implement the convolution with padding here


if __name__ == '__main__':
    k = make_kernel(7, 0.8)   # todo: find better parameters

    # TODO: chose the image you prefer
    im = np.array(Image.open('data/input1.jpg')).astype(np.float32)
    # im = np.array(Image.open('input2.jpg'))
    # im = np.array(Image.open('input3.jpg'))

    # im(Höhe, Breite, (blauer Farbwert, gelber Farbwert, roter Farbwert))
    # -> Farbwerte auftrenn
    #im_r = im[:, :, 2] # im_r(Höhe, Breite, roter Farbwert)
    #im_g = im[:, :, 1]
    #im_b = im[:, :, 0]

    result_pic = np.zeros_like(im)

    for colour in range(3):
        cchannel = im[:, :, colour] # extract one color chanel to get a 2D image instead of having to deal with 3D
        result = cchannel + (cchannel - slow_convolve(cchannel,
                                                      k))   # wir zeihen das blurred image from image ab und addieren
                                                            # die unsharp mask auf das originale image
        result[result > 255] = 255  # clip the values to the range [0,255]
        result[result < 0] = 0
        result_pic[:, :, colour] = result

    result_pic = result_pic.astype(np.uint8)
    Image.fromarray(result_pic).save('bild.jpg')

    
    # TODO: blur the image, subtract the result to the input,
    #       add the result to the input, clip the values to the
    #       range [0,255] (remember warm-up exercise?), convert
    #       the array to np.unit8, and save the result
