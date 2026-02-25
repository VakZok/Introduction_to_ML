import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def extract_region(padded_image: np.ndarray, center_row: int, center_col: int, window_size: int) -> np.ndarray:
    # The function receives a padded image (pad_image) and the current pixel of our padded image.
    ##ToDo: Return the center pixel and the surrounding area with the given size (window_size).
    ## ToDo: Use slicing.
    #area_around_px = np.zeros((window_size, window_size))
    half_window_size = window_size // 2
    area_around_px = padded_image[(center_row-half_window_size):(center_row+half_window_size+1), (center_col-half_window_size):(center_col+half_window_size+1)]
    return area_around_px


def pad_image(image: np.ndarray, padding_size: int) -> np.ndarray:
    # Pad the image with zeros.
    return np.pad(image, pad_width=padding_size, mode='constant', constant_values=0)


def erode_binary(image: np.ndarray, structuring_element: np.ndarray) -> np.ndarray:
    # Apply erosion on the given image using the structuring element.
    se_size = structuring_element.shape[0]
    assert se_size == structuring_element.shape[1], "SE must be quadratic."
    assert se_size % 2 == 1, "SE size must be uneven."

    ## ToDo: Create the padded image and an empty output image that can be filled later.
    pad_size = se_size // 2
    img_padded = pad_image(image, padding_size=pad_size)
    output = np.zeros_like(image)

    ## ToDo: Iterate over the provided image and perform erosion around each pixel.
    ## ToDo: Hint: Use the extract_region function to get the area around each pixel.
    ## ToDo: Hint: Don't forget that the extract region function receives the padded image and the corresponding centers.
    for erod_i in range(image.shape[0]):
        for j in range(image.shape[1]):
            px_surr = extract_region(img_padded,erod_i+pad_size,j+pad_size,se_size)
            if np.all(px_surr[structuring_element == 1] == 1): #np.all prüft ob alle (1-dim array) true
                output[erod_i,j] = 1

    return output


def dilate_binary(image: np.ndarray, structuring_element: np.ndarray) -> np.ndarray:
    # Apply dilation on the given image using the structuring element.
    se_size = structuring_element.shape[0]
    assert se_size == structuring_element.shape[1], "SE must be quadratic."
    assert se_size % 2 == 1, "SE size must be uneven."

    ## ToDo: Create the padded image and an empty output image that can be filled later.
    pad_size = se_size // 2
    img_padded = pad_image(image, padding_size=pad_size)
    #output = np.ones_like(image)
    output = np.zeros_like(image)

    ## ToDo: Iterate over the provided image and perform dilation around each pixel.
    ## ToDo: Hint: Use the extract_region function to get the area around each pixel.
    ## ToDo: Hint: Don't forget that the extract region function receives the padded image and the corresponding centers.
    for dila_i in range(image.shape[0]):
        for j in range(image.shape[1]):
            px_surr = extract_region(img_padded,dila_i+pad_size,j+pad_size,se_size)
            #if np.any(px_surr[structuring_element == 1] == 0): #np.any prüft ob min eins (1-dim array) true
                #output[dila_i,j] = 0
            if np.any(px_surr[structuring_element == 1] == 1): #np.any prüft ob min eins (1-dim array) true
                output[dila_i,j] = 1

    return output


def open_binary(input_image: np.ndarray, structuring_element: np.ndarray, iterations: int = 1) -> np.ndarray:
    ## ToDo: Perform opening (erosion followed by dilation).
    result = input_image.copy()
    for open_it in range(iterations):
        result = erode_binary(result, structuring_element)
        result = dilate_binary(result, structuring_element)

    return result


def close_binary(input_image: np.ndarray, structuring_element: np.ndarray, iterations: int = 1) -> np.ndarray:
    ## ToDo: Perform closing (dilation followed by erosion).
    result = input_image.copy()
    for close_it in range(iterations):
        result = dilate_binary(result, structuring_element)
        result = erode_binary(result, structuring_element)

    return result


def load_binary(filepath: str) -> np.ndarray:
    # Load the image and binarize it again with a simple threshold.
    img = Image.open(filepath).convert('L')
    arr = np.array(img, dtype=np.uint8)  # type: ignore
    binary_arr = (arr > 128).astype(np.uint8)
    return binary_arr


def save_binary(image_array: np.ndarray, filepath: str):
    # Save the binary image.
    img = Image.fromarray((image_array * 255).astype(np.uint8))
    img.save(filepath)


def show_image(image_array: np.ndarray, title: str = ""):
    plt.imshow(image_array, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()


if __name__ == '__main__':
    # Paths.
    raw_erosion_image_path = 'data/erosion_image_raw.png'
    raw_dilation_image_path = 'data/dilation_image_raw.png'
    erosion_out_path = 'data/erosion_output.png'
    dilation_out_path = 'data/dilation_output.png'

    # Load images.
    erosion_input = load_binary(raw_erosion_image_path)
    dilation_input = load_binary(raw_dilation_image_path)

    # Structuring element.
    SE = np.ones((5, 5), dtype=np.uint8)
    #SE = np.ones((9, 9), dtype=np.uint8)
    #SE = np.ones((3, 3), dtype=np.uint8)

    # Erosion.
    # ToDo: Perform erosion multiple times until the circles separate from each other.
    erosion_iter = 4 #(5x5) #2 (9x9)
    eroded = np.zeros_like(erosion_input) #foreground is white (255)
    for i in range(erosion_iter):
        eroded = erode_binary(erosion_input, SE)
        erosion_input = eroded

    save_binary(eroded, erosion_out_path)
    show_image(eroded, "Erosion Output")

    #Dialation test
    #my_test_array = np.zeros((7, 7), dtype=int)
    #my_test_array[5, 5] = 1
    #test_iter = 2
    #for i in range(test_iter+1):
    #    my_test_dilated = dilate_binary(my_test_array, SE)
    #    my_test_array = my_test_dilated


    # Dilation.
    # ToDo: Perform dilation multiple times until the hole closes.
    dilation_iter = 29 #(5x5) #15(9x9)
    dilated = np.ones_like(dilation_input) # foreground is black
    for i in range(dilation_iter):
        dilated = dilate_binary(dilation_input, SE)
        dilation_input = dilated

    save_binary(dilated, dilation_out_path)
    show_image(dilated, "Dilation Output")
