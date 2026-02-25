import numpy as np
import cv2
import matplotlib.pyplot as plt


def load_image(path: str) -> np.ndarray:
    # Load the image using CV2 and return it.
    loaded_image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if loaded_image is None:
        raise FileNotFoundError(f"Cannot load image at {path}")
    return loaded_image


def compute_histogram(image: np.ndarray) -> np.ndarray:
    # ToDo: Create a histogram for the given image (256 values).
    # ToDo: Don't use functions like np.histogram.
    # ToDo: It is easier if you flatten your image first.
    img_flat = image.ravel().astype(np.int64)

    histogram = np.zeros(256, dtype=int)   # create a histogram with 256 bins all set to zero
    for value in img_flat:
        histogram[value] += 1

    return histogram


def compute_cdf(histogram: np.ndarray) -> np.ndarray:
    # ToDo: Compute the CDF.
    # ToDo: Don't forget to normalize it (turn it into a distribution).
    hist_normalized = histogram / histogram.sum()   # hist now sums to 1

    cdf = np.zeros(256, dtype=float)
    cumulation = 0.0
    for bin in range(hist_normalized.size):
        cumulation += hist_normalized[bin]
        cdf[bin] = cumulation

    return cdf


def equalize_image(image: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    # ToDo: Apply histogram equalization to the given image.
    # ToDo: Hint: Flatten the image first and reshape it again in the end.
    img_flat = image.ravel().astype(np.int64)

    cdf_nonzero = cdf[cdf > 0]
    c_min = cdf_nonzero.min()

    for pixel in range(img_flat.size):
        grayscale_value = img_flat[pixel]
        cdf_grayscale_value = cdf[grayscale_value]
        img_flat[pixel] = np.floor((cdf_grayscale_value - c_min) * 255 / (1 - c_min))

    return img_flat.reshape(image.shape[0], image.shape[1])


def save_image(image: np.ndarray, path: str) -> None:
    # Save the image to the given folder.
    cv2.imwrite(path, image)


def show_images(original_image: np.ndarray, equalized_image: np.ndarray) -> None:
    # Display the original and the equalized images next to each other.
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original_image, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(equalized_image, cmap='gray')
    plt.title('Equalized Image')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


def histogram_equalization(input_path: str, output_path: str) -> None:
    # Combine the different functions into one.
    loaded_image = load_image(input_path)
    histogram = compute_histogram(loaded_image)
    cdf = compute_cdf(histogram)
    equalized_image = equalize_image(loaded_image, cdf)
    save_image(equalized_image, output_path)


if __name__ == '__main__':
    # Load the images and perform histogram equalization.
    input_image_path = 'data/hello.png'
    output_image_path = 'data/kitty.png'
    histogram_equalization(input_image_path, output_image_path)

    # Show the images next to each other.
    original = load_image(input_image_path)
    equalized = load_image(output_image_path)
    show_images(original, equalized)
