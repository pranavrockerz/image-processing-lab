# Image Processing Laboratory using Point Operators, Linear Filtering and Neighbourhood Operators

An interactive, dark-themed **Image Processing Laboratory** built with **Python, OpenCV, NumPy, Matplotlib, and Streamlit**. Designed for learning and demonstrating classical spatial-domain image processing algorithms—with live side-by-side visualization, grayscale intensity histograms, adjustable parameters, and image download—without using deep learning or pretrained models.

---

## Key Features

- **Image Input & Aspect-Ratio Resizing**: Upload `JPG`, `JPEG`, or `PNG` images (plus a built-in synthetic test image for quick demos) with automatic EXIF orientation handling and aspect-ratio-preserving resizing.
- **Three Operator Categories** in dedicated tabs:
  - **Point Operators**: Brightness, Contrast, Image Negative, Gamma Correction, Thresholding (`Binary`, `Inverse Binary`, `Otsu`).
  - **Linear Filtering**: Average Filter, Gaussian Filter, Image Sharpening, Laplacian Filter.
  - **Neighbourhood Operators**: Median Filter, Minimum Filter, Maximum Filter, Bilateral Filter, Sobel Edge Detection (`Combined`, `Horizontal Gx`, `Vertical Gy`).
- **Side-by-Side Visualization & Histograms**: Compare original and processed images alongside their 256-bin grayscale intensity histograms plotted with Matplotlib.
- **Viva-Friendly Explanations**: Displays the active operator's name, mathematical formula, and intuitive explanation directly in the interface.
- **Export Results**: Download processed outputs in `PNG` or `JPEG` format.

---

## Project Structure

```text
image-processing-lab/
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
├── data/
│   └── fashion_mnist.npz           # Stratified Fashion-MNIST dataset (20,000 train / 5,000 test)
├── ml/
│   ├── __init__.py                 # ML package init
│   ├── dataset.py                  # Fashion-MNIST downloader & loader
│   ├── features.py                 # 248-dim feature extractor using Point/Linear/Neighbourhood operators
│   └── train.py                    # Classical scikit-learn training, evaluation & inference
├── models/
│   ├── fashion_classifier.joblib   # Trained StandardScaler + RBF SVM pipeline
│   └── metrics.json                # Test accuracy, macro F1, per-class metrics & confusion matrix
├── operators/
│   ├── __init__.py                 # Package exports
│   ├── point_operators.py          # Point-by-point intensity transforms
│   ├── linear_filtering.py         # Spatial convolution & derivative filters
│   └── neighbourhood_operators.py  # Order-statistic, bilateral & Sobel filters
├── tests/
│   └── test_operators.py           # Automated pytest unit & integration tests
├── app.py                          # Main Streamlit web application
├── train_model.py                  # CLI script to train & evaluate the model from scratch
├── utils.py                        # Image I/O, resizing, histograms, confusion matrix & sample generator
├── requirements.txt                # Python dependencies
└── README.md                       # Documentation & college viva guide
```

---

## Setup & Running the App

1. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download dataset & train the model** (already pre-generated in `data/` and `models/`):
   ```bash
   python -m ml.dataset
   python train_model.py
   ```

4. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

5. **Run automated tests** (optional):
   ```bash
   pytest -v
   ```

---

## Mathematical Formulas & Viva Explanations

> **Note on notation:** $f(x, y)$ denotes the input pixel intensity at row $x$, column $y$ (for 8-bit images, $f(x, y) \in [0, 255]$ and $L = 256$), and $g(x, y)$ denotes the output pixel intensity.

---

### 1. Point Operators (`operators/point_operators.py`)

Point operators modify each pixel **independently** using only its own intensity value:

$$g(x, y) = T[f(x, y)]$$

#### 1.1 Brightness Adjustment
- **Mathematical Formula:**
  $$g(x, y) = \operatorname{clip}\big(f(x, y) + \beta,\ 0,\ 255\big)$$
  where $\beta \in [-150, 150]$ is the brightness offset.
- **Implementation:** Casts image to `float32`, adds `beta`, clips to `[0, 255]`, and converts back to `uint8`. (Using `float32` + `np.clip` prevents `uint8` wrap-around overflow/underflow.)
- **Viva Explanation:** Adding a constant shifts the entire intensity histogram left (darker, $\beta < 0$) or right (brighter, $\beta > 0$) without changing the relative difference between pixels.

#### 1.2 Contrast Adjustment
- **Mathematical Formula:**
  $$g(x, y) = \operatorname{clip}\big(\alpha \cdot (f(x, y) - 128) + 128,\ 0,\ 255\big)$$
  where $\alpha \ge 0$ is the contrast gain factor.
- **Implementation:** Centers intensities around mid-gray (`128`), scales deviations by `alpha` in `float32`, shifts back by `+128`, and clips to `[0, 255]`.
- **Viva Explanation:** Contrast is the spread of intensities between bright and dark regions. Multiplying deviations around mid-gray `128` stretches the histogram when $\alpha > 1$ (higher contrast) and compresses it toward gray when $\alpha < 1$ (lower contrast).

#### 1.3 Image Negative
- **Mathematical Formula:**
  $$g(x, y) = (L - 1) - f(x, y) = 255 - f(x, y)$$
- **Implementation:** Vectorized NumPy subtraction `255 - img` on `uint8` pixels.
- **Viva Explanation:** Reverses the intensity scale—black becomes white and white becomes black. Useful in medical imaging (like X-rays) to highlight bright details embedded in dark backgrounds.

#### 1.4 Gamma Correction (Power-Law Transform)
- **Mathematical Formula:**
  $$g(x, y) = 255 \cdot \left(\frac{f(x, y)}{255}\right)^{\gamma}, \quad \gamma > 0$$
- **Implementation:** Precomputes a 256-entry Lookup Table (LUT) for $i \in [0, 255]$ and applies `cv2.LUT(img, lut)` for fast pixel remapping.
- **Viva Explanation:** Displays and cameras respond non-linearly to light. With $\gamma < 1$, dark shadow details are stretched and brightened; with $\gamma > 1$, midtones darken and bright highlights gain contrast; $\gamma = 1$ gives the identity mapping.

#### 1.5 Thresholding
- **Mathematical Formula (Binary):**
  $$g(x, y) = \begin{cases} 255 & \text{if } f_{\text{gray}}(x, y) > T \\ 0 & \text{otherwise} \end{cases}$$
  where $T \in [0, 255]$ is the threshold (or computed automatically via **Otsu's method**, which minimizes intra-class intensity variance).
- **Implementation:** Converts RGB to grayscale via `cv2.cvtColor(..., cv2.COLOR_RGB2GRAY)` and applies `cv2.threshold` (`THRESH_BINARY`, `THRESH_BINARY_INV`, or `THRESH_BINARY + THRESH_OTSU`).
- **Viva Explanation:** Converts a grayscale image into a pure black-and-white (binary) image to separate foreground objects from the background—the simplest form of image segmentation.

---

### 2. Linear Filtering (`operators/linear_filtering.py`)

Linear filters compute each output pixel as a **weighted linear sum** of pixels inside a $k \times k$ sliding kernel $w(s, t)$:

$$g(x, y) = \sum_{s=-a}^{a} \sum_{t=-b}^{b} w(s, t) \, f(x + s, y + t), \quad a = b = \frac{k - 1}{2}$$

#### 2.1 Average (Mean / Box) Filter
- **Mathematical Formula:**
  $$w(s, t) = \frac{1}{k^2}, \qquad g(x, y) = \frac{1}{k^2} \sum_{s=-a}^{a} \sum_{t=-b}^{b} f(x + s, y + t)$$
- **Implementation:** Uses `cv2.blur(img, (k, k))` with an odd kernel size $k \ge 3$.
- **Viva Explanation:** Replaces every pixel with the simple average of its $k \times k$ neighbours. It smooths random noise, but because every neighbour gets equal weight, it also blurs sharp edges.

#### 2.2 Gaussian Filter
- **Mathematical Formula:**
  $$G(s, t) = \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{s^2 + t^2}{2\sigma^2}\right)$$
  Normalized so all kernel weights sum to 1.
- **Implementation:** Uses `cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)`.
- **Viva Explanation:** Gives highest weight to the center pixel and smoothly decreasing weight to distant pixels following a bell curve. It reduces Gaussian noise while preserving edges better than a uniform box filter. Larger $\sigma$ or $k$ produces stronger blur.

#### 2.3 Image Sharpening
- **Mathematical Formula:**
  Uses a 4-neighbour Laplacian sharpening kernel parameterized by strength $\alpha \ge 0$:
  $$K = \begin{bmatrix} 0 & -\alpha & 0 \\ -\alpha & 1 + 4\alpha & -\alpha \\ 0 & -\alpha & 0 \end{bmatrix}$$
  This corresponds to $g = f - \alpha \, \nabla^2 f$.
- **Implementation:** Applies the $3 \times 3$ kernel via `cv2.filter2D(img, cv2.CV_32F, kernel)` and clips to `[0, 255]`.
- **Viva Explanation:** Subtracts a fraction of the second derivative (Laplacian) from the original image, boosting local intensity transitions so edges and fine textures look crisper. Notice the kernel weights sum to $1$, preserving overall image brightness.

#### 2.4 Laplacian Filter
- **Mathematical Formula:**
  $$\nabla^2 f(x, y) = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2}$$
  For $k = 3$, the standard discrete mask is:
  $$K_{\text{Lap}} = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$
- **Implementation:** Converts to grayscale, computes `cv2.Laplacian(gray, cv2.CV_64F, ksize=k)`, takes absolute values `np.abs(...)`, and scales/clips to `[0, 255]`.
- **Viva Explanation:** A second-order derivative operator that responds strongly wherever intensity curvature changes rapidly (edges, lines, points) in **all** directions (isotropic), unlike directional first-order filters. Because second derivatives amplify noise, images are often smoothed slightly before applying Laplacian.

---

### 3. Neighbourhood Operators (`operators/neighbourhood_operators.py`)

Neighbourhood operators use a local spatial window $S_{xy}$ around $(x, y)$, applying **non-linear order statistics**, **range-weighted averaging**, or **directional gradient masks**.

#### 3.1 Median Filter
- **Mathematical Formula:**
  $$g(x, y) = \operatorname{median}_{(s, t) \in S_{xy}} \{ f(s, t) \}$$
- **Implementation:** Uses `cv2.medianBlur(img, k)` for odd $k \ge 3$.
- **Viva Explanation:** Sorts all pixel intensities inside the $k \times k$ window and picks the middle value. Extreme outlier pixels (`0` or `255` from salt-and-pepper impulse noise) fall at the ends of the sorted list and are completely discarded without blurring sharp step edges.

#### 3.2 Minimum Filter (Grayscale Erosion)
- **Mathematical Formula:**
  $$g(x, y) = \min_{(s, t) \in S_{xy}} \{ f(s, t) \}$$
- **Implementation:** Uses morphological erosion `cv2.erode(img, np.ones((k, k), np.uint8))`.
- **Viva Explanation:** Replaces each pixel with the darkest intensity in its neighbourhood. This eliminates isolated bright pixels (**salt noise**), shrinks bright regions, and thickens dark regions.

#### 3.3 Maximum Filter (Grayscale Dilation)
- **Mathematical Formula:**
  $$g(x, y) = \max_{(s, t) \in S_{xy}} \{ f(s, t) \}$$
- **Implementation:** Uses morphological dilation `cv2.dilate(img, np.ones((k, k), np.uint8))`.
- **Viva Explanation:** Replaces each pixel with the brightest intensity in its neighbourhood. This eliminates isolated dark pixels (**pepper noise**), expands bright regions, and fills small dark holes.

#### 3.4 Bilateral Filter
- **Mathematical Formula:**
  $$g(p) = \frac{1}{W_p} \sum_{q \in S_p} G_{\sigma_s}(\|p - q\|) \, G_{\sigma_r}(|f(p) - f(q)|) \, f(q)$$
  where $G_{\sigma_s}$ is the spatial Gaussian weight, $G_{\sigma_r}$ is the intensity-range Gaussian weight, and $W_p$ normalizes the weights.
- **Implementation:** Uses `cv2.bilateralFilter(img, d, sigma_color, sigma_space)`.
- **Viva Explanation:** A standard Gaussian blur blends pixels across edges, making edges blurry. The bilateral filter checks both **how close** two pixels are spatially ($\sigma_{\text{space}}$) and **how similar** their colors/intensities are ($\sigma_{\text{color}}$). Pixels across an edge differ greatly in intensity, so they get near-zero weight—smoothing flat surfaces while keeping edges razor-sharp.

#### 3.5 Sobel Edge Detection
- **Mathematical Formula:**
  Convolves grayscale image $f$ with horizontal and vertical $3 \times 3$ Sobel masks:
  $$S_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \qquad S_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix}$$
  $$G_x = S_x * f, \qquad G_y = S_y * f, \qquad G = \sqrt{G_x^2 + G_y^2}$$
- **Implementation:** Converts to grayscale, computes `Gx` and `Gy` in `float64` via `cv2.Sobel`, then computes `|Gx|`, `|Gy|`, or Euclidean gradient magnitude `np.hypot(gx, gy)`.
- **Viva Explanation:** Computes the **first-order spatial derivative** (rate of intensity change) in horizontal ($x$) and vertical ($y$) directions. Notice the `1, 2, 1` weights combine differentiation in one direction with Gaussian-like smoothing in the perpendicular direction, making Sobel less sensitive to noise than a raw finite difference.

---

## Dataset & Trained Classical ML Model (`ml/`)

To demonstrate real-world utility on a standard benchmark dataset **without deep learning or pretrained models**, the project uses **Fashion-MNIST** (Zalando Research / Kaggle, 10 clothing categories, $28 \times 28$ grayscale images, stored in `data/fashion_mnist.npz` with **20,000 training** and **5,000 test** samples).

### Feature Extraction Pipeline (`ml/features.py`)

Each image is converted to a **248-dimensional feature vector** using the project's own spatial-domain operators:

1. **Point Operator Features (84 dims):**
   - `gamma_correction` ($\gamma = 0.9$) followed by a $7 \times 7$ spatial intensity grid (`49`), global mean & std (`2`), and a 16-bin normalized intensity histogram (`16`).
   - `thresholding(..., mode="otsu")` foreground density overall (`1`) and across a $4 \times 4$ spatial grid (`16`).
2. **Linear Filtering Features (18 dims):**
   - `gaussian_filter` ($3 \times 3, \sigma = 0.8$) followed by `laplacian_filter` ($3 \times 3$) pooled over a $4 \times 4$ grid (`16`) plus global mean & std (`2`).
3. **Neighbourhood Operator Features (146 dims):**
   - `sobel_edge_detection` magnitude pooled over a $4 \times 4$ grid (`16`) plus global mean & std (`2`).
   - Spatial **Sobel gradient orientation histograms** ($4 \times 4$ cells $\times$ 8 orientation bins = `128` HOG-style features from $G_x, G_y$).

### Model Training & Evaluation (`ml/train.py`, `train_model.py`)

- **Model:** `StandardScaler` + RBF-kernel Support Vector Machine (`SVC`) trained from scratch with `scikit-learn`.
- **Results on 5,000 Test Images:** **89.60% Test Accuracy** and **89.57% Macro F1-Score**.
- **Interactive Tab:** The **Dataset & Trained Model** tab in `app.py` shows the confusion matrix, per-class metrics, dataset gallery, and a live filter-sensitivity tester comparing predictions before and after applying Point/Linear/Neighbourhood filters.

---

## Quick Viva Cheat Sheet

| Question | Concise Answer |
| :--- | :--- |
| **Point vs. Neighbourhood operator?** | A point operator uses only the single pixel $(x, y)$; a neighbourhood operator uses a local window around $(x, y)$. |
| **Linear vs. Non-linear filter?** | Linear filters obey superposition (weighted sum via convolution, e.g., Mean, Gaussian); non-linear filters do not (e.g., Median, Min, Max, Bilateral). |
| **Best filter for salt-and-pepper noise?** | **Median filter** (non-linear), because outliers are ignored when picking the middle value. |
| **Gaussian vs. Bilateral filter?** | Both smooth noise, but Bilateral preserves sharp edges by weighting intensity similarity as well as spatial distance. |
| **Sobel vs. Laplacian?** | **Sobel** uses 1st derivatives (directional $G_x, G_y$); **Laplacian** uses 2nd derivatives (isotropic, responds to edges in all directions). |
| **How are operators used in the trained model?** | Instead of deep learning, our model extracts 248 handcrafted features using Gamma/Otsu (Point), Gaussian/Laplacian (Linear), and Sobel orientation histograms (Neighbourhood) to train an RBF SVM on Fashion-MNIST. |
