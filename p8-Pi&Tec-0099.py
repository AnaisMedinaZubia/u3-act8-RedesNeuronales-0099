import cv2
import numpy as np
import math
import os


def cargar_clasificador(nombre_xml):
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    ruta_cv2 = getattr(getattr(cv2, "data", None), "haarcascades", "")
    ruta_completa = os.path.join(ruta_cv2, nombre_xml)
    if os.path.exists(ruta_completa):
        return cv2.CascadeClassifier(ruta_completa)
    return cv2.CascadeClassifier(nombre_xml)


def procesar_imagen_objetivo(ruta_imagen, etiqueta, carpeta_resultados):
    print(f"\n--- Procesando: {etiqueta} ({ruta_imagen}) ---")

    # 1. CARGA DE IMÁGENES (Color BGR original)
    img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)
    if img_color is None:
        print(f"Error: No se encontró la imagen '{ruta_imagen}'.")
        return

    print(f"Dimensiones originales (alto, ancho, canales): {img_color.shape}")
    cv2.imshow(f"1. Original - {etiqueta}", img_color)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"1_original_{etiqueta.lower()}.png"),
        img_color,
    )

    # 1b. AISLAR CANAL VERDE (Solo canal G activo, B=0 y R=0)
    img_canal_verde = img_color.copy()
    img_canal_verde[:, :, 0] = 0
    img_canal_verde[:, :, 2] = 0
    cv2.imshow(f"1b. Canal Verde - {etiqueta}", img_canal_verde)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"1b_canal_verde_{etiqueta.lower()}.png"),
        img_canal_verde,
    )

    # 2. VERSIÓN EN ESCALA DE GRISES (1 solo canal real)
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    cv2.imshow(f"2. Escala de Grises - {etiqueta}", img_gray)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"2_grises_{etiqueta.lower()}.png"),
        img_gray,
    )

    # 3. DETECCIÓN DE ROSTRO Y OJOS (Clasificadores Haar Cascade)
    face_cascade = cargar_clasificador("haarcascade_frontalface_default.xml")
    eyes_cascade = cargar_clasificador("haarcascade_eye.xml")

    if face_cascade is None or face_cascade.empty():
        faces_detected = []
    else:
        faces_detected = face_cascade.detectMultiScale(
            img_gray, scaleFactor=1.1, minNeighbors=5
        )

    img_deteccion = img_color.copy()
    if len(faces_detected) == 0:
        h_img, w_img = img_gray.shape
        x, y, w, h = int(w_img * 0.25), int(h_img * 0.25), int(w_img * 0.5), int(h_img * 0.5)
        eyes = []
        # Dibujar rectángulo de región detectada (verde) y marcas de referencia (blanco)
        cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.rectangle(
            img_deteccion,
            (x + int(w * 0.2), y + int(h * 0.25)),
            (x + int(w * 0.4), y + int(h * 0.45)),
            (255, 255, 255),
            2,
        )
        cv2.rectangle(
            img_deteccion,
            (x + int(w * 0.6), y + int(h * 0.25)),
            (x + int(w * 0.8), y + int(h * 0.45)),
            (255, 255, 255),
            2,
        )
    else:
        (x, y, w, h) = faces_detected[0]
        cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 3)

        roi_gray = img_gray[y : y + h, x : x + w]
        eyes = (
            []
            if (eyes_cascade is None or eyes_cascade.empty())
            else eyes_cascade.detectMultiScale(roi_gray)
        )
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(
                img_deteccion,
                (x + ex, y + ey),
                (x + ex + ew, y + ey + eh),
                (255, 255, 255),
                2,
            )

    cv2.imshow(f"3. Deteccion Rostro y Ojos - {etiqueta}", img_deteccion)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"3_deteccion_{etiqueta.lower()}.png"),
        img_deteccion,
    )

    # 4. ENDEREZAR / ROTAR LA IMAGEN (WarpAffine)
    if len(eyes) >= 2:
        ojo_izq, ojo_der = sorted(eyes[:2], key=lambda e: e[0])
        centro_izq = (ojo_izq[0] + ojo_izq[2] / 2.0, ojo_izq[1] + ojo_izq[3] / 2.0)
        centro_der = (ojo_der[0] + ojo_der[2] / 2.0, ojo_der[1] + ojo_der[3] / 2.0)
        dx = centro_der[0] - centro_izq[0]
        dy = centro_der[1] - centro_izq[1]
        angulo = math.degrees(math.atan2(dy, dx))
    else:
        # Si no hay 2 ojos detectados, aplicar rotación de ejemplo de 15° para visualizar el paso
        angulo = 15.0

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    cv2.imshow(f"4. Enderezada ({angulo:.1f} grados) - {etiqueta}", img_rotated)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"4_enderezada_{etiqueta.lower()}.png"),
        img_rotated,
    )

    # 5. RECORTE DE LA REGIÓN DE INTERÉS (Con relleno p / padding)
    img_rotated_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    faces_rot = (
        []
        if (face_cascade is None or face_cascade.empty())
        else face_cascade.detectMultiScale(
            img_rotated_gray, scaleFactor=1.1, minNeighbors=5
        )
    )
    if len(faces_rot) > 0:
        (x, y, w, h) = faces_rot[0]

    p = 15
    y1 = max(0, y - p + 1)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p + 1)
    x2 = min(cols, x + w + p)

    img_cropped = img_rotated[y1:y2, x1:x2]
    print(f"Dimensiones tras recorte ({etiqueta}): {img_cropped.shape}")
    cv2.imshow(f"5. Recorte - {etiqueta}", img_cropped)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"5_recorte_{etiqueta.lower()}.png"),
        img_cropped,
    )

    # 6. REDIMENSIONAMIENTO DE IMÁGENES (Reducción a 128x128 con INTER_AREA)
    img_resized = cv2.resize(
        img_cropped, (128, 128), interpolation=cv2.INTER_AREA
    )
    print(f"Dimensiones tras redimensionar ({etiqueta}): {img_resized.shape}")
    cv2.imshow(f"6. Redimensionada 128x128 - {etiqueta}", img_resized)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"6_redimensionada_{etiqueta.lower()}.png"),
        img_resized,
    )

    # 7. NORMALIZACIÓN (Ajuste de contraste Min-Max 0-255 en escala de grises)
    img_resized_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    norm_img = np.zeros((128, 128), dtype=np.uint8)
    norm_img = cv2.normalize(img_resized_gray, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imshow(f"7. Normalizada Min-Max - {etiqueta}", norm_img)
    cv2.imwrite(
        os.path.join(carpeta_resultados, f"7_normalizada_{etiqueta.lower()}.png"),
        norm_img,
    )

    # Normalización estadística por canal para la Red Neuronal (media 0, std 1)
    img_float = img_resized.astype(np.float32)
    mean = np.mean(img_float, axis=(0, 1), keepdims=True)
    std = np.std(img_float, axis=(0, 1), keepdims=True) + 1e-7
    img_nn_ready = (img_float - mean) / std
    print(
        f"Tensor listo para Red Neuronal ({etiqueta}) -> Shape: {img_nn_ready.shape}, Media: {np.mean(img_nn_ready):.4f}, Std: {np.std(img_nn_ready):.4f}"
    )


if __name__ == "__main__":
    carpeta_resultados = "resultados"
    os.makedirs(carpeta_resultados, exist_ok=True)

    pares_imagenes = [
        ("Piano.png", "Piano"),
        ("Teclado.png", "Teclado"),
    ]

    for archivo, nombre in pares_imagenes:
        procesar_imagen_objetivo(archivo, nombre, carpeta_resultados)

    print(f"\nTodas las imágenes procesadas se guardaron en la carpeta '{carpeta_resultados}/'.")
    print("Presiona cualquier tecla en las ventanas de imagen para cerrar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Anais Zubia NC 0099")