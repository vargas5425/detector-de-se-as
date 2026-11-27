import cv2
import numpy as np
import os
import csv
from DeteccionManos import DeteccionManos

# Letras que quieres entrenar (empieza con las que fallan)
LETRAS = ["A", "B", "C", "E", "G", "H", "I", "K", "L", "O", "R", "U", "V", "W"]

# HUGO
# GABRIEL
# WILLY
# IVAN
# ERICK

detector = DeteccionManos(maxManos=1, Confdeteccion=0.7, Confsegui=0.7)
cap = cv2.VideoCapture(0)
cap.set(3, 800)
cap.set(4, 720)

archivo = "datos_senas.csv"
# Crear cabecera si no existe
if not os.path.exists(archivo):
    with open(archivo, mode='w', newline='') as f:
        writer = csv.writer(f)
        cabecera = ["letra"] + [f"p{i}_{eje}" for i in range(21) for eje in ["x","y"]]
        writer.writerow(cabecera)

indice_letra = 0
print(f"Letra actual: {LETRAS[indice_letra]}")
print("Presiona 's' para guardar una muestra. Presiona 'n' para siguiente letra. 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = detector.encontrarManos(frame)
    lista, _ = detector.econtrarPosicion(frame, dibujar=True)

    cv2.putText(frame, f"Letra: {LETRAS[indice_letra]}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "s=guardar  n=siguiente  q=salir", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imshow("Recolector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s') and len(lista) == 21:
        # Guardar los 21 puntos (x, y) del frame actual
        fila = [LETRAS[indice_letra]]
        for punto in lista:
            fila.extend([punto[1], punto[2]])  # x, y (ignoramos z por simplicidad)
        with open(archivo, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(fila)
        print(f"Muestra guardada para {LETRAS[indice_letra]}")
    elif key == ord('n'):
        indice_letra = (indice_letra + 1) % len(LETRAS)
        print(f"Letra actual: {LETRAS[indice_letra]}")

cap.release()
cv2.destroyAllWindows()