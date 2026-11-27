import cv2
import time
import sys
import pickle
import numpy as np
from DeteccionManos import DeteccionManos
from frases import FRASES
from audio import Voz


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 800)
    cap.set(4, 720)

    detector = DeteccionManos(maxManos=1, Confdeteccion=0.7, Confsegui=0.7)
    voz = Voz()

    try:
        with open("modelo_senas.pkl", "rb") as f:
            modelo_ml = pickle.load(f)
        print("✅ Modelo ML cargado correctamente")
    except FileNotFoundError:
        print("❌ ERROR: No se encontró 'modelo_senas.pkl'")
        sys.exit(1)

    texto_actual = ""
    ultima_letra = None
    contador_estable = 0
    UMBRAL_ESTABLE = 30

    # 👇 NUEVAS variables para mostrar la frase persistente
    frase_mostrada = ""
    tiempo_frase_mostrada = 0
    DURACION_FRASE = 4.0          # segundos que se muestra la frase

    pTime = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        alto, ancho = frame.shape[:2]

        frame = detector.encontrarManos(frame)
        lista, _ = detector.econtrarPosicion(frame, dibujar=False)

        letra_detectada = None
        if len(lista) == 21:
            features = []
            for punto in lista:
                features.extend([punto[1], punto[2]])
            features = np.array(features).reshape(1, -1)
            letra_detectada = modelo_ml.predict(features)[0]

            cv2.putText(frame, f"Letra: {letra_detectada}", (10, int(alto * 0.14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # --- estabilidad ---
        if letra_detectada and letra_detectada == ultima_letra:
            contador_estable += 1
        else:
            contador_estable = 0
            ultima_letra = letra_detectada

        if contador_estable == UMBRAL_ESTABLE and letra_detectada:
            texto_actual += letra_detectada
            print(f"✅ Agregada: {letra_detectada} -> {texto_actual}")
            contador_estable = 0

        # --- detección de frases ---
        for frase, secuencia in FRASES.items():
            secuencia_str = "".join(secuencia)
            if texto_actual.endswith(secuencia_str):
                print(f"🎉 FRASE DETECTADA: {frase}")
                voz.hablar(frase)
                texto_actual = ""
                # 👇 guardar para mostrar persistente
                frase_mostrada = frase
                tiempo_frase_mostrada = time.time()
                break

        # --- UI superior ---
        cv2.rectangle(frame, (0, 0), (ancho, int(alto * 0.08)), (0, 0, 0), -1)
        cv2.putText(frame, f"Texto: {texto_actual}", (10, int(alto * 0.06)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 👇 mostrar frase durante DURACION_FRASE segundos
        if frase_mostrada and (time.time() - tiempo_frase_mostrada) < DURACION_FRASE:
            cv2.rectangle(frame, (0, int(alto * 0.24)), (ancho, int(alto * 0.34)),
                          (0, 0, 0), -1)
            cv2.putText(frame, f"FRASE: {frase_mostrada}", (10, int(alto * 0.31)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        elif frase_mostrada:
            frase_mostrada = ""

        # --- FPS ---
        cTime = time.time()
        fps = 1 / (cTime - pTime) if pTime else 0
        pTime = cTime
        cv2.putText(frame, f"FPS: {int(fps)}", (ancho - 130, int(alto * 0.06)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Traductor de Señas", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            print("Cerrando...")
            break
        elif key == ord('r'):
            texto_actual = ""
            print("🔄 Texto reseteado")
        elif key == ord('b'):
            texto_actual = texto_actual[:-1]

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    sys.exit(0)


if __name__ == "__main__":
    main()