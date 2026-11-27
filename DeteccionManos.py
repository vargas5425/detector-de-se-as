# DeteccionManos.py
import mediapipe as mp
import cv2


class DeteccionManos:
    """
    Clase para detectar manos con MediaPipe y extraer los 21 landmarks.
    - encontrarManos(): dibuja la mano en el frame (feedback visual)
    - econtrarPosicion(): extrae los 21 puntos [id, x, y] para el modelo ML
    """

    def __init__(self, mode=False, maxManos=1, Confdeteccion=0.5, Confsegui=0.5):
        self.mode = mode
        self.maxManos = maxManos
        self.Confdeteccion = Confdeteccion
        self.Confsegui = Confsegui

        self.mpmanos = mp.solutions.hands
        self.manos = self.mpmanos.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxManos,
            min_detection_confidence=self.Confdeteccion,
            min_tracking_confidence=self.Confsegui
        )

        self.dibujo = mp.solutions.drawing_utils
        self.listaPuntos = []

    def encontrarManos(self, frame, dibujar=True):
        """Detecta manos y (opcionalmente) dibuja los landmarks en el frame."""
        imgclor = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.resultado = self.manos.process(imgclor)

        if self.resultado.multi_hand_landmarks:
            for mano in self.resultado.multi_hand_landmarks:
                if dibujar:
                    # Estilos personalizados: puntos y líneas pequeños
                    estilo_punto = self.dibujo.DrawingSpec(
                        color=(0, 255, 0), thickness=-1, circle_radius=2
                    )
                    estilo_linea = self.dibujo.DrawingSpec(
                        color=(255, 255, 255), thickness=1
                    )
                    self.dibujo.draw_landmarks(
                        frame, mano, self.mpmanos.HAND_CONNECTIONS,
                        estilo_punto, estilo_linea
                    )

        return frame

    def econtrarPosicion(self, frame, manoNum=0, dibujar=True):
        """Extrae los 21 puntos [id, x, y] de la mano detectada."""
        self.listaPuntos = []

        if self.resultado.multi_hand_landmarks:
            mano = self.resultado.multi_hand_landmarks[manoNum]
            alto, ancho, _ = frame.shape

            for id, lm in enumerate(mano.landmark):
                cx, cy = int(lm.x * ancho), int(lm.y * alto)
                self.listaPuntos.append([id, cx, cy])

                if dibujar:
                    cv2.circle(frame, (cx, cy), 2, (255, 0, 255), cv2.FILLED)

        return self.listaPuntos, []